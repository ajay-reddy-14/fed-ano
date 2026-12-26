# preprocessing/preprocess_ausgrid.py

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_ausgrid_summary(path: str) -> pd.DataFrame:
    """
    Load Ausgrid 2011-12 Summary Community Electricity Report CSV (the one you pasted).
    We only need:
      - LGA name
      - 2011-12 Residential Total MWh

    The file is messy, so we:
      - skip top 2 rows of title/header
      - drop 'Total' and notes
    """

    print(f"📄 Loading Ausgrid summary: {path}")
    df_raw = pd.read_csv(path, skiprows=2)

    # First column is LGA, second column is 2011-12 Residential Total MWh as string with commas
    lga_col = df_raw.columns[0]
    mwh_col = df_raw.columns[1]

    df = df_raw[[lga_col, mwh_col]].copy()
    df.columns = ["LGA", "res_mwh_2011"]

    # Drop rows that are NaN or 'Total' or notes
    df = df.dropna(subset=["LGA"])
    df = df[~df["LGA"].astype(str).str.contains("Total", case=False)]
    df = df[~df["LGA"].astype(str).str.contains("Notes", case=False)]

    # Clean MWh (remove commas, convert to float)
    df["res_mwh_2011"] = (
        df["res_mwh_2011"]
        .astype(str)
        .str.replace(",", "")
        .str.strip()
    )
    df = df[df["res_mwh_2011"].str.match(r"^\d+(\.\d+)?$")]  # keep numeric
    df["res_mwh_2011"] = df["res_mwh_2011"].astype(float)

    if df.empty:
        raise ValueError("No valid LGA consumption rows found in the CSV.")
    print(f"✅ Loaded {len(df)} LGAs with annual residential MWh")
    return df


def simulate_daily_series(
    df_lga: pd.DataFrame,
    days: int = 365,
    anomaly_frac: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    For each LGA, simulate 'days' daily consumption samples based on annual MWh.
    Inject A4 anomalies: spikes, seasonal deviations, random outliers.
    """
    if days < 3 or df_lga.empty:
        raise ValueError("Expected at least three days and one LGA.")
    rng = np.random.default_rng(random_state)
    rows = []

    for _, row in df_lga.iterrows():
        lga = row["LGA"]
        annual_mwh = row["res_mwh_2011"]
        # baseline daily consumption
        base_daily = annual_mwh * 1_000.0 / 365.0  # convert MWh -> kWh (roughly)

        # simulate 365 days
        for day in range(days):
            day_of_year = day + 1

            # Seasonal pattern: more use in winter/summer etc. (approx sinusoid)
            season_factor = 1.0 + 0.2 * np.sin(2 * np.pi * day_of_year / 365.0)

            # Random noise (~10%)
            noise = rng.normal(loc=0.0, scale=0.1)

            gc = base_daily * season_factor * (1.0 + noise)

            rows.append(
                {
                    "LGA": lga,
                    "day_of_year": day_of_year,
                    "GC": gc,
                    "is_anomaly": 0,  # mark as normal first
                }
            )

    df = pd.DataFrame(rows)
    print(f"✅ Simulated {len(df)} daily samples ({len(df_lga)} LGAs × {days} days)")
    df = inject_anomalies(df, anomaly_frac=anomaly_frac, rng=rng)
    return df


def inject_anomalies(
    df: pd.DataFrame,
    anomaly_frac: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Inject three anomaly types into the GC column:

    Type 1: Spike anomalies (extreme surge/drop)
    Type 2: Seasonal deviation (big break from expected seasonal pattern)
    Type 3: Random outliers (strong random noise)

    anomaly_type values:
      0 = normal
      1 = spike
      2 = seasonal break
      3 = random outlier
    """
    n_samples = len(df)
    if not np.isfinite(anomaly_frac) or not 0 <= anomaly_frac <= 1:
        raise ValueError("anomaly_frac must be between 0 and 1.")
    n_anom = int(n_samples * anomaly_frac)

    print(f"⚙️ Injecting anomalies: target {n_anom} / {n_samples} samples (~{anomaly_frac*100:.1f}%)")

    indices = rng.choice(df.index.to_numpy(), size=n_anom, replace=False)
    anomaly_types = rng.integers(low=0, high=3, size=n_anom)  # 0,1,2 => 3 types

    df = df.copy()
    # init as normal
    df["anomaly_type"] = 0

    for idx, a_type in zip(indices, anomaly_types):
        gc = df.at[idx, "GC"]

        if a_type == 0:
            # Type 1: Spike up/down
            factor = rng.choice([0.2, 0.3, 0.5, 2.0, 3.0, 5.0])
            df.at[idx, "GC"] = gc * factor
            df.at[idx, "anomaly_type"] = 1

        elif a_type == 1:
            # Type 2: Seasonal deviation (break)
            offset = rng.normal(loc=0.0, scale=2.5)
            df.at[idx, "GC"] = gc * (1.0 + offset)
            df.at[idx, "anomaly_type"] = 2

        else:
            # Type 3: Random outlier
            outlier_noise = rng.normal(loc=0.0, scale=3.0)
            df.at[idx, "GC"] = gc * (1.0 + outlier_noise)
            df.at[idx, "anomaly_type"] = 3

    df["is_anomaly"] = (df["anomaly_type"] != 0).astype(int)
    counts = df["anomaly_type"].value_counts().sort_index()
    print("✅ Anomaly type counts:")
    print(f"   0=normal         : {counts.get(0,0)}")
    print(f"   1=spike          : {counts.get(1,0)}")
    print(f"   2=seasonal break : {counts.get(2,0)}")
    print(f"   3=random outlier : {counts.get(3,0)}")

    return df


def chronological_split(df):
    """Split each LGA by day, before fitting any preprocessing transform."""
    train, validation, test = [], [], []
    for _, group in df.groupby("LGA", sort=True):
        indices = group.sort_values("day_of_year").index.to_numpy()
        n = len(indices)
        if n < 3:
            raise ValueError("Each LGA needs at least three days.")
        n_hold = max(1, int(n * 0.15))
        train.extend(indices[:-2*n_hold])
        validation.extend(indices[-2*n_hold:-n_hold])
        test.extend(indices[-n_hold:])
    return tuple(np.asarray(x, dtype=np.int64) for x in (train, validation, test))


def build_features_labels(df, train_indices):
    """Fit the common GC scaler only on simulated training observations."""
    day = df["day_of_year"].to_numpy(dtype=float)
    gc = df["GC"].to_numpy(dtype=float).reshape(-1, 1)
    scaler = StandardScaler().fit(gc[train_indices])
    X = np.column_stack((
        scaler.transform(gc).ravel(),
        np.sin(2 * np.pi * day / 365.0),
        np.cos(2 * np.pi * day / 365.0),
    )).astype(np.float32)
    return X, df["anomaly_type"].to_numpy(dtype=np.int64), scaler


def prepare_partitions(df, n_clients, out_dir, seed=42):
    """Keep LGA groups separate across clients; keep final test rows external."""
    df = df.reset_index(drop=True)
    groups = np.unique(df["LGA"])
    if not 1 <= n_clients <= len(groups):
        raise ValueError(f"clients must be between 1 and {len(groups)} (number of LGAs).")
    train, validation, test = chronological_split(df)
    X, y, scaler = build_features_labels(df, train)
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("client_*.npz")):
        raise ValueError(f"{out} already has client partitions; use a fresh output directory.")
    lgas = df["LGA"].to_numpy()
    for cid, group in enumerate(np.array_split(groups, n_clients)):
        tr = train[np.isin(lgas[train], group)]
        va = validation[np.isin(lgas[validation], group)]
        rows = np.concatenate((tr, va))
        np.savez_compressed(
            out / f"client_{cid}.npz", X=X[rows], y=y[rows],
            train_indices=np.arange(len(tr), dtype=np.int64),
            validation_indices=np.arange(len(tr), len(rows), dtype=np.int64),
        )
        print(f"Client {cid}: {len(tr)} training, {len(va)} validation rows")
    np.savez_compressed(out / "test_set.npz", X=X[test], y=y[test])
    np.savez_compressed(out / "scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
    print(f"Saved {len(test)} untouched test rows and train-only scaler to {out}")


def main():
    parser = argparse.ArgumentParser(description="Simulate and partition Ausgrid observations.")
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--data", type=Path, default=root / "data/ausgrid.csv")
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--out", type=Path, default=root / "processed/ausgrid")
    parser.add_argument("--anomaly_frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = simulate_daily_series(load_ausgrid_summary(args.data), anomaly_frac=args.anomaly_frac,
                               random_state=args.seed)
    prepare_partitions(df, args.clients, args.out, args.seed)


if __name__ == "__main__":
    main()
