"""Display a real evaluation report; this is not a regression test."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON from evaluate_global.py")
    args = parser.parse_args()
    metrics = json.loads(args.report.read_text())
    for name, value in metrics.items():
        if not name.startswith("cm_"):
            print(f"{name:25} {value}")


if __name__ == "__main__":
    main()
