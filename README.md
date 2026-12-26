# Federated Anomaly Detection in Smart Grids

Research implementation inspired by *Distributed Anomaly Detection in Smart
Grids: A Federated Learning-Based Approach* (IEEE Access, 2023).

The Ausgrid experiment simulates daily electricity use from annual LGA totals,
injects three **synthetic** anomaly types, and compares standard FedAvg with
validation-weighted aggregation using Flower and Keras. It is not a deployment
or a benchmark of real detected grid incidents.

## Quick start (Flower)

Use Python 3.10–3.12 and OpenSSL. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m preprocessing.preprocess_ausgrid --clients 3
bash flower_implementation/generate_certs.sh
bash run_all_local.sh
```

The default run trains three FFNN clients over TLS for three rounds and saves a
checkpoint to `results/global_model.npz`. For a standard FedAvg baseline, set
`STRATEGY=fedavg OUTPUT=results/fedavg.npz` when invoking the launcher.

The new Ausgrid pipeline keeps chronological test rows out of the client
partitions and fits scaling only on training rows. Once a model is selected,
evaluate its checkpoint on the reserved dataset:

```bash
python -m flower_implementation.evaluate_global --weights results/global_model.npz --data processed/ausgrid/test_set.npz --output results/final-test.json
```

See [Flower guide](docs/README_flower.md) for details and Raspberry Pi training.
The [experimental TFF path](docs/README_tff.md) requires a separate Python 3.10
environment. Other datasets (CIDDS and NSL-KDD) and historical logs remain
research prototypes; they are not validated by the Ausgrid benchmark.

## Checks

```bash
python -m unittest discover -s tests -v
```

The tests cover split integrity, preprocessing, confusion counts, aggregation,
checkpoints, and (when TensorFlow/Flower are installed) model/client smoke tests.

**Security:** Old TLS keys committed to earlier Git history must be treated
as exposed. Generate fresh keys and rotate any deployed keys. They are not
removed from history by deleting the current files.
