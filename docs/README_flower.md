# Flower training and evaluation

## Setup

Install `requirements.txt` in an isolated Python 3.10–3.12 environment.
Run `python -m preprocessing.preprocess_ausgrid --clients 3` and
`bash flower_implementation/generate_certs.sh` from the repository root. The
preprocessor refuses to overwrite existing partitions; use a fresh `--out`
directory for another experiment.

The bundled generation script covers localhost, 127.0.0.1 and fl-server.local
in its certificate subject alternative names. Configure your own matching
hostname for real devices. Distribute each Pi only its own client NPZ and the CA
certificate. This is **server-authenticated TLS**, not mutual TLS.

## Reproducible comparison

Use the same split, model, seed and local hyperparameters for both strategies.

```bash
STRATEGY=fedavg OUTPUT=results/ffnn-fedavg.npz bash run_all_local.sh
STRATEGY=weighted OUTPUT=results/ffnn-weighted.npz bash run_all_local.sh
```

For separate devices, start the server:

```bash
python -m flower_implementation.flower_server_ssl --model ffnn --strategy fedavg --rounds 10 --output results/ffnn-fedavg.npz
```

Then run on each client, changing the index and server hostname as appropriate:

```bash
python -m flower_implementation.flower_client_ssl --server fl-server.local:8080 --data processed/ausgrid/client_0.npz --model ffnn --ca certs/ca_crt.pem
```

All clients and the server must agree on model architecture and input dimension.
Supported selectors: logistic, ffnn, conv1d, rnn, lstm, gru, hybrid.
The hybrid selector is CNN-BiLSTM, not the separate attention model.

## Evaluation protocol

- Each LGA is split in chronological order: approximately 70% training, 15%
  validation, 15% test. The simulation fits one shared GC scaler using training
  observations only and saves scaler parameters to `scaler.npz`.
- Model fitting and local aggregation scores use only training and validation.
  The Flower server evaluates the global model on validation data each round.
  The test rows are stored separately in `test_set.npz`, never in client NPZs.
- Select the model using pooled global validation accuracy, macro F1 and
  per-class recall; do not average per-client F1 or tune on the test set.
- Evaluate the chosen checkpoint once with
  `python -m flower_implementation.evaluate_global --weights results/ffnn-fedavg.npz --data processed/ausgrid/test_set.npz`.
  External datasets must use the equivalent training-fitted feature transform.
- Historical client partitions lacking explicit split indices use a deterministic
  row split for compatibility only. Regenerate them for a valid comparison.
  Historical logs/checkpoints do not represent the new protocol; retrain.

## Limitations

The daily series and anomalies are simulated from annual LGA data, not observed
grid events. The shared train-only scaler assumes centralized offline simulation
preparation; production federated deployment would require agreed or securely
aggregated feature statistics. The test set is chronological within the same
synthetic LGAs, not an independent real-world region. Recurrent architectures
receive only a single time step, not multi-day sequences. Do not report an
improvement until measurements exist on the same held-out protocol.

Old tracked TLS keys are exposed by Git history. Rotate them, keep new keys out
of version control and coordinate any history cleanup separately.
