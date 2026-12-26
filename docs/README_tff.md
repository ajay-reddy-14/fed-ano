# Experimental TFF simulation

Use a separate Python 3.10 virtual environment (`requirements-tff.txt`).
The Flower environment uses a different TensorFlow release.

From the repository root:

```bash
python -m pip install -r requirements-tff.txt
python -m preprocessing.preprocess_ausgrid --clients 3
python -m tff_implementation.tff_train --model ffnn --rounds 3
python -m tff_implementation.tff_eval --weights results/tff_model.npz --data processed/ausgrid/test_set.npz
```

Training uses sparse multiclass cross-entropy and only the explicit training
indices. Evaluate the test set only once a final model has been selected.
This simulation path needs an actual TensorFlow Federated integration run;
the older centralized autoencoder workflow is not a supported federated
benchmark. The autoencoder architecture remains available as a research helper.
