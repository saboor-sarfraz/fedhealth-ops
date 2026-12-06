# MLflow Experiment Tracking Guide

This project logs evaluation results to a local MLflow tracking database
(`mlflow.db`) with artifacts stored under `mlruns/`. It does not need a cloud
account, tracking server, or additional Docker service.

## Install and log the evaluation runs

From the project root, install the project requirements and run the tracker:

```bash
pip install -r requirements.txt
python track_experiments.py
```

The tracker reads the results from `outputs/evaluation/`, then creates four
runs in the `FedHealth-Ops` experiment:

- `IsolationForest-Baseline`
- `Local-Only-Autoencoder`
- `Centralized-Pooled-Autoencoder`
- `Federated-Global-Autoencoder`

Each run logs:

- **Metrics:** accuracy, precision, recall, F1-score, and ROC-AUC.
- **Hyperparameters:**
  - Baseline: `n_estimators`, `random_state`, `contamination`.
  - Local autoencoder: `batch_size`, `epochs`, `learning_rate`.
  - Centralized autoencoder: training configuration and all three pooled
    hospital datasets.
  - Federated autoencoder: the same three plus `num_rounds`, `num_hospitals`,
    and the selected aggregation strategy.
- **Training data:** `training_data` (`hospital_A` for baseline/local and
  `hospital_A,hospital_B,hospital_C` for centralized/federated runs), plus the
  threshold calibration parameters. The centralized run is an offline pooled
  benchmark and is never eligible for promotion.
- **Dataset versions:** the DVC md5 hash read from the `data/*.dvc` pointer
  files: `dataset_version_test` (`global_test`), `dataset_version_calibration`
  (`hospital_A`), and one `dataset_version_hospital_<x>` per training hospital.
- **Git commit:** the tag `git_commit` (`unknown` if git is unavailable).
- **Artifacts:** the model checkpoint (`model/`), the evaluation report, and the
  confusion matrix image (`evaluation/`).
- **Federated contribution report:** per-hospital training samples, local
  validation loss, update norm/deviation diagnostics, and Krum selection when
  a federated training run has just completed.

Run the tracker again after regenerating the evaluation CSV to record another
set of four runs.

## Dashboard simulation runs

Each successful run from the local federated dashboard is logged separately
to the `FedHealth-Dashboard-Demo` experiment. Runs include the aggregation
strategy, duration, per-round client validation losses and update diagnostics,
plus the generated checkpoint and contribution report. These fast demo runs
are tagged as local dashboard simulations and have parameters marking them as
not evaluated or promotion-eligible; they do not produce accuracy, ROC-AUC,
or model-registry entries.

Open the MLflow UI and select `FedHealth-Dashboard-Demo` to view them. Logging
happens automatically when a dashboard simulation completes, so merely
opening the MLflow UI does not create a run.

## Model registry

Only a federated autoencoder that passes the configured promotion gate is
registered as `fedhealth-ecg-anomaly-detector`. Centralized and local
comparisons are excluded from model promotion. On approval, a new model version
is created and the `champion` alias is updated. To look up the current champion:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient(tracking_uri="sqlite:///mlflow.db")
print(client.get_model_version_by_alias("fedhealth-ecg-anomaly-detector", "champion"))
```

## View the runs

After tracking completes, start the MLflow UI from the project root with the
command printed by the script:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), select either
`FedHealth-Ops` or `FedHealth-Dashboard-Demo`, and open a run to view its
metrics, parameters, tags, and artifacts. Registered versions and the
`champion` alias are listed on the **Models** tab. Stop the local UI with
`Ctrl+C`.
