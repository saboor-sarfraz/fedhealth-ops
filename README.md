# FedHealth-Ops: Federated MLOps Pipeline for ECG Anomaly Detection

| Student | Roll Number |
| --- | --- |
| Saboor Sarfraz | 23L-0522 |
| Hassan Abaid | 23L-0584 |

Hospitals cannot share patient data, and a single hospital rarely has enough
of it. FedHealth-Ops trains an ECG anomaly detector across three simulated
hospitals with Flower federated learning. Only model weights leave a
hospital, never raw ECG data. The pipeline around the model is versioned,
validated, tracked and reproducible.

- **Data:** MIT-BIH Arrhythmia Database, 200-sample beats around each R-peak.
- **Primary model:** 1D convolutional autoencoder (PyTorch), trained on normal
  beats only; a high reconstruction error flags an anomaly.
- **Federated training:** Flower FedAvg or coordinate-wise trimmed mean, 3
  hospital clients, 5 rounds.
- **Classical baseline:** Isolation Forest (scikit-learn).

## Pipeline

```mermaid
flowchart LR
    A[dvc pull<br/>DagsHub] --> B[data_validation.py<br/>schema + quality + leakage]
    B --> C[train_baseline.py<br/>Isolation Forest]
    C --> D[train_local.py<br/>local autoencoder]
    D --> E[run_federated.py<br/>Flower aggregation]
    E --> F[evaluate_models.py<br/>global test set]
    F --> G[track_experiments.py<br/>MLflow + score reference]
    G --> H[deploy_model.py<br/>approved checkpoint]
    H --> I[Prometheus<br/>metrics + drift alert]
    I --> J[Grafana<br/>operations dashboard]
```

## 1. Versioned data and validation

- All datasets and model artifacts are tracked with DVC. The remote is
  DagsHub: <https://dagshub.com/MHassanAbaid24/fedhealth-ops>.
  - Config: [`.dvc/config`](.dvc/config)
  - Data pointers: [`data/*.npz.dvc`](data/)
  - Model pointers: [`outputs/*.dvc`](outputs/)
- [`data_validation.py`](data_validation.py) runs before any training and
  exits with an error on:
  - missing files or arrays, wrong shape (must be `(N, 200)`), empty arrays,
    non-float data;
  - NaN/Inf values and constant (flat-line) beats;
  - test labels outside `{0, 1}` or a missing class;
  - a patient record shared between hospitals (leakage).
- The training data loader calls the same checks, so corrupted inputs stop
  training before it starts.

```text
PASS hospital_A.npz: x_train=(11421, 200) x_val=(1268, 200)
PASS hospital_B.npz: x_train=(11447, 200) x_val=(1271, 200)
PASS hospital_C.npz: x_train=(11416, 200) x_val=(1268, 200)
PASS global_test.npz: x=(49690, 200) anomalies=13259
```

## 2. Leakage-free splits and baseline

- **Patient-disjoint split** (de Chazal DS1/DS2 protocol, in
  [`prepare_federated_mitbih.py`](prepare_federated_mitbih.py)):
  - Training patients (DS1) are split by record across hospitals A, B and C,
    so no patient appears in two hospitals.
  - The global test set uses only DS2 patients, never seen in training.
  - Thresholds are calibrated on normal Hospital A validation beats only. Test
    labels are used only for the final metrics.
- **Baseline first:** [`train_baseline.py`](train_baseline.py) fits an
  Isolation Forest before the autoencoders train. It is evaluated with the
  same threshold method and logged to MLflow next to them.

## 3. Experiment tracking and registry

[`track_experiments.py`](track_experiments.py) logs one MLflow run per model:

- **Hyperparameters:** epochs, batch size, learning rate, seed, federated
  rounds, aggregation strategy, Isolation Forest settings.
- **Dataset versions:** the DVC md5 of every dataset used, plus the git commit.
- **Metrics:** accuracy, precision, recall, F1-score, ROC-AUC.
- **Artifacts:** model file, confusion matrix, evaluation report.
- **Drift reference:** the deployed model's reconstruction-error distribution
  from normal Hospital A validation beats. Only bucket proportions are
  retained; ECG samples are not stored by the monitoring layer.

All three models are logged. Only the API-compatible federated autoencoder can
be promoted to `fedhealth-ecg-anomaly-detector` with the alias `champion`: it
must meet `PROMOTION_MIN_ROC_AUC` (default `0.75`) and outperform the current
federated champion. A failed gate leaves the alias and deployed model
unchanged. `deploy_model.py` materializes the approved MLflow checkpoint and
its matching threshold for API serving.

The server supports FedAvg and a coordinate-wise median strategy (the
one-trimmed-mean equivalent for three clients). Set
`POISONED_HOSPITAL_ID=A`, `B`, or `C` to apply a deterministic sign-flip
update attack to that client's model update; leave it unset for normal
training. The selected strategy and poisoned client are recorded in MLflow.

### Results (49,690 test beats from unseen patients)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest baseline | 0.590 | 0.380 | 0.851 | 0.525 | **0.790** |
| Local-only autoencoder (Hospital A) | 0.662 | 0.434 | 0.867 | **0.578** | 0.741 |
| Federated autoencoder (FedAvg) | 0.734 | 0.502 | 0.623 | 0.556 | 0.772 |

Exported logs: [`docs/mlflow/mlflow_runs_export.csv`](docs/mlflow/mlflow_runs_export.csv),
[`docs/mlflow/registered_model.json`](docs/mlflow/registered_model.json).

### MLflow runs

![MLflow experiment runs](docs/mlflow/01_experiment_runs.png)

### Parameters, dataset versions and metrics

![Run comparison with parameters and metrics](docs/mlflow/02_runs_compare_params_metrics.png)

### Registered model

![Registered model](docs/mlflow/03_registered_model.png)

![Registered model version 1 with champion alias](docs/mlflow/04_registered_model_version_champion.png)

### Baseline run detail

![Isolation Forest baseline run](docs/mlflow/05_baseline_run_detail.png)

## 4. Reproduce with one command

Set up DagsHub credentials first (see [`DAGSHUB_SETUP.md`](DAGSHUB_SETUP.md)).
Put your token in the ignored, untracked `.env` file in the project root:

```bash
AWS_ACCESS_KEY_ID=<your-dagshub-token>
AWS_SECRET_ACCESS_KEY=<your-dagshub-token>
```

For a local run:

```bash
pip install -r requirements.txt
bash reproduce.sh
```

For Docker:

```bash
docker compose --profile pipeline run --rm pipeline
```

[`reproduce.sh`](reproduce.sh) pulls the data and checkpoints, validates the
data, fits the baseline, evaluates all three models, logs them in MLflow,
applies the promotion gate, and materializes an approved deployment
checkpoint. Set `RETRAIN=1` to also retrain both autoencoders with fixed seeds
(about 50 minutes on CPU).

For a reproducible poisoned-client comparison, run the pipeline twice with
the same poisoned hospital, once per strategy. For example, in PowerShell:

```powershell
$env:RETRAIN = "1"
$env:POISONED_HOSPITAL_ID = "C"
$env:AGGREGATION_STRATEGY = "FedAvg"
& "C:\Program Files\Git\bin\bash.exe" reproduce.sh

$env:AGGREGATION_STRATEGY = "TrimmedMean"
& "C:\Program Files\Git\bin\bash.exe" reproduce.sh
```

Compare the two federated runs in MLflow by `ROC-AUC`, `F1-score`, and the
`aggregation` / `poisoned_hospital_id` tags. MLflow retains each run's metrics
and artifacts even though the evaluation CSV is replaced by each run.

Run the Docker pipeline and refresh the API after promotion, or after a
metadata-only drift-reference update:

```powershell
.\deploy.ps1
```

## 5. Prometheus, Grafana, and drift-triggered retraining

The API exposes request counts, request latency, prediction counts,
reconstruction-error histograms, model readiness, and score-drift status at
`/metrics`. Prometheus scrapes those aggregate metrics; no ECG samples or
patient identifiers are exported.

Start the API and monitoring stack after a model is deployed:

```powershell
docker compose up --build -d api prometheus grafana
```

- Grafana dashboard: <http://localhost:3000> (local development default is
  `admin` / `admin`; change the password at first login).
- Prometheus: <http://localhost:9090>
- API metrics: <http://localhost:8000/metrics>
- Drift status: <http://localhost:8000/drift>

The drift monitor compares a rolling window of 200 reconstruction-error scores
with the promoted model's normal-validation reference using PSI. It waits for
100 predictions before evaluating the window and flags PSI at or above `0.2`.
This is a score-distribution warning, not proof of concept drift; investigate
the data before retraining.

Run `.\deploy.ps1` once before relying on `/drift` if the currently deployed
metadata predates this monitoring change. It attaches a validation reference
to the existing deployed model when needed, without changing its weights.

Run the one-shot retraining check when drift is active:

```powershell
.\venv\python.exe retrain_on_drift.py
```

If drift is detected and the 24-hour cooldown has elapsed, it runs the existing
federated retraining/evaluation pipeline and applies the MLflow promotion gate.
The API restarts only after a candidate is promoted; a rejected candidate
leaves the current model in service. Retraining uses the current DVC-versioned
hospital datasets. Update those datasets first if newer approved training data
is available. The script can be scheduled with Windows Task Scheduler; it is
not a background service by default.

View the runs afterwards:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Guides

- [`DAGSHUB_SETUP.md`](DAGSHUB_SETUP.md): DagsHub remote, tokens, push and pull
- [`DVC_GUIDE.md`](DVC_GUIDE.md): data and model versioning
- [`MLFLOW_GUIDE.md`](MLFLOW_GUIDE.md): experiment tracking and registry
- [`DOCKER_GUIDE.md`](DOCKER_GUIDE.md): federated training and pipeline in Docker
- [`API_GUIDE.md`](API_GUIDE.md): FastAPI model serving
