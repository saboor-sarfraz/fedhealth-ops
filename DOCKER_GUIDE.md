# Docker Guide

## Architecture

Docker Compose builds one shared image for the inference API, federated
training clients/server, Prometheus, and Grafana. Services communicate over the
private `fedhealth-net` bridge network:

- `flower-server` initializes the model, waits for all three clients, runs
  five rounds of the configured aggregation strategy, and saves the final
  state dict plus a per-client contribution report.
- `hospital-a`, `hospital-b`, and `hospital-c` each load only their own normal
  training and validation data, train locally, and send model parameters and
  training metrics to Flower. Raw ECG samples are not sent to the server.
- `api` serves the promoted global model. Prometheus scrapes its aggregate
  metrics, and Grafana displays the provisioned dashboard.

The server has a TCP healthcheck. Compose waits for it to pass before starting
the clients. The Flower client also keeps retrying its connection if the server
is not ready yet.

## Dataset and output mounts

Each client receives exactly one read-only file:

| Service | Host file | Container file |
| --- | --- | --- |
| `hospital-a` | `data/hospital_A.npz` | `/app/data/hospital_A.npz` |
| `hospital-b` | `data/hospital_B.npz` | `/app/data/hospital_B.npz` |
| `hospital-c` | `data/hospital_C.npz` | `/app/data/hospital_C.npz` |

The datasets are not copied into the image. `global_test.npz` is neither mounted
nor used by federated training. The host `outputs/` directory is mounted at
`/app/outputs` in the server container.

## Build and run

From the project root:

```powershell
docker compose build
docker compose up
```

To run detached and follow the logs separately:

```powershell
docker compose up -d
docker compose logs -f
```

Check service status with:

```powershell
docker compose ps
```

During training, the server logs each round and reports the participating
hospitals and their training sample counts. Every round should show
`3/3 hospitals: A, B, C`. The server writes the final model to
`outputs/federated_global_autoencoder.pth` on the host after all five rounds
successfully aggregate.

## Reproduce, promote, and deploy

`reproduce.sh` pulls the DVC data and checkpoints, validates the data, fits
the Isolation Forest baseline, trains the centralized comparison when its
checkpoint is absent, evaluates all four models, and logs them to MLflow.
It then applies the federated promotion gate and materializes an approved
federated checkpoint for the API. By default, local-only and federated models
use DVC-tracked checkpoints. Set `RETRAIN=1` to retrain the local, centralized,
and federated autoencoders; full CPU training takes tens of minutes.

Credentials: put your DagsHub token in an untracked `.env` file in the project
root (`reproduce.sh` loads it), or export it as both variables (see
`DAGSHUB_SETUP.md`):

```bash
export AWS_ACCESS_KEY_ID="<your-dagshub-token>"
export AWS_SECRET_ACCESS_KEY="<your-dagshub-token>"
docker compose --profile pipeline run --rm pipeline
```

On Windows, run `.\deploy.ps1` to execute the pipeline and restart the API
only when the federated candidate passes the promotion gate.

The gate requires ROC-AUC at or above `PROMOTION_MIN_ROC_AUC` (default `0.75`)
and improvement over the existing federated champion. `AGGREGATION_STRATEGY`
supports `FedAvg`, `FedProx`, `FedAdam`, `TrimmedMean`, or `Krum`. FedProx uses
`FEDPROX_MU` (default `0.01`), FedAdam uses `FEDADAM_SERVER_LR` (default
`0.1`), and Krum's `KRUM_NUM_MALICIOUS_CLIENTS` defaults to `0`. Three clients
cannot support Krum's one-malicious-client guarantee; prefer `TrimmedMean` for
the one-extreme-update poisoned-client demo. To simulate a poisoned client
update, set `POISONED_HOSPITAL_ID=A`, `B`, or `C` and optionally
`POISON_STRENGTH` (default `10`). With three clients, `TrimmedMean` uses the
coordinate-wise median, which tolerates one extreme update per coordinate.
The selected strategy and poisoned client are recorded in MLflow. Federated
rounds also record update norms, robust deviation scores, suspected outliers,
per-hospital validation losses, and the selected Krum client.

The centralized comparison intentionally pools hospital files in the
one-shot pipeline. It is an offline benchmark only and is not part of the
federated client/server training path.

Without Docker (Python environment from `requirements.txt` active):

```bash
bash reproduce.sh
```

If `data/` and the checkpoints are already present, skip the download with
`SKIP_DVC_PULL=1`. For Docker, export `SKIP_DVC_PULL` or `RETRAIN` on the host
before `docker compose ... run`. Without credentials and without
`SKIP_DVC_PULL=1`, the script stops at `dvc pull` with a pointer to
`DAGSHUB_SETUP.md`.

The `pipeline` service bind-mounts the whole project directory to `/app`, so
the results land on the host: `data/`, `outputs/` (models,
`outputs/evaluation/` and `outputs/deployment/`), `mlflow.db` and `mlruns/`.
The service is in the `pipeline` profile, so plain `docker compose up` does not
start it. On Linux,
files written by the container are owned by root.

## Prometheus and Grafana

After a model is deployed, start the API and observability services:

```powershell
docker compose up --build -d api prometheus grafana
```

The API exposes aggregate metrics on `/metrics`; Prometheus scrapes the API
over the private Compose network. Grafana is available at
`http://localhost:3000` and Prometheus at `http://localhost:9090`. Both
monitoring UIs bind to localhost. Grafana's local development default is
`admin` / `admin`; change it on first login.

The provisioned dashboard includes request rate, p95 latency, server errors,
prediction rate, score PSI, and drift-window size. Prometheus also defines an
alert for sustained score drift. Metrics contain no raw ECG samples or patient
identifiers.

After upgrading an existing deployment, run `.\deploy.ps1` once to attach the
normal-validation score reference to the current model if it is missing. This
does not replace the weights unless a candidate passes the promotion gate.

## Drift-triggered retraining

The API compares the latest 200 reconstruction-error scores against the
promoted model's normal-validation reference after at least 100 predictions.
PSI `>= 0.2` marks the drift signal active; this is a score-distribution
warning and should be investigated before relying on retraining.

Run the one-shot checker from the host:

```powershell
.\venv\python.exe retrain_on_drift.py
```

When drift is active and the 24-hour cooldown has elapsed, it runs the existing
`RETRAIN=1` pipeline, applies the MLflow promotion gate, and restarts the API
only on promotion. A rejected candidate leaves the current model running.
Retraining uses the current DVC-versioned hospital data; refresh those
datasets before retraining if new approved data is available. The checker can
be scheduled with Windows Task Scheduler but does not run continuously by
default.

## Stop and clean up

Stop and remove the containers and Compose network with:

```powershell
docker compose down
```

This does not delete the host datasets or files in `outputs/`.

## Common issues

- **Docker daemon unavailable:** Start Docker Desktop and wait for the engine
  to become ready, then retry `docker compose build`.
- **Dataset bind mount error:** Run Compose from the project root and check the
  exact case-sensitive names under `data/` (`hospital_A.npz`, etc.). Each file
  must exist on the host.
- **Client cannot connect:** Check `docker compose ps` and
  `docker compose logs flower-server`. The server must become healthy on port
  8080; clients use the Compose DNS name `flower-server`, not `localhost`.
- **No global model on the host:** Check the server logs for five successful
  rounds and verify that the host `outputs/` directory is writable.
- **Slow first build:** PyTorch and scientific Python packages take time to
  download. The image installs the CPU-only PyTorch wheel to avoid CUDA
  libraries.
