# ECG Inference API Guide

The API serves the currently promoted federated autoencoder on CPU. It loads
the checkpoint and its matching calibrated threshold from
`outputs/deployment/`. Run the pipeline first; a candidate must pass the MLflow
promotion gate before it becomes deployable. Rejected candidates leave the
previously deployed model untouched.

The prediction input should follow the same 200-sample preprocessing used for
training. The API converts samples to `float32` and adds the model's channel
dimension; it does not rescale or normalize the beat.

## Start locally

From the project root, install the requirements in the existing Conda
environment and start Uvicorn:

```powershell
.\venv\python.exe -m pip install -r requirements.txt
.\venv\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Check model and threshold loading at `http://127.0.0.1:8000/health`. The
interactive Swagger UI is at `http://127.0.0.1:8000/docs`.
Prometheus metrics are available at `/metrics`, and aggregate score-drift
status is available at `/drift`. The API retains only a bounded window of
reconstruction-error buckets; it does not persist ECG request samples.

## Start with Docker Compose

Run the pipeline and deploy an approved model with the PowerShell helper:

```powershell
.\deploy.ps1
```

The helper restarts the API after promotion, or after a metadata-only drift
reference update; rejected candidates do not replace the current model. The
service is available at `http://localhost:8000`. View logs and stop the API
service with:

```powershell
docker compose logs -f api
docker compose stop api
```

Run `.\deploy.ps1` once after upgrading this feature if the existing deployment
predates score-drift metadata. It adds a validation reference to the current
model when needed and refreshes the API without replacing its weights.

Start the local monitoring stack with:

```powershell
docker compose up -d prometheus grafana
```

Grafana is at `http://localhost:3000` and Prometheus is at
`http://localhost:9090`.

## Local demo shortcuts

From the repository root, use the PowerShell helper instead of remembering
individual commands:

```powershell
.\scripts\demo.ps1 Start
.\scripts\demo.ps1 Status
.\scripts\demo.ps1 Traffic -Count 25
.\scripts\demo.ps1 Drift
.\scripts\demo.ps1 Dashboard
.\scripts\demo.ps1 InferenceUI
.\scripts\demo.ps1 Mlflow
.\scripts\demo.ps1 Retrain
.\scripts\demo.ps1 Stop
```

`Start` and `Stop` manage only the local API, Prometheus, and Grafana. `Traffic`
sends normal held-out beats to the local API. `Drift` restarts the local API to
clear its in-memory score window, then sends a balanced set of 50 normal and 50
anomalous held-out beats. It never calls Cloud Run. The ECG values and labels
are not persisted by the helper. The Grafana dashboard remains on port 3000;
the federated dashboard runs on port 3001 to avoid a port conflict. The UI
actions run in the current terminal; press Ctrl+C to stop them.
When the dashboard simulation completes, it logs a demo-only run to the
`FedHealth-Dashboard-Demo` MLflow experiment. It logs duration and training
diagnostics, but does not evaluate, register, or promote the model.

## Send a prediction request

In Swagger UI, open `POST /predict`, select **Try it out**, and provide an
object with exactly 200 numbers:

```json
{
  "samples": [0.0, 0.0, 0.0]
}
```

The abbreviated array above is illustrative; the actual request must contain
exactly 200 numeric values. In PowerShell, this sends a valid zero-valued test
beat:

```powershell
$samples = @(1..200 | ForEach-Object { 0.0 })
$body = @{ samples = $samples } | ConvertTo-Json -Compress
Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

The response contains a `normal` or `anomalous` prediction, the reconstruction
error, and the federated threshold. Inputs with other than 200 samples return a
validation error (HTTP 422).

## Use the local Node.js inference UI

For local development, the UI forwards requests through the local gcloud
proxy; credentials stay out of browser code. Start the proxy in one PowerShell
terminal:

```powershell
gcloud run services proxy fedhealth-ops-api --region us-central1 --port 8081
```

In another terminal, start the UI:

```powershell
Set-Location 'S:\FedHealth Ops\inference-ui'
npm start
```

Open <http://127.0.0.1:3100>, enter exactly 200 finite numeric values, and
select **Run inference**. The UI displays the model's prediction,
reconstruction error, and threshold. **Fill smoke-test input** inserts 200
zeros for a connectivity check only; it is not a meaningful ECG. Use authorized
test data. The API does not rescale or normalize the samples.

For the public demo, the API's `/docs` and `/predict` endpoints and the
separately deployed Node.js UI are accessible without IAM. Anyone can submit
inference requests, which may incur Cloud Run charges. Do not submit
identifiable patient data; outputs are not medical diagnoses.

Current live links:

- Inference frontend: <https://fedhealth-inference-ui-ekzussiyaq-uc.a.run.app>
- Direct API / Swagger: <https://fedhealth-ops-api-ekzussiyaq-uc.a.run.app/docs>

## Drift-triggered retraining

`GET /drift` reports the score PSI, rolling-window count, and whether drift is
active. Once drift is active, run `.\venv\python.exe retrain_on_drift.py` from
the repository root. It runs the existing federated training and MLflow
promotion pipeline, then restarts the API only if a candidate is promoted.
The script has a 24-hour cooldown and retrains only on the current DVC-tracked
hospital datasets. It does not collect or persist request ECG samples.
