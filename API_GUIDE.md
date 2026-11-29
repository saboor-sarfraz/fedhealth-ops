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

## Start with Docker Compose

Run the pipeline and deploy an approved model with the PowerShell helper:

```powershell
.\deploy.ps1
```

The helper starts/restarts the API only after a candidate is promoted. The
service is available at `http://localhost:8000`. View logs and stop the API
service with:

```powershell
docker compose logs -f api
docker compose stop api
```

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
