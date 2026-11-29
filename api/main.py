"""FastAPI inference service for the federated global ECG autoencoder."""

import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, FiniteFloat
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from api.observability import (
    DRIFT_DETECTED,
    DRIFT_ENABLED,
    DRIFT_PSI,
    DRIFT_PSI_THRESHOLD,
    DRIFT_SAMPLE_COUNT,
    HTTP_REQUEST_DURATION,
    HTTP_REQUESTS,
    MODEL_INFO,
    MODEL_READY,
    MODEL_THRESHOLD,
    PREDICTIONS,
    RECONSTRUCTION_ERROR,
    metrics_app,
)
from drift_detection import DriftMonitor
from hospital_clients.training import get_reconstruction_errors
from models.autoencoder import ECGAutoencoder


ROOT_DIR = Path(__file__).resolve().parents[1]
DEPLOYMENT_DIR = ROOT_DIR / "outputs" / "deployment"
CHECKPOINT_PATH = DEPLOYMENT_DIR / "federated_global_autoencoder.pth"
DEPLOYED_METADATA_PATH = DEPLOYMENT_DIR / "deployed_model.json"
INPUT_SAMPLES = 200
DEVICE = torch.device("cpu")


class PredictionRequest(BaseModel):
    """One ECG beat represented by 200 numeric samples."""

    samples: list[FiniteFloat] = Field(
        min_length=INPUT_SAMPLES,
        max_length=INPUT_SAMPLES,
    )


class PredictionResponse(BaseModel):
    prediction: Literal["normal", "anomalous"]
    reconstruction_error: float
    threshold: float


def load_deployment_metadata() -> dict[str, object]:
    """Read and validate metadata associated with the promoted checkpoint."""
    if not DEPLOYED_METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"Deployed model metadata not found: {DEPLOYED_METADATA_PATH}"
        )

    try:
        metadata = json.loads(DEPLOYED_METADATA_PATH.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("Deployed model metadata must be a JSON object")
        if metadata.get("status") != "deployed":
            raise ValueError("Deployed model metadata is not marked deployed")
        threshold = float(metadata["threshold"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"The deployed model metadata in {DEPLOYED_METADATA_PATH} is invalid"
        ) from error

    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(
            "The federated anomaly threshold must be finite and greater than zero"
        )
    metadata["threshold"] = threshold
    return metadata


def load_federated_threshold() -> float:
    """Read the calibrated threshold associated with the promoted checkpoint."""
    metadata = load_deployment_metadata()
    return float(metadata["threshold"])


def load_inference_model() -> ECGAutoencoder:
    """Load the existing federated checkpoint onto the CPU."""
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Federated checkpoint not found: {CHECKPOINT_PATH}")

    model = ECGAutoencoder().to(DEVICE)
    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_inference_model()
    metadata = load_deployment_metadata()
    app.state.threshold = float(metadata["threshold"])
    reference = metadata.get("score_reference")
    if reference is None:
        app.state.drift_monitor = None
    elif isinstance(reference, dict):
        app.state.drift_monitor = DriftMonitor(reference)
    else:
        raise ValueError("Deployed score reference must be a JSON object")
    MODEL_THRESHOLD.set(app.state.threshold)
    MODEL_READY.set(1)
    MODEL_INFO.clear()
    MODEL_INFO.labels(str(metadata.get("model_version", "unknown"))).set(1)
    DRIFT_ENABLED.set(1 if app.state.drift_monitor is not None else 0)
    DRIFT_PSI.set(0)
    if app.state.drift_monitor is None:
        DRIFT_PSI_THRESHOLD.set(0)
    else:
        DRIFT_PSI_THRESHOLD.set(
            app.state.drift_monitor.status()["psi_threshold"]
        )
    DRIFT_DETECTED.set(0)
    DRIFT_SAMPLE_COUNT.set(0)
    yield
    MODEL_READY.set(0)


app = FastAPI(
    title="FedHealth-Ops ECG Inference API",
    description=(
        "CPU inference using the federated global ECG autoencoder, with "
        "Prometheus metrics and score-distribution drift monitoring."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def record_http_metrics(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    if request.url.path == "/metrics" or request.url.path.startswith("/metrics/"):
        return await call_next(request)

    start = perf_counter()
    status_code = 500
    endpoint = "unmatched"
    try:
        response = await call_next(request)
        status_code = response.status_code
        route = request.scope.get("route")
        route_path = getattr(route, "path", None)
        endpoint = route_path if isinstance(route_path, str) else "unmatched"
        endpoint = endpoint or "unmatched"
        return response
    finally:
        HTTP_REQUESTS.labels(
            method=request.method,
            endpoint=endpoint,
            status=str(status_code),
        ).inc()
        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=endpoint,
        ).observe(perf_counter() - start)


app.mount("/metrics", metrics_app)


@app.get("/")
def root() -> dict[str, str | int]:
    return {
        "service": "FedHealth-Ops ECG inference API",
        "model": "Federated global ECG autoencoder",
        "input_samples": INPUT_SAMPLES,
        "health": "/health",
        "predict": "/predict",
        "docs": "/docs",
    }


@app.get("/health")
def health(request: Request) -> dict[str, bool | str]:
    model_loaded = getattr(request.app.state, "model", None) is not None
    threshold_loaded = getattr(request.app.state, "threshold", None) is not None
    return {
        "status": "ok" if model_loaded and threshold_loaded else "not_ready",
        "model_loaded": model_loaded,
        "threshold_loaded": threshold_loaded,
    }


@app.get("/drift")
def drift_status(request: Request) -> dict[str, object]:
    monitor: DriftMonitor | None = getattr(
        request.app.state,
        "drift_monitor",
        None,
    )
    if monitor is None:
        return {
            "enabled": False,
            "drift_detected": False,
            "sample_count": 0,
            "reason": (
                "The deployed model has no calibration score reference. "
                "Run the evaluation and deployment pipeline to enable drift checks."
            ),
        }
    return monitor.status()


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    model = getattr(request.app.state, "model", None)
    threshold = getattr(request.app.state, "threshold", None)
    if model is None or threshold is None:
        raise HTTPException(
            status_code=503,
            detail="The federated model or its threshold is not loaded",
        )

    beat = np.asarray([payload.samples], dtype=np.float32)
    reconstruction_error = float(
        get_reconstruction_errors(
            beat,
            model,
            batch_size=1,
            device=DEVICE,
        )[0]
    )
    RECONSTRUCTION_ERROR.observe(reconstruction_error)
    prediction = (
        "anomalous" if reconstruction_error > threshold else "normal"
    )
    PREDICTIONS.labels(prediction=prediction).inc()
    monitor: DriftMonitor | None = getattr(request.app.state, "drift_monitor", None)
    if monitor is not None:
        status = monitor.observe(reconstruction_error, threshold)
        DRIFT_SAMPLE_COUNT.set(status["sample_count"])
        DRIFT_PSI.set(status["psi"] or 0.0)
        DRIFT_DETECTED.set(1 if status["drift_detected"] else 0)
    return PredictionResponse(
        prediction=prediction,
        reconstruction_error=reconstruction_error,
        threshold=threshold,
    )
