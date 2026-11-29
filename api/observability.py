"""Prometheus metrics for the inference API."""

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    make_asgi_app,
)


REGISTRY = CollectorRegistry()

HTTP_REQUESTS = Counter(
    "fedhealth_http_requests_total",
    "HTTP requests served by the inference API",
    ("method", "endpoint", "status"),
    registry=REGISTRY,
)
HTTP_REQUEST_DURATION = Histogram(
    "fedhealth_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ("method", "endpoint"),
    registry=REGISTRY,
)
PREDICTIONS = Counter(
    "fedhealth_predictions_total",
    "ECG predictions by output class",
    ("prediction",),
    registry=REGISTRY,
)
RECONSTRUCTION_ERROR = Histogram(
    "fedhealth_reconstruction_error",
    "Reconstruction error distribution; no ECG samples are stored",
    buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
    registry=REGISTRY,
)
MODEL_THRESHOLD = Gauge(
    "fedhealth_model_threshold",
    "Active anomaly threshold",
    registry=REGISTRY,
)
MODEL_INFO = Gauge(
    "fedhealth_model_info",
    "Currently loaded model version",
    ("model_version",),
    registry=REGISTRY,
)
MODEL_READY = Gauge(
    "fedhealth_model_ready",
    "Whether the model and threshold are loaded",
    registry=REGISTRY,
)
DRIFT_ENABLED = Gauge(
    "fedhealth_drift_monitor_enabled",
    "Whether a calibration reference is available for drift monitoring",
    registry=REGISTRY,
)
DRIFT_PSI = Gauge(
    "fedhealth_score_drift_psi",
    "Population stability index for the rolling reconstruction-error window",
    registry=REGISTRY,
)
DRIFT_PSI_THRESHOLD = Gauge(
    "fedhealth_score_drift_psi_threshold",
    "Configured population stability index threshold",
    registry=REGISTRY,
)
DRIFT_DETECTED = Gauge(
    "fedhealth_drift_detected",
    "Whether score-distribution drift exceeds the configured threshold",
    registry=REGISTRY,
)
DRIFT_SAMPLE_COUNT = Gauge(
    "fedhealth_drift_window_samples",
    "Number of prediction scores in the current drift window",
    registry=REGISTRY,
)

metrics_app = make_asgi_app(registry=REGISTRY)
