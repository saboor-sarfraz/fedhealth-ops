"""Score-distribution reference and online drift detection."""

import math
from collections import deque
from collections.abc import Mapping, Sequence
from typing import TypedDict

import numpy as np


SCORE_BIN_UPPER_BOUNDS = (0.5, 1.0, 2.0)
SCORE_BIN_COUNT = len(SCORE_BIN_UPPER_BOUNDS) + 1
DEFAULT_WINDOW_SIZE = 200
DEFAULT_MIN_SAMPLES = 100
DEFAULT_PSI_THRESHOLD = 0.2
PSI_EPSILON = 1e-6


class DriftStatus(TypedDict):
    enabled: bool
    sample_count: int
    window_size: int
    min_samples: int
    psi_threshold: float
    psi: float | None
    drift_detected: bool
    observed_proportions: list[float]


def build_score_reference(
    validation_scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> dict[str, object]:
    """Build normalized reconstruction-error proportions from normal validation data."""
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("The score threshold must be finite and greater than zero")

    scores = np.asarray(validation_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("Validation scores must be a non-empty one-dimensional array")
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Validation scores must be finite and non-negative")

    normalized_scores = scores / threshold
    counts, _ = np.histogram(
        normalized_scores,
        bins=[0.0, *SCORE_BIN_UPPER_BOUNDS, np.inf],
    )
    proportions = counts / counts.sum()
    return {
        "schema_version": 1,
        "bin_upper_bounds": list(SCORE_BIN_UPPER_BOUNDS),
        "expected_proportions": proportions.tolist(),
        "calibration_samples": int(scores.size),
    }


def validate_score_reference(reference: Mapping[str, object]) -> tuple[float, ...]:
    """Validate a serialized score reference and return its proportions."""
    if reference.get("schema_version") != 1:
        raise ValueError("Unsupported score reference schema version")

    bounds = reference.get("bin_upper_bounds")
    if not isinstance(bounds, list) or tuple(bounds) != SCORE_BIN_UPPER_BOUNDS:
        raise ValueError("Score reference has unexpected bin boundaries")

    values = reference.get("expected_proportions")
    if not isinstance(values, list) or len(values) != SCORE_BIN_COUNT:
        raise ValueError("Score reference must contain four expected proportions")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in values
    ):
        raise ValueError("Score reference proportions must be finite and non-negative")

    proportions = tuple(float(value) for value in values)
    if not math.isclose(sum(proportions), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("Score reference proportions must sum to one")
    return proportions


class DriftMonitor:
    """Track a bounded window of prediction scores without retaining ECG inputs."""

    def __init__(
        self,
        reference: Mapping[str, object],
        *,
        window_size: int = DEFAULT_WINDOW_SIZE,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        psi_threshold: float = DEFAULT_PSI_THRESHOLD,
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be greater than zero")
        if min_samples <= 0 or min_samples > window_size:
            raise ValueError("min_samples must be between 1 and window_size")
        if not math.isfinite(psi_threshold) or psi_threshold <= 0:
            raise ValueError("psi_threshold must be finite and greater than zero")

        self._expected_proportions = validate_score_reference(reference)
        self._scores: deque[int] = deque(maxlen=window_size)
        self._window_size = window_size
        self._min_samples = min_samples
        self._psi_threshold = psi_threshold

    def observe(self, reconstruction_error: float, threshold: float) -> DriftStatus:
        """Record one score bucket and return the current drift status."""
        if not math.isfinite(reconstruction_error) or reconstruction_error < 0:
            raise ValueError("Reconstruction error must be finite and non-negative")
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("The score threshold must be finite and greater than zero")

        normalized_score = reconstruction_error / threshold
        bucket = int(
            np.searchsorted(
                SCORE_BIN_UPPER_BOUNDS,
                normalized_score,
                side="right",
            )
        )
        self._scores.append(bucket)
        return self.status()

    def status(self) -> DriftStatus:
        """Return PSI and sample counts for the current bounded score window."""
        sample_count = len(self._scores)
        counts = np.bincount(tuple(self._scores), minlength=SCORE_BIN_COUNT)
        observed = (
            counts / sample_count
            if sample_count
            else np.zeros(SCORE_BIN_COUNT, dtype=np.float64)
        )
        psi: float | None = None
        if sample_count >= self._min_samples:
            expected_smoothed = (
                np.asarray(self._expected_proportions) + PSI_EPSILON
            )
            expected_smoothed /= expected_smoothed.sum()
            observed_smoothed = observed + PSI_EPSILON
            observed_smoothed /= observed_smoothed.sum()
            psi = float(
                np.sum(
                    (observed_smoothed - expected_smoothed)
                    * np.log(observed_smoothed / expected_smoothed)
                )
            )

        return {
            "enabled": True,
            "sample_count": sample_count,
            "window_size": self._window_size,
            "min_samples": self._min_samples,
            "psi_threshold": self._psi_threshold,
            "psi": psi,
            "drift_detected": psi is not None and psi >= self._psi_threshold,
            "observed_proportions": observed.tolist(),
        }
