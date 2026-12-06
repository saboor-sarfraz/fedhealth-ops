"""Generate local inference traffic for the FedHealth monitoring demo."""

import argparse
import json
import math
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
TEST_DATA_PATH = ROOT_DIR / "data" / "global_test.npz"
DEFAULT_API_URL = "http://127.0.0.1:8000"
INPUT_SAMPLES = 200
PREDICTIONS = ("normal", "anomalous")


def validate_api_url(api_url: str) -> str:
    parsed = urlparse(api_url)
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("The API URL has an invalid port") from error

    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError(
            "Demo traffic is restricted to a local API URL "
            "(http://127.0.0.1:8000 by default)"
        )
    return api_url.rstrip("/")


def read_json(url: str) -> dict[str, object]:
    with urlopen(url, timeout=10) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object from {url}")
    return result


def load_test_data() -> tuple[np.ndarray, np.ndarray]:
    if not TEST_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Test data not found: {TEST_DATA_PATH}. Restore the DVC-tracked "
            "data/global_test.npz before generating demo traffic."
        )

    with np.load(TEST_DATA_PATH, allow_pickle=False) as data:
        if not {"x", "y"}.issubset(data.files):
            raise ValueError("global_test.npz must contain 'x' and 'y' arrays")
        x = data["x"]
        y = data["y"]

    if x.ndim != 2 or x.shape[1] != INPUT_SAMPLES:
        raise ValueError(f"Expected test beats shaped (N, {INPUT_SAMPLES})")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("Test labels must be a one-dimensional array matching x")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Test labels must use 0 for normal and 1 for anomaly")
    return x, y


def choose_indices(
    y: np.ndarray,
    mode: str,
    count: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if mode == "traffic":
        classes = ((0, count),)
    else:
        classes = ((0, 50), (1, 50))

    selected = []
    for label, amount in classes:
        candidates = np.flatnonzero(y == label)
        if candidates.size < amount:
            raise ValueError(
                f"Need {amount} examples with label {label}, "
                f"but only found {candidates.size}"
            )
        selected.extend(rng.choice(candidates, size=amount, replace=False))

    indices = np.asarray(selected, dtype=np.int64)
    rng.shuffle(indices)
    return indices


def post_prediction(api_url: str, samples: np.ndarray) -> str:
    if samples.shape != (INPUT_SAMPLES,) or not np.isfinite(samples).all():
        raise ValueError("Each beat must contain 200 finite numeric samples")

    body = json.dumps({"samples": samples.astype(float).tolist()}).encode("utf-8")
    request = Request(
        f"{api_url}/predict",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=20) as response:
        result = json.load(response)
    if not isinstance(result, dict) or result.get("prediction") not in PREDICTIONS:
        raise ValueError("The API returned an invalid prediction response")
    return str(result["prediction"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("traffic", "drift"),
        default="traffic",
        help="traffic sends normal-only examples; drift sends 50 from each class",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=25,
        help="number of normal examples to send in traffic mode (default: 25)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--delay-seconds", type=float, default=0.05)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    args = parser.parse_args()

    if args.count < 1:
        parser.error("--count must be a positive integer")
    if not math.isfinite(args.delay_seconds) or args.delay_seconds < 0:
        parser.error("--delay-seconds must be finite and non-negative")

    try:
        api_url = validate_api_url(args.api_url)
        health = read_json(f"{api_url}/health")
        if health.get("status") != "ok":
            raise RuntimeError("The local inference API is not ready")

        x, y = load_test_data()
        indices = choose_indices(y, args.mode, args.count, args.seed)
        predictions = {label: 0 for label in PREDICTIONS}
        for index in indices:
            predictions[post_prediction(api_url, x[index])] += 1
            if args.delay_seconds:
                time.sleep(args.delay_seconds)

        print(f"Sent {len(indices)} held-out ECG beats to {api_url}.")
        print(f"Aggregate model predictions: {predictions}")
        print("Only the local API was contacted; labels and ECG samples were not persisted.")

        drift = read_json(f"{api_url}/drift")
        if not drift.get("enabled"):
            print("Drift monitoring is disabled for this deployment.")
        elif drift.get("psi") is None:
            print(
                "Drift is not evaluated yet: "
                f"{drift.get('sample_count', 0)}/{drift.get('min_samples', 100)} "
                "scores in the current window."
            )
        else:
            print(
                "Drift status: "
                f"{'ACTIVE' if drift.get('drift_detected') else 'not active'}; "
                f"PSI {float(drift['psi']):.3f} "
                f"(threshold {float(drift['psi_threshold']):.2f}); "
                f"{drift['sample_count']}/{drift['window_size']} scores."
            )
        return 0
    except (OSError, ValueError, RuntimeError, URLError, json.JSONDecodeError) as error:
        print(f"Demo traffic failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
