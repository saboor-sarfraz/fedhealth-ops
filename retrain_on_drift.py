"""Run the existing retraining and promotion pipeline when score drift is active."""

import json
import os
import subprocess
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen


ROOT_DIR = Path(__file__).resolve().parent
DEPLOYMENT_DIR = ROOT_DIR / "outputs" / "deployment"
RETRAINING_STATE_PATH = DEPLOYMENT_DIR / "drift_retraining.json"
PROMOTION_STATUS_PATH = DEPLOYMENT_DIR / "promotion.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_COOLDOWN = timedelta(hours=24)


def should_retrain(
    drift_status: Mapping[str, object],
    last_attempt: datetime | None,
    now: datetime,
    cooldown: timedelta = DEFAULT_COOLDOWN,
) -> bool:
    """Require enabled drift monitoring, detected drift, and an expired cooldown."""
    if drift_status.get("enabled") is not True:
        raise RuntimeError("Drift monitoring is not enabled for the deployed model")
    if drift_status.get("drift_detected") is not True:
        return False
    return last_attempt is None or now - last_attempt >= cooldown


def read_drift_status(api_url: str) -> dict[str, object]:
    """Fetch the aggregate drift status without sending or storing ECG inputs."""
    with urlopen(f"{api_url.rstrip('/')}/drift", timeout=10) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError("The API drift endpoint must return a JSON object")
    return result


def read_last_attempt() -> datetime | None:
    if not RETRAINING_STATE_PATH.is_file():
        return None
    state = json.loads(RETRAINING_STATE_PATH.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or not isinstance(
        state.get("last_attempted_at"),
        str,
    ):
        raise ValueError(f"Invalid retraining state: {RETRAINING_STATE_PATH}")
    return datetime.fromisoformat(state["last_attempted_at"])


def write_retraining_state(state: dict[str, object]) -> None:
    DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = RETRAINING_STATE_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(state, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, RETRAINING_STATE_PATH)


def refresh_api() -> None:
    subprocess.run(
        ["docker", "compose", "up", "--build", "--force-recreate", "-d", "api"],
        cwd=ROOT_DIR,
        check=True,
    )


def main() -> None:
    api_url = os.environ.get("FEDHEALTH_API_URL", DEFAULT_API_URL)
    now = datetime.now(timezone.utc)
    drift_status = read_drift_status(api_url)
    last_attempt = read_last_attempt()
    if not should_retrain(drift_status, last_attempt, now):
        print("No retraining needed: drift is not active or cooldown has not elapsed.")
        return

    state: dict[str, object] = {
        "last_attempted_at": now.isoformat(),
        "drift_psi": drift_status.get("psi"),
        "status": "started",
    }
    write_retraining_state(state)

    environment = os.environ.copy()
    environment["RETRAIN"] = "1"
    subprocess.run(
        [
            "docker",
            "compose",
            "--profile",
            "pipeline",
            "run",
            "--build",
            "--rm",
            "pipeline",
        ],
        cwd=ROOT_DIR,
        env=environment,
        check=True,
    )

    promotion = json.loads(PROMOTION_STATUS_PATH.read_text(encoding="utf-8"))
    if not isinstance(promotion, dict):
        raise ValueError("Promotion status must be a JSON object")
    if (
        promotion.get("status") == "promoted"
        or promotion.get("deployment_metadata_updated") is True
    ):
        refresh_api()
        state["status"] = (
            "promoted"
            if promotion.get("status") == "promoted"
            else "reference_updated"
        )
        print("API refreshed; check /health and the Grafana dashboard.")
    else:
        state["status"] = "rejected"
        print("Promotion gate rejected the candidate; the current API model remains.")
    write_retraining_state(state)


if __name__ == "__main__":
    main()
