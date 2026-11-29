"""Materialize an approved MLflow federated checkpoint for API serving."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow.tracking import MlflowClient


ROOT_DIR = Path(__file__).resolve().parent
DEPLOYMENT_DIR = ROOT_DIR / "outputs" / "deployment"
PROMOTION_STATUS_PATH = DEPLOYMENT_DIR / "promotion.json"
DEPLOYED_MODEL_PATH = DEPLOYMENT_DIR / "federated_global_autoencoder.pth"
DEPLOYED_METADATA_PATH = DEPLOYMENT_DIR / "deployed_model.json"
TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"


def main() -> None:
    if not PROMOTION_STATUS_PATH.is_file():
        raise FileNotFoundError(
            f"Promotion decision not found: {PROMOTION_STATUS_PATH}"
        )

    promotion = json.loads(PROMOTION_STATUS_PATH.read_text(encoding="utf-8"))
    if promotion.get("status") != "promoted":
        print(
            "Deployment skipped; the promotion gate rejected this candidate. "
            "Any previously deployed model remains unchanged."
        )
        return

    run_id = promotion.get("candidate_run_id")
    checkpoint_name = promotion.get("checkpoint")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Approved promotion is missing candidate_run_id")
    if checkpoint_name != DEPLOYED_MODEL_PATH.name:
        raise ValueError("Approved promotion references an unexpected checkpoint")

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DEPLOYMENT_DIR) as temporary_directory:
        downloaded_path = client.download_artifacts(
            run_id,
            f"model/{checkpoint_name}",
            temporary_directory,
        )
        temporary_model_path = DEPLOYED_MODEL_PATH.with_suffix(".pth.tmp")
        temporary_model_path.write_bytes(Path(downloaded_path).read_bytes())
        os.replace(temporary_model_path, DEPLOYED_MODEL_PATH)

    deployment = {
        "status": "deployed",
        "model": "Federated global ECG autoencoder",
        "run_id": run_id,
        "model_version": promotion["model_version"],
        "roc_auc": promotion["candidate_roc_auc"],
        "threshold": promotion["threshold"],
        "aggregation": promotion["aggregation"],
        "poisoned_hospital_id": promotion["poisoned_hospital_id"],
    }
    temporary_metadata_path = DEPLOYED_METADATA_PATH.with_suffix(".json.tmp")
    temporary_metadata_path.write_text(
        json.dumps(deployment, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_metadata_path, DEPLOYED_METADATA_PATH)
    print(
        f"Deployed MLflow run {run_id} to {DEPLOYED_MODEL_PATH} "
        f"(ROC-AUC={promotion['candidate_roc_auc']:.4f})"
    )


if __name__ == "__main__":
    main()
