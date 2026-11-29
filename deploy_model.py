"""Materialize an approved MLflow federated checkpoint for API serving."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import torch
from mlflow.tracking import MlflowClient

from drift_detection import (
    build_score_reference,
    validate_score_reference,
)
from hospital_clients.training import get_reconstruction_errors, load_hospital_data
from models.autoencoder import ECGAutoencoder


ROOT_DIR = Path(__file__).resolve().parent
DEPLOYMENT_DIR = ROOT_DIR / "outputs" / "deployment"
PROMOTION_STATUS_PATH = DEPLOYMENT_DIR / "promotion.json"
DEPLOYED_MODEL_PATH = DEPLOYMENT_DIR / "federated_global_autoencoder.pth"
DEPLOYED_METADATA_PATH = DEPLOYMENT_DIR / "deployed_model.json"
SCORE_REFERENCE_ARTIFACT = "evaluation/federated_score_reference.json"
TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"


def add_reference_to_existing_deployment() -> bool:
    """Backfill drift calibration without changing an already deployed model."""
    if not DEPLOYED_METADATA_PATH.is_file() or not DEPLOYED_MODEL_PATH.is_file():
        return False

    metadata = json.loads(DEPLOYED_METADATA_PATH.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("status") != "deployed":
        raise ValueError("Existing deployed model metadata is invalid")
    if "score_reference" in metadata:
        reference = metadata["score_reference"]
        if not isinstance(reference, dict):
            raise ValueError("Existing deployed score reference is invalid")
        validate_score_reference(reference)
        return False

    threshold = float(metadata["threshold"])
    model = ECGAutoencoder().to(torch.device("cpu"))
    state_dict = torch.load(
        DEPLOYED_MODEL_PATH,
        map_location=torch.device("cpu"),
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()
    _, validation_samples = load_hospital_data("A")
    validation_scores = get_reconstruction_errors(
        validation_samples,
        model,
        device=torch.device("cpu"),
    )
    metadata["score_reference"] = build_score_reference(
        validation_scores,
        threshold,
    )

    temporary_path = DEPLOYED_METADATA_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, DEPLOYED_METADATA_PATH)
    return True


def mark_deployment_metadata_updated() -> None:
    """Let deployment orchestration restart the API after a metadata backfill."""
    promotion = json.loads(PROMOTION_STATUS_PATH.read_text(encoding="utf-8"))
    if not isinstance(promotion, dict):
        raise ValueError("Promotion status must be a JSON object")
    promotion["deployment_metadata_updated"] = True
    temporary_path = PROMOTION_STATUS_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(promotion, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, PROMOTION_STATUS_PATH)


def main() -> None:
    if not PROMOTION_STATUS_PATH.is_file():
        raise FileNotFoundError(
            f"Promotion decision not found: {PROMOTION_STATUS_PATH}"
        )

    promotion = json.loads(PROMOTION_STATUS_PATH.read_text(encoding="utf-8"))
    if not isinstance(promotion, dict):
        raise ValueError("Promotion status must be a JSON object")
    if promotion.get("status") != "promoted":
        if add_reference_to_existing_deployment():
            mark_deployment_metadata_updated()
            print("Added drift calibration to the existing deployed model.")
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
        reference_path = client.download_artifacts(
            run_id,
            SCORE_REFERENCE_ARTIFACT,
            temporary_directory,
        )
        score_reference = json.loads(
            Path(reference_path).read_text(encoding="utf-8")
        )
        if not isinstance(score_reference, dict):
            raise ValueError("Approved score reference must be a JSON object")
        validate_score_reference(score_reference)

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
        "score_reference": score_reference,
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
