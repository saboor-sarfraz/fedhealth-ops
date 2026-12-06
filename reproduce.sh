#!/usr/bin/env bash
# One-command reproduction: pull the versioned data and checkpoints, validate
# the data, fit the baseline, evaluate every model, and log/register the
# results in MLflow. By default the local and federated autoencoders use the
# DVC-tracked checkpoints. The pooled centralized comparator is trained once
# when its local checkpoint is absent, and again whenever RETRAIN=1.
#
#   bash reproduce.sh                  # evaluate tracked models; train centralized comparator once if missing
#   RETRAIN=1 bash reproduce.sh        # retrain local, centralized, and federated models
#   SKIP_DVC_PULL=1 bash reproduce.sh  # data/ and outputs/ already present, skip dvc pull
#   PYTHON=.venv/bin/python bash reproduce.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# Load DagsHub credentials (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY) from an
# untracked .env file when present; see DAGSHUB_SETUP.md.
if [[ -f .env ]]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

PYTHON="${PYTHON:-python}"

echo "=== [1/9] Pull DVC-tracked data ==="
if [[ "${SKIP_DVC_PULL:-0}" == "1" ]]; then
    echo "SKIP_DVC_PULL=1: skipping dvc pull, using the existing data/ directory."
else
    if [[ -z "${AWS_ACCESS_KEY_ID:-}" || -z "${AWS_SECRET_ACCESS_KEY:-}" ]]; then
        echo "ERROR: AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must both be set" >&2
        echo "to your DagsHub token before 'dvc pull'. See DAGSHUB_SETUP.md (step 4)." >&2
        echo "If data/ is already present, rerun with SKIP_DVC_PULL=1." >&2
        exit 1
    fi
    if ! "$PYTHON" -m dvc pull; then
        echo "ERROR: dvc pull failed. Check your DagsHub token and see DAGSHUB_SETUP.md." >&2
        exit 1
    fi
fi

echo "=== [2/9] Validate data (schema, quality, patient leakage) ==="
"$PYTHON" data_validation.py

echo "=== [3/9] Train Isolation Forest baseline (Hospital A) ==="
"$PYTHON" train_baseline.py

if [[ "${RETRAIN:-0}" == "1" ]]; then
    echo "=== [4/9] Train local-only autoencoder (Hospital A) ==="
    "$PYTHON" train_local.py

    echo "=== [5/9] Train federated autoencoder (Flower, 3 hospitals) ==="
    "$PYTHON" run_federated.py
else
    if [[ "${AGGREGATION_STRATEGY:-FedAvg}" != "FedAvg" || -n "${POISONED_HOSPITAL_ID:-}" ]]; then
        echo "ERROR: Non-default aggregation and poisoned-client runs require RETRAIN=1." >&2
        exit 1
    fi
    echo "=== [4-5/9] Using DVC-tracked local/federated checkpoints (set RETRAIN=1 to retrain) ==="
fi

echo "=== [6/9] Train centralized pooled-data comparison baseline ==="
if [[ "${RETRAIN:-0}" == "1" || ! -f outputs/centralized_autoencoder.pth ]]; then
    "$PYTHON" train_centralized.py
else
    echo "Using existing outputs/centralized_autoencoder.pth (set RETRAIN=1 to retrain)."
fi

echo "=== [7/9] Evaluate all models on the global test set ==="
"$PYTHON" evaluate_models.py

echo "=== [8/9] Log runs and apply the promotion gate in MLflow ==="
"$PYTHON" track_experiments.py

echo "=== [9/9] Deploy an approved federated model artifact ==="
"$PYTHON" deploy_model.py

echo "=== Done. Metrics: outputs/evaluation/model_comparison_metrics.csv; MLflow: mlflow.db + mlruns/ ==="
