"""Train an offline pooled-data autoencoder comparison baseline."""

from pathlib import Path

import numpy as np
import torch

from hospital_clients.training import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    ROOT_DIR,
    SEED,
    load_hospital_data,
    train_local_model,
)
from models.autoencoder import ECGAutoencoder


CENTRALIZED_CHECKPOINT_PATH = ROOT_DIR / "outputs" / "centralized_autoencoder.pth"


def load_pooled_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Pool normal beats for an offline comparison, preserving site validation."""
    hospital_data = [load_hospital_data(hospital_id) for hospital_id in "ABC"]
    training_samples = np.concatenate(
        [train_samples for train_samples, _ in hospital_data],
        axis=0,
    )
    validation_samples = np.concatenate(
        [validation_samples for _, validation_samples in hospital_data],
        axis=0,
    )
    return training_samples, validation_samples


def main() -> None:
    training_samples, validation_samples = load_pooled_training_data()
    torch.manual_seed(SEED)
    model = ECGAutoencoder()
    _, metrics = train_local_model(
        model,
        training_samples,
        validation_samples,
        epochs=DEFAULT_EPOCHS,
        batch_size=DEFAULT_BATCH_SIZE,
        learning_rate=DEFAULT_LEARNING_RATE,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        best_model_path=CENTRALIZED_CHECKPOINT_PATH,
        verbose=True,
        seed=SEED,
    )
    print(
        f"Centralized baseline trained on {len(training_samples)} pooled "
        f"normal beats from hospitals A/B/C; "
        f"best pooled validation loss={metrics.best_val_loss:.6f}",
        flush=True,
    )
    print(f"Checkpoint saved to: {CENTRALIZED_CHECKPOINT_PATH}", flush=True)


if __name__ == "__main__":
    main()
