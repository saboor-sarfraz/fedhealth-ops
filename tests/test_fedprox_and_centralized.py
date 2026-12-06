import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from data_validation import DataValidationError, validate_hospital_file
from hospital_clients.training import fedprox_regularization
from train_centralized import load_pooled_training_data


class FedProxTests(unittest.TestCase):
    def test_proximal_penalty_is_zero_at_round_start_and_grows_with_distance(self):
        model = nn.Linear(2, 1, bias=False)
        reference = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        initial_penalty = fedprox_regularization(model, reference, 0.1)
        self.assertEqual(initial_penalty.item(), 0.0)

        with torch.no_grad():
            model.weight.add_(1.0)
        updated_penalty = fedprox_regularization(model, reference, 0.1)
        self.assertGreater(updated_penalty.item(), 0.0)

    def test_proximal_penalty_rejects_invalid_coefficient(self):
        with self.assertRaises(ValueError):
            fedprox_regularization(nn.Linear(1, 1), {}, -0.1)


class CentralizedDataTests(unittest.TestCase):
    def test_centralized_baseline_pools_all_sites_train_and_validation(self):
        site_data = {
            "A": (np.ones((2, 200)), np.ones((1, 200))),
            "B": (np.full((3, 200), 2.0), np.full((2, 200), 2.0)),
            "C": (np.full((4, 200), 3.0), np.full((3, 200), 3.0)),
        }
        with patch(
            "train_centralized.load_hospital_data",
            side_effect=lambda hospital_id: site_data[hospital_id],
        ):
            training, validation = load_pooled_training_data()

        self.assertEqual(training.shape, (9, 200))
        self.assertEqual(validation.shape, (6, 200))
        self.assertEqual(
            np.unique(training[:, 0]).tolist(),
            [1.0, 2.0, 3.0],
        )

    def test_hospital_files_require_record_metadata_for_partition_checks(self):
        samples = np.tile(np.linspace(-1.0, 1.0, 200), (2, 1))
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "hospital_A.npz"
            np.savez(
                path,
                x_train=samples,
                x_val=samples,
            )
            with self.assertRaisesRegex(DataValidationError, "records"):
                validate_hospital_file(path)


if __name__ == "__main__":
    unittest.main()
