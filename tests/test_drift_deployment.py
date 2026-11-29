import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import deploy_model


class DriftDeploymentTests(unittest.TestCase):
    def test_existing_deployment_gets_reference_without_changing_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            metadata_path = root / "deployed_model.json"
            model_path = root / "federated_global_autoencoder.pth"
            model_path.write_bytes(b"existing-checkpoint")
            metadata_path.write_text(
                json.dumps(
                    {
                        "status": "deployed",
                        "model_version": "7",
                        "threshold": 1.0,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(deploy_model, "DEPLOYED_METADATA_PATH", metadata_path),
                patch.object(deploy_model, "DEPLOYED_MODEL_PATH", model_path),
                patch("deploy_model.ECGAutoencoder"),
                patch("deploy_model.torch.load", return_value={}),
                patch(
                    "deploy_model.load_hospital_data",
                    return_value=(np.empty((0, 200)), np.empty((0, 200))),
                ),
                patch(
                    "deploy_model.get_reconstruction_errors",
                    return_value=np.array([0.1, 0.4, 0.8, 1.2]),
                ),
            ):
                updated = deploy_model.add_reference_to_existing_deployment()

            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertTrue(updated)
            self.assertEqual(metadata["model_version"], "7")
            self.assertEqual(
                metadata["score_reference"]["calibration_samples"],
                4,
            )
            self.assertEqual(model_path.read_bytes(), b"existing-checkpoint")


if __name__ == "__main__":
    unittest.main()
