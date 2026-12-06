import unittest
from unittest.mock import patch

import numpy as np
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters
from flwr.server.strategy import FedAdam, FedAvg

from hospital_clients import server


class FederatedStrategyConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.parameters = ndarrays_to_parameters(
            [np.array([1.0, 2.0], dtype=np.float32)]
        )

    def test_all_proposal_strategies_construct_with_shared_client_requirements(self):
        for strategy_name in (
            "FedAvg",
            "FedProx",
            "FedAdam",
            "TrimmedMean",
            "Krum",
        ):
            with self.subTest(strategy=strategy_name):
                with patch.object(server, "AGGREGATION_STRATEGY", strategy_name):
                    strategy = server.create_strategy(self.parameters)

                self.assertEqual(strategy.min_fit_clients, server.NUM_HOSPITALS)
                self.assertEqual(strategy.min_evaluate_clients, server.NUM_HOSPITALS)
                self.assertEqual(strategy.min_available_clients, server.NUM_HOSPITALS)
                self.assertEqual(strategy.successful_rounds, 0)
                self.assertEqual(len(strategy.current_parameters), 1)
                if strategy_name == "FedAdam":
                    self.assertIsInstance(strategy, FedAdam)
                else:
                    self.assertIsInstance(strategy, FedAvg)

    def test_fedprox_client_configuration_only_enables_proximal_term_for_fedprox(self):
        for strategy_name, expected_mu in (("FedProx", server.FEDPROX_MU), ("FedAvg", 0.0)):
            with self.subTest(strategy=strategy_name):
                with patch.object(server, "AGGREGATION_STRATEGY", strategy_name):
                    strategy = server.create_strategy(self.parameters)
                    config = strategy.on_fit_config_fn(1)
                self.assertEqual(config["fedprox_mu"], expected_mu)

    def test_strategy_passes_configured_local_epoch_count_to_clients(self):
        with patch.object(server, "LOCAL_EPOCHS", 1):
            strategy = server.create_strategy(self.parameters)
            config = strategy.on_fit_config_fn(1)

        self.assertEqual(config["local_epochs"], 1)

    def test_strategies_aggregate_updates_and_track_per_client_contributions(self):
        global_parameters = [np.array([0.0], dtype=np.float32)]
        client_updates = [
            np.array([1.0], dtype=np.float32),
            np.array([1.1], dtype=np.float32),
            np.array([100.0], dtype=np.float32),
        ]
        fit_results = [
            (
                    object(),
                    FitRes(
                        status=Status(code=Code.OK, message=""),
                        parameters=ndarrays_to_parameters([parameters]),
                        num_examples=10,
                        metrics={
                            "hospital_id": hospital_id,
                            "val_loss": 0.1,
                            "poisoned_update": int(hospital_id == "C"),
                        },
                    ),
            )
            for hospital_id, parameters in zip("ABC", client_updates)
        ]

        for strategy_name in ("FedAvg", "FedAdam", "TrimmedMean", "Krum"):
            with self.subTest(strategy=strategy_name):
                    with patch.object(server, "AGGREGATION_STRATEGY", strategy_name):
                        strategy = server.create_strategy(
                            ndarrays_to_parameters(global_parameters)
                        )
                        aggregated, _ = strategy.aggregate_fit(1, fit_results, [])

                    self.assertIsNotNone(aggregated)
                    self.assertEqual(strategy.successful_rounds, 1)
                    self.assertEqual(len(strategy.contribution_records), 1)
                    clients = strategy.contribution_records[0]["clients"]
                    self.assertEqual(len(clients), 3)
                    self.assertTrue(clients[2]["suspected_outlier"])
                    if strategy_name == "Krum":
                        self.assertEqual(
                            strategy.contribution_records[0]["selected_hospital_id"],
                            "A",
                        )


if __name__ == "__main__":
    unittest.main()
