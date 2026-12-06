"""Flower server process for the three hospital clients."""

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from flwr.common import FitRes, Parameters, Scalar, ndarrays_to_parameters
from flwr.common import parameters_to_ndarrays
from flwr.server import ServerConfig, start_server
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAdam, FedAvg

from hospital_clients.aggregation import (
    coordinatewise_median,
    diagnose_client_updates,
    krum_select_update,
)
from hospital_clients.training import (
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    SEED,
    ROOT_DIR,
)
from models.autoencoder import ECGAutoencoder


NUM_HOSPITALS = 3
NUM_ROUNDS = int(os.environ.get("FEDERATED_NUM_ROUNDS", "5"))
LOCAL_EPOCHS = int(
    os.environ.get("FEDERATED_LOCAL_EPOCHS", str(DEFAULT_EPOCHS))
)
HOSPITAL_IDS = {"A", "B", "C"}
SERVER_BIND_ADDRESS = os.environ.get(
    "SERVER_BIND_ADDRESS",
    "127.0.0.1:8080",
)
OUTPUT_DIR = Path(
    os.environ.get("FEDERATED_OUTPUT_DIR", str(ROOT_DIR / "outputs"))
).resolve()
GLOBAL_MODEL_PATH = OUTPUT_DIR / "federated_global_autoencoder.pth"
CONTRIBUTIONS_PATH = OUTPUT_DIR / "federated_client_contributions.json"
SUPPORTED_STRATEGIES = {"FedAvg", "FedProx", "FedAdam", "TrimmedMean", "Krum"}
AGGREGATION_STRATEGY = os.environ.get(
    "AGGREGATION_STRATEGY",
    "FedAvg",
).strip()
FEDPROX_MU = float(os.environ.get("FEDPROX_MU", "0.01"))
FEDADAM_SERVER_LR = float(os.environ.get("FEDADAM_SERVER_LR", "0.1"))
KRUM_NUM_MALICIOUS_CLIENTS = int(
    os.environ.get("KRUM_NUM_MALICIOUS_CLIENTS", "0")
)
POISONED_HOSPITAL_ID = os.environ.get(
    "POISONED_HOSPITAL_ID",
    "",
).strip().upper()
POISON_STRENGTH = float(os.environ.get("POISON_STRENGTH", "10"))

if NUM_ROUNDS <= 0:
    raise ValueError("FEDERATED_NUM_ROUNDS must be greater than zero")
if LOCAL_EPOCHS <= 0:
    raise ValueError("FEDERATED_LOCAL_EPOCHS must be greater than zero")
if AGGREGATION_STRATEGY not in SUPPORTED_STRATEGIES:
    raise ValueError(
        "AGGREGATION_STRATEGY must be one of "
        + ", ".join(sorted(SUPPORTED_STRATEGIES))
    )
if not np.isfinite(FEDPROX_MU) or FEDPROX_MU < 0:
    raise ValueError("FEDPROX_MU must be finite and non-negative")
if not np.isfinite(FEDADAM_SERVER_LR) or FEDADAM_SERVER_LR <= 0:
    raise ValueError("FEDADAM_SERVER_LR must be finite and positive")
if KRUM_NUM_MALICIOUS_CLIENTS < 0:
    raise ValueError("KRUM_NUM_MALICIOUS_CLIENTS must be non-negative")
if (
    AGGREGATION_STRATEGY == "Krum"
    and NUM_HOSPITALS < 2 * KRUM_NUM_MALICIOUS_CLIENTS + 3
):
    raise ValueError(
        "Krum requires NUM_HOSPITALS >= 2 * KRUM_NUM_MALICIOUS_CLIENTS + 3"
    )
if POISONED_HOSPITAL_ID not in {"", "A", "B", "C"}:
    raise ValueError("POISONED_HOSPITAL_ID must be empty or one of A, B, or C")
if not math.isfinite(POISON_STRENGTH) or POISON_STRENGTH <= 0:
    raise ValueError("POISON_STRENGTH must be a positive finite number")


def aggregate_fit_metrics(
    results: list[tuple[int, dict[str, Scalar]]],
) -> dict[str, Scalar]:
    """Report each client's local validation loss and its training-set size."""
    if not results:
        return {}

    total_examples = sum(num_examples for num_examples, _ in results)
    weighted_val_loss = sum(
        num_examples * float(metrics["val_loss"])
        for num_examples, metrics in results
    ) / total_examples
    return {"weighted_val_loss": weighted_val_loss}


def aggregate_evaluate_metrics(
    results: list[tuple[int, dict[str, Scalar]]],
) -> dict[str, Scalar]:
    """Report validation loss on the updated global model for each hospital."""
    if not results:
        return {}

    total_examples = sum(num_examples for num_examples, _ in results)
    weighted_val_loss = sum(
        num_examples * float(metrics["val_loss"])
        for num_examples, metrics in results
    ) / total_examples
    return {"weighted_val_loss": weighted_val_loss}


class ReportingFitMixin:
    """Record client contributions for any Flower strategy in this project."""

    final_parameters: list[np.ndarray]
    current_parameters: list[np.ndarray]
    successful_rounds: int
    contribution_records: list[dict[str, object]]

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[BaseException | tuple[ClientProxy, FitRes]],
    ) -> tuple[Parameters | None, dict[str, Scalar] | None]:
        participating = {
            str(fit_res.metrics.get("hospital_id", "unknown"))
            for _, fit_res in results
        }
        print(
            f"\n[Round {server_round}/{NUM_ROUNDS}] "
            f"Received updates from {len(participating)}/{NUM_HOSPITALS} "
            f"hospitals: {', '.join(sorted(participating)) or 'none'}",
            flush=True,
        )
        if participating != HOSPITAL_IDS:
            raise RuntimeError(
                f"Round {server_round} expected hospitals "
                f"{sorted(HOSPITAL_IDS)}, received {sorted(participating)}"
            )

        # Fixed client order keeps aggregation and diagnostic output reproducible.
        results = sorted(
            results,
            key=lambda item: str(item[1].metrics.get("hospital_id", "")),
        )
        hospital_ids = [
            str(fit_res.metrics.get("hospital_id", "unknown"))
            for _, fit_res in results
        ]
        client_parameters = [
            parameters_to_ndarrays(fit_res.parameters)
            for _, fit_res in results
        ]
        diagnostics = diagnose_client_updates(
            hospital_ids,
            self.current_parameters,
            client_parameters,
        )
        for (_, fit_res), diagnostic in zip(results, diagnostics):
            hospital_id = diagnostic["hospital_id"]
            val_loss = float(fit_res.metrics["val_loss"])
            print(
                f"  Hospital {hospital_id}: "
                f"train_samples={fit_res.num_examples}, "
                f"local_val_loss={val_loss:.6f}, "
                f"update_l2_norm={diagnostic['update_l2_norm']:.6f}, "
                f"deviation_score={diagnostic['deviation_score']:.3f}, "
                f"suspected_outlier={diagnostic['suspected_outlier']}",
                flush=True,
            )

        selected_hospital_id: str | None = None
        if AGGREGATION_STRATEGY == "TrimmedMean":
            aggregated = ndarrays_to_parameters(
                coordinatewise_median(client_parameters)
            )
            metrics: dict[str, Scalar] = aggregate_fit_metrics(
                [
                    (fit_res.num_examples, fit_res.metrics)
                    for _, fit_res in results
                ]
            )
        elif AGGREGATION_STRATEGY == "Krum":
            selected_index, selected_parameters, krum_scores = krum_select_update(
                client_parameters,
                KRUM_NUM_MALICIOUS_CLIENTS,
            )
            selected_hospital_id = hospital_ids[selected_index]
            aggregated = ndarrays_to_parameters(selected_parameters)
            metrics = aggregate_fit_metrics(
                [
                    (fit_res.num_examples, fit_res.metrics)
                    for _, fit_res in results
                ]
            )
            print(
                f"  Krum selected Hospital {selected_hospital_id}; "
                f"scores={krum_scores}",
                flush=True,
            )
        else:
            aggregated, metrics = super().aggregate_fit(
                server_round,
                results,
                failures,
            )
        if aggregated is not None:
            self.final_parameters = parameters_to_ndarrays(aggregated)
            self.current_parameters = self.final_parameters
            self.successful_rounds += 1
            self.contribution_records.append(
                {
                    "round": server_round,
                    "strategy": AGGREGATION_STRATEGY,
                    "selected_hospital_id": selected_hospital_id,
                    "clients": [
                        {
                            **diagnostic,
                            "train_samples": fit_res.num_examples,
                            "validation_loss": float(fit_res.metrics["val_loss"]),
                            "poisoned_update": bool(
                                fit_res.metrics.get("poisoned_update", 0)
                            ),
                        }
                        for (_, fit_res), diagnostic in zip(results, diagnostics)
                    ],
                }
            )
        return aggregated, metrics


class ReportingFedAvg(ReportingFitMixin, FedAvg):
    """FedAvg, FedProx, or Krum strategy with contribution reporting."""


class ReportingFedAdam(ReportingFitMixin, FedAdam):
    """FedAdam strategy with contribution reporting."""


def create_strategy(initial_parameters: Parameters) -> ReportingFitMixin:
    """Construct the selected Flower strategy and attach its initial state."""
    strategy_class = (
        ReportingFedAdam
        if AGGREGATION_STRATEGY == "FedAdam"
        else ReportingFedAvg
    )
    strategy_options: dict[str, object] = {}
    if AGGREGATION_STRATEGY == "FedAdam":
        strategy_options["eta"] = FEDADAM_SERVER_LR

    fedprox_mu = FEDPROX_MU if AGGREGATION_STRATEGY == "FedProx" else 0.0

    strategy = strategy_class(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=NUM_HOSPITALS,
        min_evaluate_clients=NUM_HOSPITALS,
        min_available_clients=NUM_HOSPITALS,
        accept_failures=False,
        initial_parameters=initial_parameters,
        on_fit_config_fn=lambda server_round: {
            "local_epochs": LOCAL_EPOCHS,
            "learning_rate": DEFAULT_LEARNING_RATE,
            "fedprox_mu": fedprox_mu,
            "poisoned_hospital_id": POISONED_HOSPITAL_ID,
            "poison_strength": POISON_STRENGTH,
        },
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
        evaluate_metrics_aggregation_fn=aggregate_evaluate_metrics,
        **strategy_options,
    )
    strategy.final_parameters = parameters_to_ndarrays(initial_parameters)
    strategy.current_parameters = strategy.final_parameters
    strategy.successful_rounds = 0
    strategy.contribution_records = []
    return strategy


def main() -> None:
    torch.manual_seed(SEED)
    model = ECGAutoencoder()
    initial_parameters = ndarrays_to_parameters(
        [value.detach().cpu().numpy() for value in model.state_dict().values()]
    )
    strategy = create_strategy(initial_parameters)

    print(
        f"Starting Flower {AGGREGATION_STRATEGY}: {NUM_HOSPITALS} hospitals, "
        f"{NUM_ROUNDS} rounds, {LOCAL_EPOCHS} local epochs per round.",
        flush=True,
    )
    start_server(
        server_address=SERVER_BIND_ADDRESS,
        config=ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    if strategy.successful_rounds != NUM_ROUNDS:
        raise RuntimeError(
            f"Only {strategy.successful_rounds}/{NUM_ROUNDS} rounds "
            "successfully aggregated; refusing to save a partial model."
        )

    final_model = ECGAutoencoder()
    final_model.load_state_dict(
        {
            name: torch.as_tensor(value)
            for name, value in zip(
                final_model.state_dict(),
                strategy.final_parameters,
            )
        }
    )
    GLOBAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final_model.state_dict(), GLOBAL_MODEL_PATH)
    CONTRIBUTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = CONTRIBUTIONS_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(
            {
                "strategy": AGGREGATION_STRATEGY,
                "num_hospitals": NUM_HOSPITALS,
                "num_rounds": NUM_ROUNDS,
                "rounds": strategy.contribution_records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, CONTRIBUTIONS_PATH)
    print(f"Final global model saved to: {GLOBAL_MODEL_PATH}", flush=True)
    print(
        f"Client contribution report saved to: {CONTRIBUTIONS_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
