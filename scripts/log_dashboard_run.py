"""Log a completed local dashboard simulation to its own MLflow experiment."""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


ROOT_DIR = Path(__file__).resolve().parents[1]
DASHBOARD_RUNS_DIR = ROOT_DIR / "outputs" / "dashboard-runs"
TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"
ARTIFACT_LOCATION = (ROOT_DIR / "mlruns").as_uri()
EXPERIMENT_NAME = "FedHealth-Dashboard-Demo"
CLIENT_IDS = ("A", "B", "C")
SUPPORTED_STRATEGIES = ("FedAvg", "FedProx", "FedAdam", "TrimmedMean", "Krum")


def parse_timestamp(value: str, name: str) -> datetime:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{name} must be an ISO-8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise ValueError(f"{name} must include a timezone")
    return timestamp


def finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def load_run_artifacts(
    output_directory: Path,
    strategy: str,
    num_rounds: int,
) -> tuple[dict[str, object], Path, Path]:
    runs_root = DASHBOARD_RUNS_DIR.resolve(strict=True)
    output_directory = output_directory.resolve(strict=True)
    try:
        output_directory.relative_to(runs_root)
    except ValueError as error:
        raise ValueError(
            "Dashboard run artifacts must be inside outputs/dashboard-runs"
        ) from error

    checkpoint = output_directory / "federated_global_autoencoder.pth"
    report_path = output_directory / "federated_client_contributions.json"
    if not checkpoint.is_file() or not report_path.is_file():
        raise FileNotFoundError(
            "Completed dashboard run is missing its checkpoint or contribution report"
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("Contribution report must be a JSON object")
    if report.get("strategy") != strategy:
        raise ValueError("Contribution report strategy does not match the run")
    rounds = report.get("rounds")
    if not isinstance(rounds, list) or len(rounds) != num_rounds:
        raise ValueError("Contribution report has an unexpected number of rounds")
    if report.get("num_rounds") != num_rounds:
        raise ValueError("Contribution report num_rounds does not match the run")
    return report, checkpoint, report_path


def get_or_create_experiment(client: MlflowClient) -> str:
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is not None:
        return experiment.experiment_id
    return client.create_experiment(
        EXPERIMENT_NAME,
        artifact_location=ARTIFACT_LOCATION,
    )


def log_dashboard_run(args: argparse.Namespace) -> str:
    if args.strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"Unsupported aggregation strategy: {args.strategy}")
    if args.num_rounds <= 0 or args.local_epochs <= 0:
        raise ValueError("Round and epoch counts must be positive")
    if not args.dashboard_run_id.strip():
        raise ValueError("Dashboard run ID cannot be empty")

    started_at = parse_timestamp(args.started_at, "started-at")
    completed_at = parse_timestamp(args.completed_at, "completed-at")
    duration_seconds = (completed_at - started_at).total_seconds()
    if not math.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError("Completed time must not precede start time")

    report, checkpoint, report_path = load_run_artifacts(
        Path(args.output_directory),
        args.strategy,
        args.num_rounds,
    )
    rounds = report["rounds"]
    round_metrics: list[tuple[str, float, int]] = []
    for expected_round, round_report in enumerate(rounds, start=1):
        if not isinstance(round_report, dict):
            raise ValueError(f"Round {expected_round} must be a JSON object")
        if round_report.get("round") != expected_round:
            raise ValueError("Contribution report rounds must be in order")
        clients = round_report.get("clients")
        if not isinstance(clients, list) or len(clients) != len(CLIENT_IDS):
            raise ValueError(f"Round {expected_round} must contain all three clients")

        seen_clients: set[str] = set()
        losses: list[float] = []
        total_train_samples = 0
        for client in clients:
            if not isinstance(client, dict):
                raise ValueError(f"Round {expected_round} client must be an object")
            hospital_id = client.get("hospital_id")
            if hospital_id not in CLIENT_IDS or hospital_id in seen_clients:
                raise ValueError(f"Round {expected_round} has an invalid client ID")
            seen_clients.add(hospital_id)

            loss = finite_number(
                client.get("validation_loss"),
                f"round {expected_round} hospital {hospital_id} validation_loss",
            )
            train_samples = client.get("train_samples")
            if (
                isinstance(train_samples, bool)
                or not isinstance(train_samples, int)
                or train_samples <= 0
            ):
                raise ValueError(
                    f"Round {expected_round} hospital {hospital_id} "
                    "train_samples must be a positive integer"
                )
            losses.append(loss)
            total_train_samples += train_samples
            round_metrics.extend(
                [
                    (
                        f"hospital_{hospital_id}_local_validation_loss",
                        loss,
                        expected_round,
                    ),
                    (
                        f"hospital_{hospital_id}_update_l2_norm",
                        finite_number(
                            client.get("update_l2_norm"),
                            f"round {expected_round} hospital {hospital_id} "
                            "update_l2_norm",
                        ),
                        expected_round,
                    ),
                    (
                        f"hospital_{hospital_id}_deviation_score",
                        finite_number(
                            client.get("deviation_score"),
                            f"round {expected_round} hospital {hospital_id} "
                            "deviation_score",
                        ),
                        expected_round,
                    ),
                ]
            )
            suspected_outlier = client.get("suspected_outlier")
            if not isinstance(suspected_outlier, bool):
                raise ValueError(
                    f"Round {expected_round} hospital {hospital_id} "
                    "suspected_outlier must be a boolean"
                )
            round_metrics.append(
                (
                    f"hospital_{hospital_id}_suspected_outlier",
                    float(suspected_outlier),
                    expected_round,
                )
            )

        if seen_clients != set(CLIENT_IDS):
            raise ValueError(f"Round {expected_round} is missing a hospital")
        round_metrics.extend(
            [
                (
                    "mean_client_local_validation_loss",
                    sum(losses) / len(losses),
                    expected_round,
                ),
                ("round_train_samples", float(total_train_samples), expected_round),
            ]
        )

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    experiment_id = get_or_create_experiment(client)
    run_name = f"Dashboard-{args.strategy}-{args.dashboard_run_id[:8]}"
    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=run_name,
    ) as run:
        mlflow.log_params(
            {
                "aggregation_strategy": args.strategy,
                "num_rounds": str(args.num_rounds),
                "local_epochs": str(args.local_epochs),
                "num_hospitals": str(len(CLIENT_IDS)),
                "dashboard_run_id": args.dashboard_run_id,
                "training_data": "hospital_A,hospital_B,hospital_C",
                "evaluation_status": "not_run",
                "promotion_eligible": "false",
            }
        )
        mlflow.set_tags(
            {
                "run_source": "local_dashboard",
                "run_kind": "demo_simulation",
                "dashboard_run_id": args.dashboard_run_id,
                "started_at": args.started_at,
                "completed_at": args.completed_at,
            }
        )
        mlflow.log_metric("wall_time_seconds", duration_seconds)
        mlflow.log_metric("completed_rounds", len(rounds))
        for metric_name, metric_value, step in round_metrics:
            mlflow.log_metric(metric_name, metric_value, step=step)
        mlflow.log_artifact(str(checkpoint), artifact_path="checkpoint")
        mlflow.log_artifact(str(report_path), artifact_path="diagnostics")

    return run.info.run_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--strategy", required=True, choices=SUPPORTED_STRATEGIES)
    parser.add_argument("--dashboard-run-id", required=True)
    parser.add_argument("--started-at", required=True)
    parser.add_argument("--completed-at", required=True)
    parser.add_argument("--num-rounds", type=int, required=True)
    parser.add_argument("--local-epochs", type=int, required=True)
    args = parser.parse_args()

    run_id = log_dashboard_run(args)
    print(
        f"Logged demo-only run {run_id} to MLflow experiment "
        f"{EXPERIMENT_NAME}; it was not evaluated or promoted."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
