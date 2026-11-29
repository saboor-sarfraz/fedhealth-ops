"""Promotion-gate decisions for the API-compatible federated autoencoder."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PromotionDecision:
    approved: bool
    reason: str


def evaluate_promotion(
    candidate_roc_auc: float,
    minimum_roc_auc: float,
    current_federated_roc_auc: float | None,
) -> PromotionDecision:
    """Require the quality floor and improvement over a comparable champion."""
    values = [candidate_roc_auc, minimum_roc_auc]
    if current_federated_roc_auc is not None:
        values.append(current_federated_roc_auc)
    if any(
        not math.isfinite(value) or not 0.0 <= value <= 1.0
        for value in values
    ):
        raise ValueError("Promotion ROC-AUC values must be finite and between 0 and 1")

    if candidate_roc_auc < minimum_roc_auc:
        return PromotionDecision(
            False,
            f"ROC-AUC {candidate_roc_auc:.4f} is below the "
            f"minimum {minimum_roc_auc:.4f}",
        )
    if (
        current_federated_roc_auc is not None
        and candidate_roc_auc <= current_federated_roc_auc
    ):
        return PromotionDecision(
            False,
            f"ROC-AUC {candidate_roc_auc:.4f} does not improve on the "
            f"current federated champion {current_federated_roc_auc:.4f}",
        )
    return PromotionDecision(True, "Candidate passed the promotion gate")
