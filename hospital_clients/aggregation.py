"""Parameter aggregation and controlled client-update poisoning helpers."""

import math

import numpy as np


def coordinatewise_median(
    client_parameters: list[list[np.ndarray]],
) -> list[np.ndarray]:
    """Aggregate client updates with an element-wise median."""
    if len(client_parameters) < 3:
        raise ValueError("Coordinate-wise median requires at least three clients")

    parameter_count = len(client_parameters[0])
    if parameter_count == 0:
        raise ValueError("Client parameter lists cannot be empty")
    if any(len(parameters) != parameter_count for parameters in client_parameters):
        raise ValueError("All clients must provide the same number of tensors")

    aggregated: list[np.ndarray] = []
    for parameter_index in range(parameter_count):
        arrays = [
            np.asarray(parameters[parameter_index])
            for parameters in client_parameters
        ]
        reference_shape = arrays[0].shape
        if any(array.shape != reference_shape for array in arrays):
            raise ValueError(
                f"Client tensor {parameter_index} has inconsistent shapes"
            )
        if any(not np.isfinite(array).all() for array in arrays):
            raise ValueError(
                f"Client tensor {parameter_index} contains non-finite values"
            )

        median = np.median(np.stack(arrays, axis=0), axis=0)
        if np.issubdtype(arrays[0].dtype, np.integer):
            median = np.rint(median)
        aggregated.append(median.astype(arrays[0].dtype, copy=False))

    return aggregated


def krum_select_update(
    client_parameters: list[list[np.ndarray]],
    num_malicious_clients: int = 0,
) -> tuple[int, list[np.ndarray], list[float]]:
    """Select the client update with the lowest Krum neighbor-distance score."""
    client_count = len(client_parameters)
    if (
        isinstance(num_malicious_clients, bool)
        or not isinstance(num_malicious_clients, int)
        or num_malicious_clients < 0
    ):
        raise ValueError("num_malicious_clients must be a non-negative integer")
    if client_count < 2 * num_malicious_clients + 3:
        raise ValueError(
            "Krum requires at least 2 * num_malicious_clients + 3 updates"
        )

    reference = client_parameters[0]
    if not reference:
        raise ValueError("Client parameter lists cannot be empty")
    flattened: list[np.ndarray] = []
    for client_index, parameters in enumerate(client_parameters):
        if len(parameters) != len(reference):
            raise ValueError("All clients must provide the same number of tensors")
        for tensor_index, (reference_array, value) in enumerate(
            zip(reference, parameters)
        ):
            array = np.asarray(value)
            if array.shape != np.asarray(reference_array).shape:
                raise ValueError(
                    f"Client {client_index} tensor {tensor_index} has "
                    "an inconsistent shape"
                )
            if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
                raise ValueError(
                    f"Client {client_index} tensor {tensor_index} must be finite "
                    "and numeric"
                )
        flattened.append(
            np.concatenate(
                [np.asarray(value, dtype=np.float64).ravel() for value in parameters]
            )
        )

    score_neighbor_count = client_count - num_malicious_clients - 2
    scores: list[float] = []
    for client_index, client_vector in enumerate(flattened):
        distances = sorted(
            float(np.dot(client_vector - other, client_vector - other))
            for other_index, other in enumerate(flattened)
            if other_index != client_index
        )
        scores.append(sum(distances[:score_neighbor_count]))

    selected_index = min(range(client_count), key=scores.__getitem__)
    selected_parameters = [
        np.asarray(value).copy()
        for value in client_parameters[selected_index]
    ]
    return selected_index, selected_parameters, scores


def diagnose_client_updates(
    hospital_ids: list[str],
    global_parameters: list[np.ndarray],
    client_parameters: list[list[np.ndarray]],
) -> list[dict[str, float | bool | str]]:
    """Score each local delta's distance from the coordinate-wise median delta."""
    if len(hospital_ids) != len(client_parameters) or len(client_parameters) < 3:
        raise ValueError("At least three hospital updates and matching IDs are required")
    if not global_parameters:
        raise ValueError("Global parameter list cannot be empty")
    parameter_count = len(global_parameters)
    if any(len(parameters) != parameter_count for parameters in client_parameters):
        raise ValueError("All clients must provide the same number of tensors")

    updates: list[list[np.ndarray]] = []
    for hospital_id, parameters in zip(hospital_ids, client_parameters):
        update: list[np.ndarray] = []
        for index, (global_value, local_value) in enumerate(
            zip(global_parameters, parameters)
        ):
            global_array = np.asarray(global_value)
            local_array = np.asarray(local_value)
            if global_array.shape != local_array.shape:
                raise ValueError(
                    f"Hospital {hospital_id} tensor {index} shape differs "
                    "from the global model"
                )
            if not np.isfinite(global_array).all() or not np.isfinite(local_array).all():
                raise ValueError(
                    f"Hospital {hospital_id} tensor {index} contains non-finite values"
                )
            update.append(
                (local_array.astype(np.float64) - global_array.astype(np.float64))
            )
        updates.append(update)

    median_update = coordinatewise_median(updates)
    distances = [
        math.sqrt(
            sum(
                float(np.sum((delta - median) ** 2))
                for delta, median in zip(update, median_update)
            )
        )
        for update in updates
    ]
    median_distance = float(np.median(distances))
    mad = float(np.median(np.abs(np.asarray(distances) - median_distance)))
    epsilon = np.finfo(np.float64).eps

    diagnostics: list[dict[str, float | bool | str]] = []
    for hospital_id, update, distance in zip(hospital_ids, updates, distances):
        update_norm = math.sqrt(
            sum(float(np.sum(delta**2)) for delta in update)
        )
        if mad > epsilon:
            deviation_score = 0.6745 * (distance - median_distance) / mad
        else:
            deviation_score = distance / max(median_distance, epsilon)
        diagnostics.append(
            {
                "hospital_id": hospital_id,
                "update_l2_norm": update_norm,
                "deviation_score": deviation_score,
                "suspected_outlier": deviation_score >= 3.5,
            }
        )
    return diagnostics


def poison_model_update(
    global_parameters: list[np.ndarray],
    local_parameters: list[np.ndarray],
    strength: float,
) -> list[np.ndarray]:
    """Return a sign-flipped, amplified update for a controlled attack test."""
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Poison strength must be a positive finite number")
    if len(global_parameters) != len(local_parameters):
        raise ValueError("Global and local models must have the same tensor count")

    poisoned: list[np.ndarray] = []
    for index, (global_value, local_value) in enumerate(
        zip(global_parameters, local_parameters)
    ):
        global_array = np.asarray(global_value)
        local_array = np.asarray(local_value)
        if global_array.shape != local_array.shape:
            raise ValueError(f"Global and local tensor {index} shapes differ")
        if not np.issubdtype(global_array.dtype, np.floating):
            raise ValueError("Poisoning requires floating-point model tensors")
        poisoned_value = global_array - strength * (local_array - global_array)
        if not np.isfinite(poisoned_value).all():
            raise ValueError("Poisoning produced a non-finite model update")
        poisoned.append(poisoned_value.astype(global_array.dtype, copy=False))

    return poisoned
