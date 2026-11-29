"""Parameter aggregation and controlled client-update poisoning helpers."""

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
