from __future__ import annotations

import numpy as np

from data2mpc.config import BoxConstraints


def vector_or_default(values: list[float] | None, size: int, default: float) -> np.ndarray:
    if values is None:
        return np.full(size, default, dtype=float)
    arr = np.asarray(values, dtype=float)
    if arr.shape != (size,):
        raise ValueError(f"expected vector of length {size}, got shape {arr.shape}")
    return arr


def weight_vector(values: list[float] | None, size: int, default: float) -> np.ndarray:
    arr = vector_or_default(values, size, default)
    if np.any(arr < 0):
        raise ValueError("MPC weights must be non-negative")
    return arr


def constraint_bounds(
    constraints: BoxConstraints,
    nx: int,
    nu: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_min = vector_or_default(constraints.state_min, nx, -np.inf)
    x_max = vector_or_default(constraints.state_max, nx, np.inf)
    u_min = vector_or_default(constraints.input_min, nu, -np.inf)
    u_max = vector_or_default(constraints.input_max, nu, np.inf)
    if np.any(x_min > x_max):
        raise ValueError("state_min must be <= state_max")
    if np.any(u_min > u_max):
        raise ValueError("input_min must be <= input_max")
    return x_min, x_max, u_min, u_max
