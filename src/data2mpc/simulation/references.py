from __future__ import annotations

import numpy as np


def constant_reference(value: np.ndarray | list[float], horizon: int) -> np.ndarray:
    return np.tile(np.asarray(value, dtype=float), (horizon, 1))


def reference_at_step(reference: np.ndarray | list[float], horizon: int, step: int = 0) -> np.ndarray:
    ref = np.asarray(reference, dtype=float)
    if ref.ndim == 1:
        return constant_reference(ref, horizon)
    if ref.ndim != 2:
        raise ValueError("reference must be a vector or a 2D trajectory")
    end = step + horizon
    if end <= len(ref):
        return ref[step:end]
    tail = np.tile(ref[-1], (end - len(ref), 1))
    return np.vstack([ref[step:], tail])
