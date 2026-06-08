from __future__ import annotations

import numpy as np

from data2mpc.io import load_timeseries

DT = 0.1
TRUE_A = np.array([[1.0, DT], [0.0, 1.0]])
TRUE_B = np.array([[0.5 * DT * DT], [DT]])
TRUE_C = np.array([0.0, 0.0])
STATE_COLUMNS = ["x_pos", "x_vel"]
INPUT_COLUMNS = ["u_force"]
OUTPUT_COLUMNS = ["y_pos", "y_vel"]
REFERENCE_COLUMNS = ["r_pos", "r_vel"]


def as_mapping(value):
    """Return a mapping-like view for dicts, pydantic models, or dataclasses."""
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "__dict__"):
        return vars(value)
    raise TypeError(f"Cannot convert {type(value)!r} to a mapping")


def field(value, name):
    if isinstance(value, dict):
        return value[name]
    return getattr(value, name)


def section(config, name):
    return field(config, name)


def load_configured_timeseries(config):
    if hasattr(config, "data_path"):
        return load_timeseries(config.data_path, config)
    return load_timeseries(config)


def matrix_from_model(model, name):
    return np.asarray(field(model, name), dtype=float)


def vector_from_model(model, name, *, default=None):
    value = model.get(name, default) if isinstance(model, dict) else getattr(model, name, default)
    if value is None:
        return None
    return np.asarray(value, dtype=float)
