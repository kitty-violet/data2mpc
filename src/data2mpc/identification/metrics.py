from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data2mpc.config import Data2MPCConfig
from data2mpc.identification.linear import LinearModel, rollout
from data2mpc.preprocess import make_transitions


@dataclass(frozen=True)
class ModelMetrics:
    one_step_nrmse: float
    one_step_mae: float
    rollout_nrmse: float
    rollout_mae: float
    samples: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "one_step_nrmse": self.one_step_nrmse,
            "one_step_mae": self.one_step_mae,
            "rollout_nrmse": self.rollout_nrmse,
            "rollout_mae": self.rollout_mae,
            "samples": self.samples,
        }


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    scale = np.std(y_true)
    if scale <= 1e-12:
        scale = max(np.ptp(y_true), 1.0)
    return float(max(0.0, 1.0 - rmse / scale))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def evaluate_model(model: LinearModel, df: pd.DataFrame, config: Data2MPCConfig) -> ModelMetrics:
    transitions = make_transitions(df, config)
    y_pred = np.vstack(
        [model.predict_next(x, u) for x, u in zip(transitions.x, transitions.u, strict=True)]
    )
    one_step_nrmse = nrmse(transitions.x_next, y_pred)
    one_step_mae = mae(transitions.x_next, y_pred)

    rollout_true_parts: list[np.ndarray] = []
    rollout_pred_parts: list[np.ndarray] = []
    groups = df.groupby(config.columns.episode, sort=False) if config.columns.episode else [(None, df)]
    for _, group in groups:
        if len(group) < 2:
            continue
        states = group[config.columns.states].to_numpy(dtype=float)
        inputs = group[config.columns.inputs].to_numpy(dtype=float)[:-1]
        predicted = rollout(model, states[0], inputs)
        rollout_true_parts.append(states)
        rollout_pred_parts.append(predicted)
    rollout_true = np.vstack(rollout_true_parts)
    rollout_pred = np.vstack(rollout_pred_parts)
    return ModelMetrics(
        one_step_nrmse=one_step_nrmse,
        one_step_mae=one_step_mae,
        rollout_nrmse=nrmse(rollout_true, rollout_pred),
        rollout_mae=mae(rollout_true, rollout_pred),
        samples=int(len(transitions.x)),
    )
