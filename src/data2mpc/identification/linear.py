from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data2mpc.config import Data2MPCConfig
from data2mpc.preprocess import make_transitions_from_columns


@dataclass
class LinearModel:
    A: np.ndarray
    B: np.ndarray
    c: np.ndarray
    state_names: list[str]
    input_names: list[str]
    sample_time: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def nx(self) -> int:
        return int(self.A.shape[0])

    @property
    def nu(self) -> int:
        return int(self.B.shape[1])

    def predict_next(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.A @ np.asarray(x, dtype=float) + self.B @ np.asarray(u, dtype=float) + self.c

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "discrete_linear_affine",
            "equation": "x[k+1] = A x[k] + B u[k] + c",
            "A": self.A.tolist(),
            "B": self.B.tolist(),
            "c": self.c.tolist(),
            "state_names": self.state_names,
            "input_names": self.input_names,
            "sample_time": self.sample_time,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LinearModel:
        return cls(
            A=np.asarray(data["A"], dtype=float),
            B=np.asarray(data["B"], dtype=float),
            c=np.asarray(data["c"], dtype=float),
            state_names=list(data["state_names"]),
            input_names=list(data["input_names"]),
            sample_time=float(data["sample_time"]),
            metadata=dict(data.get("metadata", {})),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LinearModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def fit_linear_model(df: pd.DataFrame, config: Data2MPCConfig) -> LinearModel:
    return fit_linear_model_from_frame(
        df,
        states=config.columns.states,
        inputs=config.columns.inputs,
        sample_time=config.sample_time,
        episode=config.columns.episode,
        method=config.identification.method,
        alpha=config.identification.alpha,
    )


def fit_linear_model_from_frame(
    df: pd.DataFrame,
    states: list[str],
    inputs: list[str],
    sample_time: float,
    episode: str | None = None,
    method: str = "ridge",
    alpha: float = 1e-8,
) -> LinearModel:
    transitions = make_transitions_from_columns(df, states=states, inputs=inputs, episode=episode)
    x = transitions.x
    u = transitions.u
    y = transitions.x_next
    phi = np.hstack([x, u, np.ones((len(x), 1))])
    if method == "ols" or alpha == 0:
        theta = np.linalg.lstsq(phi, y, rcond=None)[0]
    elif method == "ridge":
        reg = alpha * np.eye(phi.shape[1])
        reg[-1, -1] = 0.0
        theta = np.linalg.solve(phi.T @ phi + reg, phi.T @ y)
    else:
        raise ValueError(f"unsupported identification method: {method}")
    nx = len(states)
    nu = len(inputs)
    A = theta[:nx, :].T
    B = theta[nx : nx + nu, :].T
    c = theta[-1, :]
    return LinearModel(
        A=A,
        B=B,
        c=c,
        state_names=states,
        input_names=inputs,
        sample_time=sample_time,
        metadata={
            "method": method,
            "alpha": alpha,
            "samples": int(len(x)),
        },
    )


def rollout(model: LinearModel, x0: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    x = np.asarray(x0, dtype=float)
    xs = [x.copy()]
    for u in np.asarray(inputs, dtype=float):
        x = model.predict_next(x, u)
        xs.append(x.copy())
    return np.vstack(xs)
