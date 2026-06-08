from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag

from data2mpc.identification.linear import LinearModel


@dataclass(frozen=True)
class PredictionMatrices:
    Sx: np.ndarray
    Su: np.ndarray
    Sc: np.ndarray

    @property
    def horizon(self) -> int:
        return int(self.Su.shape[1] // self.nu)

    @property
    def nx(self) -> int:
        return int(self.Sx.shape[1])

    @property
    def nu(self) -> int:
        return int(self.Su.shape[1] // (self.Su.shape[0] // self.Sx.shape[1]))


@dataclass(frozen=True)
class QPData:
    H: np.ndarray
    f: np.ndarray
    base_states: np.ndarray
    prediction: PredictionMatrices
    qbar: np.ndarray
    rbar: np.ndarray
    ref_vector: np.ndarray


def build_prediction_matrices(model: LinearModel, horizon: int) -> PredictionMatrices:
    nx, nu = model.nx, model.nu
    powers = [np.eye(nx)]
    for _ in range(horizon):
        powers.append(model.A @ powers[-1])

    sx = np.zeros((horizon * nx, nx))
    su = np.zeros((horizon * nx, horizon * nu))
    sc = np.zeros(horizon * nx)
    c_effect = np.zeros(nx)
    for k in range(1, horizon + 1):
        row = slice((k - 1) * nx, k * nx)
        sx[row, :] = powers[k]
        c_effect = model.A @ c_effect + model.c
        sc[row] = c_effect
        for j in range(k):
            col = slice(j * nu, (j + 1) * nu)
            su[row, col] = powers[k - 1 - j] @ model.B
    return PredictionMatrices(Sx=sx, Su=su, Sc=sc)


def build_qp_data(
    model: LinearModel,
    horizon: int,
    q: np.ndarray,
    r: np.ndarray,
    terminal_q: np.ndarray,
    x0: np.ndarray,
    ref_horizon: np.ndarray,
) -> QPData:
    prediction = build_prediction_matrices(model, horizon)
    q_blocks = [np.diag(q) for _ in range(max(0, horizon - 1))]
    q_blocks.append(np.diag(terminal_q))
    qbar = block_diag(*q_blocks)
    rbar = block_diag(*[np.diag(r) for _ in range(horizon)])
    base = prediction.Sx @ np.asarray(x0, dtype=float) + prediction.Sc
    ref_vector = np.asarray(ref_horizon, dtype=float).reshape(horizon * model.nx)
    residual_base = base - ref_vector
    hessian = 2.0 * (prediction.Su.T @ qbar @ prediction.Su + rbar)
    hessian = 0.5 * (hessian + hessian.T)
    gradient = 2.0 * prediction.Su.T @ qbar @ residual_base
    return QPData(
        H=hessian,
        f=gradient,
        base_states=base,
        prediction=prediction,
        qbar=qbar,
        rbar=rbar,
        ref_vector=ref_vector,
    )
