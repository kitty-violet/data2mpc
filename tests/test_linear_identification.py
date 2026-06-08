from __future__ import annotations

import numpy as np
from _helpers import (
    TRUE_A,
    TRUE_B,
    TRUE_C,
    load_configured_timeseries,
    matrix_from_model,
    vector_from_model,
)

from data2mpc.config import load_config
from data2mpc.identification.linear import fit_linear_model


def test_fit_linear_model_reports_expected_dimensions(config_path):
    config = load_config(config_path)
    data = load_configured_timeseries(config)

    model = fit_linear_model(data, config)

    A = matrix_from_model(model, "A")
    B = matrix_from_model(model, "B")
    c = vector_from_model(model, "c", default=np.zeros(A.shape[0]))

    assert A.shape == (2, 2)
    assert B.shape == (2, 1)
    assert c.shape == (2,)


def test_fit_linear_model_recovers_noise_free_double_integrator(config_path):
    config = load_config(config_path)
    data = load_configured_timeseries(config)

    model = fit_linear_model(data, config)

    A = matrix_from_model(model, "A")
    B = matrix_from_model(model, "B")
    c = vector_from_model(model, "c", default=np.zeros(A.shape[0]))

    assert np.max(np.abs(A - TRUE_A)) < 1.0e-6
    assert np.max(np.abs(B - TRUE_B)) < 1.0e-6
    assert np.max(np.abs(c - TRUE_C)) < 1.0e-6


def test_fit_linear_model_predicts_one_step_dynamics(config_path):
    config = load_config(config_path)
    data = load_configured_timeseries(config)
    model = fit_linear_model(data, config)

    A = matrix_from_model(model, "A")
    B = matrix_from_model(model, "B")
    c = vector_from_model(model, "c", default=np.zeros(A.shape[0]))
    X = data[["x_pos", "x_vel"]].to_numpy()
    U = data[["u_force"]].to_numpy()
    same_episode = data["episode"].to_numpy()[1:] == data["episode"].to_numpy()[:-1]

    predicted_next = X[:-1] @ A.T + U[:-1] @ B.T + c
    actual_next = X[1:]
    rmse = np.sqrt(np.mean((predicted_next[same_episode] - actual_next[same_episode]) ** 2))

    assert rmse < 1.0e-8
