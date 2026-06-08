from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _helpers import as_mapping, field, load_configured_timeseries

from data2mpc.config import load_config
from data2mpc.identification.linear import fit_linear_model
from data2mpc.mpc.controller import LinearMPCController
from data2mpc.simulation.closed_loop import SimulationResult, simulate_closed_loop


def _controller(config_path):
    config = load_config(config_path)
    data = load_configured_timeseries(config)
    model = fit_linear_model(data, config)
    return config, model, LinearMPCController(model=model, config=config)


def _solve(controller, x0, reference):
    if hasattr(controller, "solve"):
        return controller.solve(x0=x0, reference=reference)
    if hasattr(controller, "control"):
        return controller.control(x0=x0, reference=reference)
    raise AssertionError("LinearMPCController must expose solve(...) or control(...)")


def _first_input(solution):
    if isinstance(solution, tuple):
        solution = solution[0]
    if isinstance(solution, np.ndarray):
        return np.atleast_1d(solution).astype(float)
    if isinstance(solution, dict):
        for key in ("u0", "control", "input", "u"):
            if key in solution:
                value = np.asarray(solution[key], dtype=float)
                return np.atleast_1d(value[0] if value.ndim > 1 else value)
    for key in ("u0", "control", "input", "u"):
        if hasattr(solution, key):
            value = np.asarray(getattr(solution, key), dtype=float)
            return np.atleast_1d(value[0] if value.ndim > 1 else value)
    raise AssertionError("MPC solution must expose the first control input")


def _status(solution):
    if isinstance(solution, dict):
        return solution.get("status")
    return getattr(solution, "status", None)


def _simulation_frame(result):
    if isinstance(result, pd.DataFrame):
        return result
    if isinstance(result, dict):
        if "trajectory" in result:
            return _simulation_frame(result["trajectory"])
        if "data" in result:
            return _simulation_frame(result["data"])
        return pd.DataFrame(result)
    if hasattr(result, "trajectory"):
        return _simulation_frame(result.trajectory)
    if hasattr(result, "to_dataframe"):
        return result.to_dataframe()
    raise AssertionError("simulate_closed_loop must return a DataFrame or trajectory-like result")


def _simulate(controller, config, *, model=None, export=False):
    parameters = inspect.signature(simulate_closed_loop).parameters
    kwargs = {}
    if "controller" in parameters:
        kwargs["controller"] = controller
    if "config" in parameters:
        kwargs["config"] = config
    if "model" in parameters and model is not None:
        kwargs["model"] = model
    if "export" in parameters:
        kwargs["export"] = export
    if kwargs:
        return simulate_closed_loop(**kwargs)
    return simulate_closed_loop(controller, config)


def _artifact_path(config, logical_name, legacy_name):
    if hasattr(config, "artifact_path"):
        return config.artifact_path(logical_name)
    artifacts = as_mapping(field(config, "artifacts"))
    output_dir = Path(artifacts["output_dir"])
    return output_dir / artifacts.get(logical_name, artifacts[legacy_name])


def test_linear_mpc_controller_solves_feasible_qp(config_path):
    _, _, controller = _controller(config_path)

    solution = _solve(
        controller,
        x0=np.array([1.2, 0.0]),
        reference=np.zeros((15, 2)),
    )
    status = _status(solution)
    u0 = _first_input(solution)

    if status is not None:
        assert str(status).lower() in {"solved", "optimal", "optimal_inaccurate"}
    assert u0.shape == (1,)
    assert np.isfinite(u0).all()
    assert -2.0 <= u0[0] <= 2.0


def test_explicit_osqp_failure_does_not_use_scipy_fallback(config_path):
    _, model, controller = _controller(config_path)
    controller.solver = "osqp"
    controller._solve_with_osqp = lambda _qp: None  # type: ignore[method-assign]
    controller._solve_with_scipy = lambda _qp: (  # type: ignore[method-assign]
        np.zeros(controller.horizon * model.nu),
        "solved",
        0.0,
        1,
        "scipy-slsqp",
    )

    with pytest.raises(RuntimeError, match="osqp returned no accepted solution"):
        _solve(controller, x0=np.array([1.2, 0.0]), reference=np.zeros((15, 2)))


def test_auto_solver_falls_back_after_osqp_failure(config_path):
    _, model, controller = _controller(config_path)
    controller.solver = "auto"
    controller._solve_with_osqp = lambda _qp: None  # type: ignore[method-assign]
    controller._solve_with_scipy = lambda _qp: (  # type: ignore[method-assign]
        np.zeros(controller.horizon * model.nu),
        "solved",
        0.0,
        1,
        "scipy-slsqp",
    )

    solution = _solve(controller, x0=np.array([1.2, 0.0]), reference=np.zeros((15, 2)))

    assert solution.solver == "scipy-slsqp"
    assert solution.status == "solved"


def test_controller_raises_when_all_solvers_fail(config_path):
    _, _, controller = _controller(config_path)
    controller._solve_with_osqp = lambda _qp: None  # type: ignore[method-assign]
    controller._solve_with_scipy = lambda _qp: None  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="MPC solve failed"):
        _solve(controller, x0=np.array([1.2, 0.0]), reference=np.zeros((15, 2)))


def test_simulate_closed_loop_tracks_constant_reference(config_path):
    config, _, controller = _controller(config_path)

    result = _simulate(controller, config)
    trajectory = _simulation_frame(result)

    assert len(trajectory) >= 60
    assert {"x_pos", "x_vel", "u_force"}.issubset(trajectory.columns)
    assert np.isfinite(trajectory[["x_pos", "x_vel", "u_force"]].to_numpy()).all()

    initial_error = np.linalg.norm(trajectory.loc[trajectory.index[0], ["x_pos", "x_vel"]].to_numpy())
    final_error = np.linalg.norm(trajectory.loc[trajectory.index[-1], ["x_pos", "x_vel"]].to_numpy())

    assert final_error < 0.25
    assert final_error < 0.35 * initial_error


def test_simulation_exports_artifacts_and_basic_report(config_path):
    config, model, controller = _controller(config_path)

    result = _simulate(controller, config, model=model, export=True)
    _simulation_frame(result)

    expected_files = [
        _artifact_path(config, "model", "model_path"),
        _artifact_path(config, "controller", "controller_path"),
        _artifact_path(config, "simulation", "simulation_path"),
        _artifact_path(config, "solver_log", "solver_log_path"),
        _artifact_path(config, "report", "report_path"),
    ]

    for path in expected_files:
        assert path.exists(), f"missing exported artifact: {path.name}"
        assert path.stat().st_size > 0, f"empty exported artifact: {path.name}"

    model_payload = json.loads(_artifact_path(config, "model", "model_path").read_text(encoding="utf-8"))
    controller_payload = json.loads(
        _artifact_path(config, "controller", "controller_path").read_text(encoding="utf-8")
    )
    report_text = _artifact_path(config, "report", "report_path").read_text(encoding="utf-8").lower()

    assert {"A", "B"}.issubset(model_payload)
    assert "horizon" in controller_payload
    assert "data2mpc" in report_text
    assert "simulation" in report_text


def test_simulation_export_does_not_silently_fallback_from_parquet(tmp_path, monkeypatch):
    result = SimulationResult(
        frame=pd.DataFrame({"step": [0], "x": [1.0]}),
        solver_log=[],
    )

    def fail_parquet(*_args, **_kwargs):
        raise ImportError("missing parquet engine")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_parquet)

    with pytest.raises(RuntimeError, match="Parquet export requires"):
        result.save_parquet_or_csv(tmp_path / "simulation.parquet")

    assert not (tmp_path / "simulation.csv").exists()
