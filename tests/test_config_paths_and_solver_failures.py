from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from data2mpc.config import load_config
from data2mpc.identification.linear import LinearModel
from data2mpc.io import load_timeseries
from data2mpc.mpc.controller import LinearMPCController


def test_relative_data_path_resolves_from_config_directory(tmp_path: Path, monkeypatch) -> None:
    project_dir = tmp_path / "project"
    run_dir = tmp_path / "run"
    project_dir.mkdir()
    run_dir.mkdir()
    pd.DataFrame(
        {
            "episode": [0, 0, 0],
            "t": [0.0, 0.1, 0.2],
            "x": [0.0, 0.1, 0.2],
            "u": [1.0, 1.0, 1.0],
        }
    ).to_csv(project_dir / "data.csv", index=False)
    pd.DataFrame(
        {
            "episode": [99],
            "t": [99.0],
            "x": [99.0],
            "u": [99.0],
        }
    ).to_csv(run_dir / "data.csv", index=False)
    config_path = project_dir / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "data_path": "data.csv",
                "sample_time": 0.1,
                "columns": {
                    "time": "t",
                    "states": ["x"],
                    "inputs": ["u"],
                    "episode": "episode",
                },
                "artifacts": {"output_dir": "artifacts"},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(run_dir)
    config = load_config(config_path)
    frame = load_timeseries(config.data_path, config)

    assert frame["episode"].tolist() == [0, 0, 0]
    assert config.artifact_dir() == project_dir / "artifacts"


def test_osqp_failure_with_solution_vector_falls_back_to_scipy(monkeypatch) -> None:
    class FakeInfo:
        status = "primal infeasible"
        iter = 3

    class FakeSolved:
        x = np.array([99.0, 99.0, 99.0])
        info = FakeInfo()

    class FakeOSQP:
        def setup(self, **_kwargs) -> None:
            return None

        def solve(self) -> FakeSolved:
            return FakeSolved()

    fake_osqp = types.ModuleType("osqp")
    fake_osqp.OSQP = FakeOSQP
    monkeypatch.setitem(sys.modules, "osqp", fake_osqp)

    controller = _simple_controller()

    result = controller.compute_control(np.array([1.0]), np.zeros((3, 1)))

    assert result.solver == "scipy-slsqp"
    assert result.status == "solved"
    assert np.isfinite(result.control).all()


def test_scipy_failure_with_solution_vector_is_rejected(monkeypatch) -> None:
    failed = types.SimpleNamespace(
        success=False,
        x=np.array([0.0, 0.0, 0.0]),
        message="synthetic infeasible",
        fun=0.0,
        nit=1,
    )
    monkeypatch.setattr("data2mpc.mpc.controller.minimize", lambda *_args, **_kwargs: failed)

    controller = _simple_controller()
    controller.solver = "scipy"

    with pytest.raises(RuntimeError, match="MPC solve failed"):
        controller.compute_control(np.array([1.0]), np.zeros((3, 1)))


def _simple_controller() -> LinearMPCController:
    model = LinearModel(
        A=np.array([[1.0]]),
        B=np.array([[1.0]]),
        c=np.array([0.0]),
        state_names=["x"],
        input_names=["u"],
        sample_time=0.1,
    )
    return LinearMPCController(
        model=model,
        horizon=3,
        q=[1.0],
        r=[0.1],
        state_min=[-10.0],
        state_max=[10.0],
        input_min=[-1.0],
        input_max=[1.0],
    )
