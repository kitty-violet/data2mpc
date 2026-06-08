from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml
from _helpers import INPUT_COLUMNS, STATE_COLUMNS, field, load_configured_timeseries

from data2mpc.config import Data2MPCConfig, load_config


def test_load_config_returns_typed_config(config_path):
    config = load_config(config_path)

    assert isinstance(config, Data2MPCConfig)
    columns = field(config, "columns")
    mpc = field(config, "mpc")

    assert field(columns, "states") == STATE_COLUMNS
    assert field(columns, "inputs") == INPUT_COLUMNS
    assert field(config, "sample_time") == pytest.approx(0.1)
    assert field(mpc, "horizon") == 15
    assert field(mpc, "solver").name == "auto"


def test_load_timeseries_loads_csv_and_preserves_declared_schema(
    config_path,
    double_integrator_frame,
):
    config = load_config(config_path)
    loaded = load_configured_timeseries(config)

    assert isinstance(loaded, pd.DataFrame)
    assert list(loaded.columns) == list(double_integrator_frame.columns)
    assert loaded[["episode", "t", *STATE_COLUMNS, *INPUT_COLUMNS]].notna().all().all()
    assert loaded.groupby("episode").size().min() >= 2


def test_load_timeseries_raises_for_missing_required_state_column(
    tmp_path,
    base_config_dict,
    double_integrator_frame,
):
    bad_csv = tmp_path / "missing_state.csv"
    double_integrator_frame.drop(columns=["x_vel"]).to_csv(bad_csv, index=False)
    bad_config = base_config_dict.copy()
    bad_config["data"] = {**base_config_dict["data"], "path": str(bad_csv)}
    bad_config_path = tmp_path / "bad_config.yaml"
    bad_config_path.write_text(yaml.safe_dump(bad_config), encoding="utf-8")

    config = load_config(bad_config_path)

    with pytest.raises((KeyError, ValueError), match="x_vel"):
        load_configured_timeseries(config)


def test_load_timeseries_raises_for_missing_required_input_column(
    tmp_path,
    base_config_dict,
    double_integrator_frame,
):
    bad_csv = tmp_path / "missing_input.csv"
    double_integrator_frame.drop(columns=["u_force"]).to_csv(bad_csv, index=False)
    bad_config = base_config_dict.copy()
    bad_config["data"] = {**base_config_dict["data"], "path": str(bad_csv)}
    bad_config_path = tmp_path / "bad_input_config.yaml"
    bad_config_path.write_text(yaml.safe_dump(bad_config), encoding="utf-8")

    config = load_config(bad_config_path)

    with pytest.raises((KeyError, ValueError), match="u_force"):
        load_configured_timeseries(config)


def test_relative_data_path_prefers_config_directory(
    tmp_path,
    base_config_dict,
    double_integrator_frame,
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    data_path = project_dir / "local_data.csv"
    double_integrator_frame.to_csv(data_path, index=False)

    same_name_in_cwd = tmp_path / "local_data.csv"
    double_integrator_frame.drop(columns=["x_vel"]).to_csv(same_name_in_cwd, index=False)

    config_dict = base_config_dict.copy()
    config_dict["data"] = {**base_config_dict["data"], "path": "local_data.csv"}
    config_path = project_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config_dict), encoding="utf-8")

    config = load_config(config_path)
    loaded = load_configured_timeseries(config)

    assert np.allclose(
        loaded[STATE_COLUMNS].to_numpy(dtype=float),
        double_integrator_frame[STATE_COLUMNS].to_numpy(dtype=float),
    )


def test_load_config_maps_solver_name(tmp_path, base_config_dict) -> None:
    config_dict = base_config_dict.copy()
    config_dict["mpc"] = {
        **base_config_dict["mpc"],
        "solver": {"name": "osqp", "eps_abs": 1.0e-5},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config_dict), encoding="utf-8")

    config = load_config(config_path)

    assert config.mpc.solver.name == "osqp"
    assert config.mpc.solver.eps_abs == pytest.approx(1.0e-5)
