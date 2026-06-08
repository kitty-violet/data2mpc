from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from _helpers import (
    DT,
    INPUT_COLUMNS,
    OUTPUT_COLUMNS,
    REFERENCE_COLUMNS,
    STATE_COLUMNS,
    TRUE_A,
    TRUE_B,
    TRUE_C,
)


@pytest.fixture
def double_integrator_frame() -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    rng = np.random.default_rng(123)

    for episode in range(8):
        x = np.array(
            [
                rng.uniform(-1.5, 1.5),
                rng.uniform(-0.7, 0.7),
            ],
            dtype=float,
        )
        for step in range(80):
            t = step * DT
            ref = np.array([0.0, 0.0])
            u = np.array(
                [
                    0.65 * np.sin(0.17 * step + 0.4 * episode)
                    + 0.35 * np.cos(0.07 * step - episode)
                ]
            )
            u = np.clip(u, -2.0, 2.0)
            rows.append(
                {
                    "episode": episode,
                    "t": t,
                    "x_pos": x[0],
                    "x_vel": x[1],
                    "u_force": u[0],
                    "y_pos": x[0],
                    "y_vel": x[1],
                    "r_pos": ref[0],
                    "r_vel": ref[1],
                }
            )
            x = TRUE_A @ x + TRUE_B @ u + TRUE_C

    return pd.DataFrame(rows)


@pytest.fixture
def timeseries_csv(tmp_path: Path, double_integrator_frame: pd.DataFrame) -> Path:
    path = tmp_path / "double_integrator.csv"
    double_integrator_frame.to_csv(path, index=False)
    return path


@pytest.fixture
def base_config_dict(tmp_path: Path, timeseries_csv: Path) -> dict:
    return {
        "data": {
            "path": str(timeseries_csv),
            "format": "csv",
            "episode_column": "episode",
            "time_column": "t",
            "sample_time": DT,
            "state_columns": STATE_COLUMNS,
            "input_columns": INPUT_COLUMNS,
            "output_columns": OUTPUT_COLUMNS,
            "reference_columns": REFERENCE_COLUMNS,
        },
        "split": {
            "method": "episode",
            "validation_fraction": 0.25,
            "shuffle": True,
            "seed": 7,
        },
        "preprocess": {
            "drop_missing": True,
            "require_finite": True,
            "standardize": False,
            "lowpass_cutoff_hz": None,
        },
        "identification": {
            "model_type": "linear_affine",
            "method": "ridge",
            "ridge_alpha": 1.0e-10,
            "fit_intercept": True,
        },
        "mpc": {
            "horizon": 15,
            "sample_time": DT,
            "tracking": {
                "state_reference_columns": REFERENCE_COLUMNS,
            },
            "weights": {
                "Q": [12.0, 1.5],
                "R": [0.08],
                "Q_terminal": [25.0, 3.0],
            },
            "constraints": {
                "state_lower": [-5.0, -6.0],
                "state_upper": [5.0, 6.0],
                "input_lower": [-2.0],
                "input_upper": [2.0],
            },
            "solver": {
                "name": "auto",
                "warm_start": True,
                "eps_abs": 1.0e-5,
                "eps_rel": 1.0e-5,
                "max_iter": 10000,
            },
        },
        "simulation": {
            "steps": 60,
            "initial_state": [1.2, 0.0],
            "reference": {
                "mode": "constant",
                "value": [0.0, 0.0],
            },
            "log_solver": True,
        },
        "artifacts": {
            "output_dir": str(tmp_path / "artifacts"),
            "model_path": "model.json",
            "metrics_path": "metrics.json",
            "controller_path": "controller.json",
            "simulation_path": "simulation.parquet",
            "solver_log_path": "solver_log.jsonl",
            "report_path": "report.md",
        },
    }


@pytest.fixture
def config_path(tmp_path: Path, base_config_dict: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(base_config_dict, sort_keys=False), encoding="utf-8")
    return path
