from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from data2mpc.config import Data2MPCConfig, dump_config
from data2mpc.identification.linear import LinearModel
from data2mpc.identification.metrics import ModelMetrics
from data2mpc.mpc.controller import LinearMPCController
from data2mpc.simulation.closed_loop import SimulationResult


def ensure_artifact_dir(config: Data2MPCConfig) -> Path:
    target = config.artifact_dir()
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_fit_artifacts(
    config: Data2MPCConfig,
    model: LinearModel,
    metrics: ModelMetrics,
    quality_messages: list[str],
) -> tuple[Path, Path]:
    ensure_artifact_dir(config)
    model_path = config.artifact_path("model")
    metrics_path = config.artifact_path("metrics")
    model.save(model_path)
    write_json(
        metrics_path,
        {
            **metrics.to_dict(),
            "quality_messages": quality_messages,
            "config": dump_config(config),
        },
    )
    return model_path, metrics_path


def save_controller(config: Data2MPCConfig, controller: LinearMPCController) -> Path:
    ensure_artifact_dir(config)
    path = config.artifact_path("controller")
    controller.save(path)
    return path


def save_simulation(config: Data2MPCConfig, result: SimulationResult) -> tuple[Path, Path]:
    ensure_artifact_dir(config)
    simulation_path = result.save_parquet_or_csv(config.artifact_path("simulation"))
    solver_log_path = config.artifact_path("solver_log")
    result.save_solver_log(solver_log_path)
    return simulation_path, solver_log_path


def load_simulation_frame(path: str | Path) -> pd.DataFrame:
    target = Path(path)
    if target.suffix.lower() == ".csv":
        return pd.read_csv(target)
    return pd.read_parquet(target)
