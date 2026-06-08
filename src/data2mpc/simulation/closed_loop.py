from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data2mpc.config import Data2MPCConfig
from data2mpc.mpc.controller import LinearMPCController
from data2mpc.simulation.references import reference_at_step


@dataclass
class SimulationResult:
    frame: pd.DataFrame
    solver_log: list[dict]

    @property
    def trajectory(self) -> pd.DataFrame:
        return self.frame

    def to_dataframe(self) -> pd.DataFrame:
        return self.frame

    def save_parquet_or_csv(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        suffix = target.suffix.lower()
        if suffix == ".csv":
            self.frame.to_csv(target, index=False)
            return target
        if suffix in {".parquet", ".pq"}:
            try:
                self.frame.to_parquet(target, index=False)
            except ImportError as exc:
                raise RuntimeError(
                    "Parquet export requires pyarrow or fastparquet. "
                    "Install Data2MPC with its standard dependencies, or set "
                    "artifacts.simulation_path to a .csv file."
                ) from exc
            return target
        raise ValueError("simulation artifact path must end in .parquet, .pq, or .csv")

    def save_solver_log(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for item in self.solver_log:
                fh.write(json.dumps(item) + "\n")


def simulate_closed_loop(
    controller: LinearMPCController,
    config: Data2MPCConfig,
    model=None,
    export: bool = False,
    initial_state: np.ndarray | list[float] | None = None,
    reference: np.ndarray | list[float] | None = None,
) -> SimulationResult:
    model = controller.model
    x = np.asarray(
        initial_state
        if initial_state is not None
        else config.simulation.initial_state
        if config.simulation.initial_state is not None
        else np.zeros(model.nx),
        dtype=float,
    )
    ref_value = (
        np.asarray(reference, dtype=float)
        if reference is not None
        else np.asarray(config.simulation.reference, dtype=float)
        if config.simulation.reference is not None
        else np.zeros(model.nx)
    )
    rows = []
    solver_log = []
    rng = np.random.default_rng(7)
    for step in range(config.simulation.steps):
        ref_horizon = reference_at_step(ref_value, controller.horizon, step)
        result = controller.compute_control(x, ref_horizon)
        u = result.control
        row = {
            "step": step,
            "t": step * model.sample_time,
            "solver_status": result.status,
            "solver": result.solver,
            "solver_iter": result.iterations,
            "solve_time_ms": result.solve_time_ms,
            "objective": result.objective,
        }
        for name, value in zip(model.state_names, x, strict=True):
            row[name] = float(value)
            if not name.startswith("x_"):
                row[f"x_{name}"] = float(value)
        for index, value in enumerate(ref_horizon[0]):
            state_name = model.state_names[index]
            row[f"r_{state_name}"] = float(value)
        for name, value in zip(model.input_names, u, strict=True):
            row[name] = float(value)
            if not name.startswith("u_"):
                row[f"u_{name}"] = float(value)
        rows.append(row)
        solver_log.append(
            {
                "step": step,
                "status": result.status,
                "solver": result.solver,
                "iterations": result.iterations,
                "solve_time_ms": result.solve_time_ms,
                "objective": result.objective,
            }
        )
        x = model.predict_next(x, u)
        if config.simulation.noise_std:
            x = x + rng.normal(0.0, config.simulation.noise_std, size=model.nx)
    result = SimulationResult(frame=pd.DataFrame(rows), solver_log=solver_log)
    if export:
        from data2mpc.export.artifacts import save_controller, save_simulation
        from data2mpc.export.report import write_report

        controller.model.save(config.artifact_path("model"))
        save_controller(config, controller)
        save_simulation(config, result)
        write_report(config, "md")
    return result
