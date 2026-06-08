from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ColumnConfig(BaseModel):
    time: str
    states: list[str]
    inputs: list[str]
    outputs: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    episode: str | None = None

    @field_validator("states", "inputs")
    @classmethod
    def require_non_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("must contain at least one column")
        return value

    @model_validator(mode="after")
    def require_unique_names(self) -> ColumnConfig:
        named = [self.time, *self.states, *self.inputs, *self.outputs, *self.references]
        if self.episode:
            named.append(self.episode)
        duplicates = sorted({name for name in named if named.count(name) > 1})
        if duplicates:
            raise ValueError(f"column names must be unique across roles: {duplicates}")
        return self


class SplitConfig(BaseModel):
    train_fraction: float = Field(default=0.7, gt=0.0, lt=1.0)
    shuffle: bool = False
    seed: int = 42


class PreprocessConfig(BaseModel):
    sort: bool = True
    drop_duplicate_time: bool = True
    drop_missing: bool = True
    require_finite: bool = True
    filter_window: int | None = Field(default=None, ge=2)
    lowpass_cutoff_hz: float | None = Field(default=None, gt=0.0)
    standardize: bool = False
    max_missing_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    sample_time_tolerance: float = Field(default=0.05, ge=0.0)


class IdentificationConfig(BaseModel):
    method: Literal["ols", "ridge"] = "ridge"
    alpha: float = Field(default=1e-8, ge=0.0)


class BoxConstraints(BaseModel):
    state_min: list[float] | None = None
    state_max: list[float] | None = None
    input_min: list[float] | None = None
    input_max: list[float] | None = None


class SolverConfig(BaseModel):
    name: Literal["auto", "osqp", "scipy"] = "auto"
    warm_start: bool = True
    eps_abs: float = Field(default=1e-5, gt=0.0)
    eps_rel: float = Field(default=1e-5, gt=0.0)
    max_iter: int = Field(default=10000, ge=1)

    @field_validator("name", mode="before")
    @classmethod
    def normalize_name(cls, value: Any) -> Any:
        if value == "scipy-slsqp":
            return "scipy"
        return value


class MPCConfig(BaseModel):
    horizon: int = Field(default=20, ge=1)
    q: list[float] | None = None
    r: list[float] | None = None
    terminal_q: list[float] | None = None
    constraints: BoxConstraints = Field(default_factory=BoxConstraints)
    solver: SolverConfig = Field(default_factory=SolverConfig)

    @field_validator("solver", mode="before")
    @classmethod
    def normalize_solver(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"name": value}
        return value


class SimulationConfig(BaseModel):
    steps: int = Field(default=80, ge=1)
    initial_state: list[float] | None = None
    reference: list[float] | None = None
    noise_std: float = Field(default=0.0, ge=0.0)


class ArtifactConfig(BaseModel):
    output_dir: Path = Path("artifacts")
    model: str = "model.json"
    controller: str = "controller.json"
    metrics: str = "metrics.json"
    simulation: str = "simulation.parquet"
    report: str = "report.md"
    solver_log: str = "solver_log.jsonl"


class Data2MPCConfig(BaseModel):
    data_path: Path
    sample_time: float = Field(gt=0.0)
    columns: ColumnConfig
    split: SplitConfig = Field(default_factory=SplitConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    identification: IdentificationConfig = Field(default_factory=IdentificationConfig)
    mpc: MPCConfig = Field(default_factory=MPCConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    artifacts: ArtifactConfig = Field(default_factory=ArtifactConfig)
    config_path: Path | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def normalize_schema(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if "data" not in data:
            return data

        raw = dict(data)
        data_section = raw.get("data") or {}
        mpc_section = raw.get("mpc") or {}
        artifacts_section = raw.get("artifacts") or {}
        identification_section = raw.get("identification") or {}
        split_section = raw.get("split") or {}
        preprocess_section = raw.get("preprocess") or {}

        simulation_section = raw.get("simulation", {})
        if isinstance(simulation_section, dict) and isinstance(simulation_section.get("reference"), dict):
            reference = simulation_section["reference"]
            if reference.get("mode", "constant") == "constant":
                simulation_section = dict(simulation_section)
                simulation_section["reference"] = reference.get("value")

        normalized: dict[str, Any] = {
            "data_path": data_section.get("path", raw.get("data_path")),
            "sample_time": data_section.get(
                "sample_time", mpc_section.get("sample_time", raw.get("sample_time"))
            ),
            "columns": {
                "time": data_section.get("time_column"),
                "states": data_section.get("state_columns", []),
                "inputs": data_section.get("input_columns", []),
                "outputs": data_section.get("output_columns", []),
                "references": data_section.get("reference_columns", []),
                "episode": data_section.get("episode_column"),
            },
            "split": {
                "train_fraction": 1.0 - float(split_section.get("validation_fraction", 0.3)),
                "shuffle": bool(split_section.get("shuffle", False)),
                "seed": int(split_section.get("seed", 42)),
            },
            "preprocess": {
                "sort": bool(preprocess_section.get("sort", True)),
                "drop_duplicate_time": bool(preprocess_section.get("drop_duplicate_time", True)),
                "drop_missing": bool(preprocess_section.get("drop_missing", True)),
                "require_finite": bool(preprocess_section.get("require_finite", True)),
                "filter_window": preprocess_section.get("filter_window"),
                "lowpass_cutoff_hz": preprocess_section.get("lowpass_cutoff_hz"),
                "standardize": bool(preprocess_section.get("standardize", False)),
                "max_missing_fraction": float(preprocess_section.get("max_missing_fraction", 0.0)),
                "sample_time_tolerance": float(preprocess_section.get("sample_time_tolerance", 0.05)),
            },
            "identification": {
                "method": identification_section.get("method", "ridge"),
                "alpha": identification_section.get(
                    "ridge_alpha", identification_section.get("alpha", 1e-8)
                ),
            },
            "mpc": {
                "horizon": mpc_section.get("horizon", 20),
                "q": (mpc_section.get("weights") or {}).get("Q"),
                "r": (mpc_section.get("weights") or {}).get("R"),
                "terminal_q": (mpc_section.get("weights") or {}).get("Q_terminal"),
                "constraints": {
                    "state_min": (mpc_section.get("constraints") or {}).get("state_lower"),
                    "state_max": (mpc_section.get("constraints") or {}).get("state_upper"),
                    "input_min": (mpc_section.get("constraints") or {}).get("input_lower"),
                    "input_max": (mpc_section.get("constraints") or {}).get("input_upper"),
                },
                "solver": mpc_section.get("solver") or {},
            },
            "simulation": simulation_section,
            "artifacts": {
                "output_dir": artifacts_section.get("output_dir", "artifacts"),
                "model": artifacts_section.get("model_path", "model.json"),
                "controller": artifacts_section.get("controller_path", "controller.json"),
                "metrics": artifacts_section.get("metrics_path", "metrics.json"),
                "simulation": artifacts_section.get("simulation_path", "simulation.parquet"),
                "report": artifacts_section.get("report_path", "report.md"),
                "solver_log": artifacts_section.get("solver_log_path", "solver_log.jsonl"),
            },
        }
        for key, value in raw.items():
            normalized.setdefault(key, value)
        return normalized

    @model_validator(mode="before")
    @classmethod
    def normalize_simulation_reference(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        simulation = data.get("simulation")
        if isinstance(simulation, dict) and isinstance(simulation.get("reference"), dict):
            reference = simulation["reference"]
            if reference.get("mode", "constant") == "constant":
                simulation = dict(simulation)
                simulation["reference"] = reference.get("value")
                data = dict(data)
                data["simulation"] = simulation
        return data

    @model_validator(mode="after")
    def validate_vector_lengths(self) -> Data2MPCConfig:
        nx = len(self.columns.states)
        nu = len(self.columns.inputs)
        checks = [
            ("mpc.q", self.mpc.q, nx),
            ("mpc.terminal_q", self.mpc.terminal_q, nx),
            ("mpc.r", self.mpc.r, nu),
            ("mpc.constraints.state_min", self.mpc.constraints.state_min, nx),
            ("mpc.constraints.state_max", self.mpc.constraints.state_max, nx),
            ("mpc.constraints.input_min", self.mpc.constraints.input_min, nu),
            ("mpc.constraints.input_max", self.mpc.constraints.input_max, nu),
            ("simulation.initial_state", self.simulation.initial_state, nx),
            ("simulation.reference", self.simulation.reference, nx),
        ]
        for name, values, expected in checks:
            if values is not None and len(values) != expected:
                raise ValueError(f"{name} must have length {expected}")
        return self

    @property
    def base_dir(self) -> Path:
        if self.config_path:
            return self.config_path.parent
        return Path.cwd()

    def resolve_path(self, path: Path | str) -> Path:
        raw = Path(path)
        if raw.is_absolute():
            return raw
        if self.config_path:
            return (self.base_dir / raw).resolve()
        return (Path.cwd() / raw).resolve()

    def artifact_dir(self) -> Path:
        return self.resolve_path(self.artifacts.output_dir)

    def artifact_path(self, name: str) -> Path:
        return self.artifact_dir() / getattr(self.artifacts, name)


def load_config(path: str | Path) -> Data2MPCConfig:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    config = Data2MPCConfig.model_validate(data)
    config.config_path = config_path
    return config


def dump_config(config: Data2MPCConfig) -> dict:
    return config.model_dump(mode="json", exclude={"config_path"})
