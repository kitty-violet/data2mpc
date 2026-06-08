from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from data2mpc.config import load_config
from data2mpc.export.artifacts import (
    save_controller,
    save_fit_artifacts,
    save_simulation,
    write_json,
)
from data2mpc.export.report import write_report
from data2mpc.identification.linear import LinearModel, fit_linear_model
from data2mpc.identification.metrics import evaluate_model
from data2mpc.io import DataValidationError, load_timeseries
from data2mpc.mpc.controller import LinearMPCController
from data2mpc.preprocess import prepare_data
from data2mpc.simulation.closed_loop import simulate_closed_loop

app = typer.Typer(
    help="Turn offline experiment data into validated linear models and simulatable MPC controllers."
)
console = Console()


ConfigArg = Annotated[Path, typer.Argument(help="Path to a Data2MPC YAML config file.")]


@app.command()
def fit(config: ConfigArg) -> None:
    """Fit x[k+1] = A x[k] + B u[k] + c and write model/metrics artifacts."""
    cfg, prepared = _load_prepared(config)
    model = fit_linear_model(prepared.train, cfg)
    metrics = evaluate_model(model, prepared.validation, cfg)
    model_path, metrics_path = save_fit_artifacts(cfg, model, metrics, prepared.quality_messages)
    _print_metrics(metrics.to_dict())
    console.print(f"[green]Model written:[/] {model_path}")
    console.print(f"[green]Metrics written:[/] {metrics_path}")


@app.command()
def validate(
    config: ConfigArg,
    model: Annotated[Optional[Path], typer.Option(help="Model JSON path.")] = None,
) -> None:
    """Validate an existing fitted model on the validation split."""
    cfg, prepared = _load_prepared(config)
    model_path = model or cfg.artifact_path("model")
    fitted = LinearModel.load(model_path)
    metrics = evaluate_model(fitted, prepared.validation, cfg)
    write_json(cfg.artifact_path("metrics"), metrics.to_dict())
    _print_metrics(metrics.to_dict())
    console.print(f"[green]Validation metrics written:[/] {cfg.artifact_path('metrics')}")


@app.command("build-controller")
def build_controller(
    config: ConfigArg,
    model: Annotated[Optional[Path], typer.Option(help="Model JSON path.")] = None,
) -> None:
    """Build a constrained linear MPC controller artifact."""
    cfg = load_config(config)
    fitted = LinearModel.load(model or cfg.artifact_path("model"))
    controller = LinearMPCController.from_config(fitted, cfg)
    path = save_controller(cfg, controller)
    console.print(f"[green]Controller written:[/] {path}")


@app.command()
def simulate(
    config: ConfigArg,
    controller: Annotated[Optional[Path], typer.Option(help="Controller JSON path.")] = None,
) -> None:
    """Run offline closed-loop simulation using the MPC controller artifact."""
    cfg = load_config(config)
    control = LinearMPCController.load(controller or cfg.artifact_path("controller"))
    result = simulate_closed_loop(control, cfg)
    simulation_path, solver_path = save_simulation(cfg, result)
    console.print(f"[green]Simulation written:[/] {simulation_path}")
    console.print(f"[green]Solver log written:[/] {solver_path}")
    _print_simulation_summary(result.frame)


@app.command("export-report")
def export_report(
    config: ConfigArg,
    format: Annotated[str, typer.Option("--format", help="Report format: md or html.")] = "md",
) -> None:
    """Export a Markdown or simple HTML report from generated artifacts."""
    if format not in {"md", "html"}:
        raise typer.BadParameter("format must be 'md' or 'html'")
    cfg = load_config(config)
    path = write_report(cfg, format)
    console.print(f"[green]Report written:[/] {path}")


def _load_prepared(config: Path):
    cfg = load_config(config)
    try:
        frame = load_timeseries(cfg.data_path, cfg)
        prepared = prepare_data(frame, cfg)
    except DataValidationError as exc:
        console.print(f"[red]Data validation failed:[/] {exc}")
        raise typer.Exit(code=2) from exc
    return cfg, prepared


def _print_metrics(metrics: dict) -> None:
    table = Table(title="Validation Metrics")
    table.add_column("metric")
    table.add_column("value", justify="right")
    for key, value in metrics.items():
        if isinstance(value, float):
            shown = f"{value:.6g}"
        else:
            shown = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
        table.add_row(key, shown)
    console.print(table)


def _print_simulation_summary(frame) -> None:
    table = Table(title="Simulation Summary")
    table.add_column("field")
    table.add_column("value", justify="right")
    table.add_row("steps", str(len(frame)))
    if "objective" in frame:
        table.add_row("mean objective", f"{frame['objective'].mean():.6g}")
    if "solver_status" in frame:
        table.add_row("statuses", ", ".join(sorted(frame["solver_status"].unique())))
    console.print(table)


if __name__ == "__main__":
    app()
