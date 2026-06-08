from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd

from data2mpc.config import Data2MPCConfig
from data2mpc.export.artifacts import read_json


def build_markdown_report(
    config: Data2MPCConfig,
    metrics: dict | None = None,
    simulation: pd.DataFrame | None = None,
) -> str:
    metrics = metrics or _read_optional_json(config.artifact_path("metrics"))
    simulation = simulation if simulation is not None else _read_optional_simulation(config)
    lines = [
        "# Data2MPC Report",
        "",
        "## Dataset",
        "",
        f"- Data path: `{config.data_path}`",
        f"- Sample time: `{config.sample_time}`",
        f"- States: `{', '.join(config.columns.states)}`",
        f"- Inputs: `{', '.join(config.columns.inputs)}`",
        f"- Episode column: `{config.columns.episode or 'none'}`",
        "",
        "## Identification",
        "",
        f"- Method: `{config.identification.method}`",
        f"- Ridge alpha: `{config.identification.alpha}`",
        "",
        "## Validation Metrics",
        "",
    ]
    if metrics:
        for key in ["one_step_nrmse", "one_step_mae", "rollout_nrmse", "rollout_mae", "samples"]:
            if key in metrics:
                value = metrics[key]
                if isinstance(value, float):
                    lines.append(f"- {key}: `{value:.6g}`")
                else:
                    lines.append(f"- {key}: `{value}`")
    else:
        lines.append("- Metrics artifact was not found.")

    lines.extend(
        [
            "",
            "## MPC",
            "",
            f"- Horizon: `{config.mpc.horizon}`",
            f"- Q: `{config.mpc.q or 'default'}`",
            f"- R: `{config.mpc.r or 'default'}`",
            "",
            "## Simulation",
            "",
        ]
    )
    if simulation is not None and not simulation.empty:
        final = simulation.iloc[-1]
        lines.append(f"- Steps: `{len(simulation)}`")
        for state in config.columns.states:
            column = f"x_{state}"
            if column in simulation.columns:
                lines.append(f"- Final {state}: `{float(final[column]):.6g}`")
        for state in config.columns.states:
            x_col = f"x_{state}"
            r_col = f"r_{state}"
            if x_col in simulation.columns and r_col in simulation.columns:
                error = float((simulation[x_col] - simulation[r_col]).abs().mean())
                lines.append(f"- Mean absolute tracking error {state}: `{error:.6g}`")
    else:
        lines.append("- Simulation artifact was not found.")

    lines.extend(
        [
            "",
            "## Safety Boundary",
            "",
            "Data2MPC is an offline modeling and simulation tool. Do not connect generated "
            "controllers directly to hardware without independent engineering review, "
            "plant-specific safety interlocks, and fallback control.",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(config: Data2MPCConfig, fmt: str = "md") -> Path:
    report = build_markdown_report(config)
    configured = config.artifact_path("report")
    target = configured.with_suffix(".html") if fmt == "html" else configured.with_suffix(".md")
    target.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "html":
        html = _markdown_to_simple_html(report)
        target.write_text(html, encoding="utf-8")
    else:
        target.write_text(report, encoding="utf-8")
    return target


def _read_optional_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return read_json(path)


def _read_optional_simulation(config: Data2MPCConfig) -> pd.DataFrame | None:
    path = config.artifact_path("simulation")
    fallback = path.with_suffix(".csv")
    try:
        if path.exists():
            return pd.read_parquet(path)
        if fallback.exists():
            return pd.read_csv(fallback)
    except Exception:
        if fallback.exists():
            return pd.read_csv(fallback)
    return None


def _markdown_to_simple_html(markdown: str) -> str:
    body_lines = []
    in_list = False
    for line in markdown.splitlines():
        if line.startswith("# "):
            if in_list:
                body_lines.append("</ul>")
                in_list = False
            body_lines.append(f"<h1>{escape(line[2:])}</h1>")
        elif line.startswith("## "):
            if in_list:
                body_lines.append("</ul>")
                in_list = False
            body_lines.append(f"<h2>{escape(line[3:])}</h2>")
        elif line.startswith("- "):
            if not in_list:
                body_lines.append("<ul>")
                in_list = True
            body_lines.append(f"<li>{_escape_inline_markdown(line[2:])}</li>")
        elif not line.strip():
            if in_list:
                body_lines.append("</ul>")
                in_list = False
        else:
            if in_list:
                body_lines.append("</ul>")
                in_list = False
            body_lines.append(f"<p>{_escape_inline_markdown(line)}</p>")
    if in_list:
        body_lines.append("</ul>")
    return (
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>Data2MPC Report</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:920px;margin:40px auto;"
        "line-height:1.5;padding:0 20px}code{background:#f3f4f6;padding:2px 4px}"
        "h1,h2{color:#111827}</style></head><body>"
        + "\n".join(body_lines)
        + "</body></html>"
    )


def _escape_inline_markdown(text: str) -> str:
    parts = escape(text).split("`")
    for index in range(1, len(parts), 2):
        parts[index] = f"<code>{parts[index]}</code>"
    return "".join(parts)
