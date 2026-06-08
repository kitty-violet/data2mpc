from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data2mpc.config import ColumnConfig, Data2MPCConfig


class DataValidationError(ValueError):
    """Raised when input data does not match the configured schema."""


@dataclass(frozen=True)
class DataQualityIssue:
    severity: str
    code: str
    message: str


def load_timeseries(path: str | Path, config: Data2MPCConfig | None = None) -> pd.DataFrame:
    data_path = config.resolve_path(path) if config else Path(path)
    suffix = data_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(data_path)
    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(data_path)
    else:
        raise DataValidationError(f"unsupported input format: {data_path.suffix}")
    if config:
        validate_columns(df, config.columns)
    return df


def validate_columns(df: pd.DataFrame, columns: ColumnConfig) -> None:
    required = [columns.time, *columns.states, *columns.inputs]
    required.extend(columns.outputs)
    required.extend(columns.references)
    if columns.episode:
        required.append(columns.episode)
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise DataValidationError(f"missing required columns: {', '.join(missing)}")


def check_quality(df: pd.DataFrame, config: Data2MPCConfig) -> list[DataQualityIssue]:
    issues: list[DataQualityIssue] = []
    columns = config.columns
    validate_columns(df, columns)
    numeric_columns = [*columns.states, *columns.inputs, *columns.outputs, *columns.references]
    for name in numeric_columns:
        missing_fraction = float(df[name].isna().mean())
        if missing_fraction > config.preprocess.max_missing_fraction:
            severity = "warning" if config.preprocess.drop_missing else "error"
            issues.append(
                DataQualityIssue(
                    severity=severity,
                    code="missing_values",
                    message=f"{name} has {missing_fraction:.1%} missing values",
                )
            )
        if not pd.api.types.is_numeric_dtype(df[name]):
            issues.append(
                DataQualityIssue(
                    severity="error",
                    code="non_numeric",
                    message=f"{name} must be numeric",
                )
            )
        elif config.preprocess.require_finite and pd.Series(df[name]).isin(
            [float("inf"), float("-inf")]
        ).any():
            issues.append(
                DataQualityIssue(
                    severity="error",
                    code="non_finite",
                    message=f"{name} contains infinite values",
                )
            )
    if not pd.api.types.is_numeric_dtype(df[columns.time]):
        issues.append(
            DataQualityIssue(
                severity="error",
                code="non_numeric_time",
                message=f"{columns.time} must be numeric",
            )
        )
        return issues

    grouped = _episode_groups(df, columns.episode)
    for episode, group in grouped:
        times = group[columns.time].to_numpy()
        if len(times) < 2:
            issues.append(
                DataQualityIssue(
                    severity="warning",
                    code="short_episode",
                    message=f"episode {episode!r} has fewer than two samples",
                )
            )
            continue
        deltas = pd.Series(times).diff().dropna()
        non_positive = deltas[deltas <= 0]
        if len(non_positive):
            issues.append(
                DataQualityIssue(
                    severity="warning",
                    code="time_not_strictly_increasing",
                    message=f"episode {episode!r} contains non-increasing timestamps",
                )
            )
        expected = config.sample_time
        tolerance = config.preprocess.sample_time_tolerance * expected
        abnormal = (deltas - expected).abs() > tolerance
        if abnormal.any():
            issues.append(
                DataQualityIssue(
                    severity="warning",
                    code="sample_time_jitter",
                    message=(
                        f"episode {episode!r} has {int(abnormal.sum())} sample intervals "
                        f"outside {expected:g} +/- {tolerance:g}"
                    ),
                )
            )
    return issues


def _episode_groups(df: pd.DataFrame, episode_column: str | None):
    if episode_column:
        return df.groupby(episode_column, sort=False)
    return [(None, df)]
