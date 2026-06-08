from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from data2mpc.config import Data2MPCConfig
from data2mpc.io import DataValidationError, check_quality


@dataclass
class PreparedData:
    frame: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    quality_messages: list[str]


@dataclass
class TransitionData:
    x: np.ndarray
    u: np.ndarray
    x_next: np.ndarray
    row_index: np.ndarray


def prepare_data(df: pd.DataFrame, config: Data2MPCConfig) -> PreparedData:
    issues = check_quality(df, config)
    errors = [issue.message for issue in issues if issue.severity == "error"]
    if errors:
        raise DataValidationError("; ".join(errors))

    columns = config.columns
    out = df.copy()
    if config.preprocess.sort:
        sort_columns = [columns.time] if not columns.episode else [columns.episode, columns.time]
        out = out.sort_values(sort_columns, kind="mergesort")
    if config.preprocess.drop_duplicate_time:
        subset = [columns.time] if not columns.episode else [columns.episode, columns.time]
        out = out.drop_duplicates(subset=subset, keep="last")

    signal_columns = [*columns.states, *columns.inputs, *columns.outputs, *columns.references]
    required_signal_columns = [columns.time, *columns.states, *columns.inputs]
    if config.preprocess.drop_missing:
        out = out.dropna(subset=required_signal_columns)
    elif out[required_signal_columns].isna().any().any():
        raise DataValidationError("required time/state/input values contain missing values")
    out[signal_columns] = out[signal_columns].interpolate(limit_direction="both")

    if config.preprocess.filter_window:
        window = config.preprocess.filter_window
        out[signal_columns] = (
            out.groupby(columns.episode, sort=False)[signal_columns]
            .rolling(window=window, min_periods=1, center=True)
            .mean()
            .reset_index(level=0, drop=True)
            if columns.episode
            else out[signal_columns].rolling(window=window, min_periods=1, center=True).mean()
        )

    if config.preprocess.lowpass_cutoff_hz:
        out = _lowpass_filter(out, signal_columns, config)

    if len(out) < 3:
        raise DataValidationError("at least three samples are required after preprocessing")

    train, validation = split_frame(out, config)
    return PreparedData(
        frame=out.reset_index(drop=True),
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        quality_messages=[issue.message for issue in issues],
    )


def _lowpass_filter(
    frame: pd.DataFrame,
    signal_columns: list[str],
    config: Data2MPCConfig,
) -> pd.DataFrame:
    cutoff = float(config.preprocess.lowpass_cutoff_hz or 0.0)
    nyquist = 0.5 / config.sample_time
    if cutoff <= 0.0 or cutoff >= nyquist:
        raise DataValidationError(
            f"lowpass_cutoff_hz must be between 0 and Nyquist frequency {nyquist:g} Hz"
        )

    sos = butter(2, cutoff / nyquist, btype="lowpass", output="sos")
    filtered = frame.copy()
    groups = (
        filtered.groupby(config.columns.episode, sort=False)
        if config.columns.episode
        else [(None, filtered)]
    )
    for _, group in groups:
        if len(group) < 4:
            continue
        values = group[signal_columns].to_numpy(dtype=float)
        padlen = min(len(group) - 1, 6)
        filtered_values = sosfiltfilt(sos, values, axis=0, padlen=padlen)
        filtered.loc[group.index, signal_columns] = filtered_values
    return filtered


def split_frame(df: pd.DataFrame, config: Data2MPCConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    fraction = config.split.train_fraction
    if config.columns.episode:
        groups = list(df.groupby(config.columns.episode, sort=False))
        if config.split.shuffle:
            rng = np.random.default_rng(config.split.seed)
            order = rng.permutation(len(groups))
            groups = [groups[int(index)] for index in order]
        train_parts = []
        val_parts = []
        for _, group in groups:
            cutoff = max(2, int(len(group) * fraction))
            cutoff = min(cutoff, len(group) - 1)
            train_parts.append(group.iloc[:cutoff])
            val_parts.append(group.iloc[cutoff:])
        return pd.concat(train_parts), pd.concat(val_parts)

    if config.split.shuffle:
        # Preserve time adjacency for transition construction; only the train/validation
        # boundary moves. Random row shuffling would create false x[k] -> x[k+1] pairs.
        rng = np.random.default_rng(config.split.seed)
        low = max(2, int(len(df) * max(0.2, fraction - 0.1)))
        high = min(len(df) - 1, int(len(df) * min(0.9, fraction + 0.1)))
        cutoff = int(rng.integers(low, high + 1)) if high >= low else int(len(df) * fraction)
        return df.iloc[:cutoff].copy(), df.iloc[cutoff:].copy()

    cutoff = max(2, int(len(df) * fraction))
    cutoff = min(cutoff, len(df) - 1)
    return df.iloc[:cutoff].copy(), df.iloc[cutoff:].copy()


def make_transitions(df: pd.DataFrame, config: Data2MPCConfig) -> TransitionData:
    return make_transitions_from_columns(
        df,
        states=config.columns.states,
        inputs=config.columns.inputs,
        episode=config.columns.episode,
    )


def make_transitions_from_columns(
    df: pd.DataFrame,
    states: list[str],
    inputs: list[str],
    episode: str | None = None,
) -> TransitionData:
    x_parts: list[np.ndarray] = []
    u_parts: list[np.ndarray] = []
    next_parts: list[np.ndarray] = []
    row_parts: list[np.ndarray] = []
    groups = df.groupby(episode, sort=False) if episode else [(None, df)]
    for _, group in groups:
        if len(group) < 2:
            continue
        x_values = group[states].to_numpy(dtype=float)
        u_values = group[inputs].to_numpy(dtype=float)
        x_parts.append(x_values[:-1])
        u_parts.append(u_values[:-1])
        next_parts.append(x_values[1:])
        row_parts.append(group.index.to_numpy()[:-1])
    if not x_parts:
        raise DataValidationError("no valid state transitions could be formed")
    return TransitionData(
        x=np.vstack(x_parts),
        u=np.vstack(u_parts),
        x_next=np.vstack(next_parts),
        row_index=np.concatenate(row_parts),
    )
