#!/usr/bin/env python3
"""
Identify a discrete-time affine nominal dynamics model from MuJoCo CSV logs.

Model
-----
    x[k+1] = A_d x[k] + B_d u[k] + c + w[k]
    w[k] ~ N(0, Q)

The script:
  1. loads one or more CSV datasets,
  2. keeps nominal / valid samples,
  3. splits data without crossing episode boundaries,
  4. fits A_d, B_d, c by ridge regression,
  5. estimates Q from training one-step residuals,
  6. reports one-step prediction metrics,
  7. evaluates open-loop multi-step rollouts,
  8. saves the identified model, metrics, CSV diagnostics, and plots.

Typical use
-----------
python scripts/fit_nominal_dynamics.py \
    --csv datasets/lqr_dataset_step_v001.csv \
          datasets/lqr_dataset_step_v002.csv \
    --out-dir models/nominal_dynamics_v1 \
    --states pitch_rad,wy_rad_s,x_m,encoder_forward_vel_true_m_s \
    --controls lqr_motor_vel_cmd_rad_s \
    --rollout-horizon 200

Dependencies
------------
    pip install numpy pandas matplotlib
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STATE_ALIASES: dict[str, list[str]] = {
    "pitch": ["pitch_rad", "theta_rad", "body_pitch_rad"],
    "pitch_rate": ["wy_rad_s", "pitch_rate_rad_s", "theta_dot_rad_s"],
    "position": ["x_m", "forward_position_m", "position_m"],
    "velocity": [
        "encoder_forward_vel_true_m_s",
        "forward_vel_true_m_s",
        "vx_m_s",
        "x_dot_m_s",
        "velocity_m_s",
    ],
}

SCALAR_CONTROL_CANDIDATES = [
    "lqr_motor_vel_cmd_rad_s",
    "lqr_motor_vel_raw_rad_s",
    "motor_command_rad_s",
    "control_input",
    "u",
]

LEFT_CONTROL_CANDIDATES = [
    "ctrl_l_rad_s",
    "left_motor_cmd_rad_s",
    "motor_left_cmd",
]

RIGHT_CONTROL_CANDIDATES = [
    "ctrl_r_rad_s",
    "right_motor_cmd_rad_s",
    "motor_right_cmd",
]

ORDER_CANDIDATES = ["control_step", "time_s", "step", "sample"]


@dataclass
class SplitFrames:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    strategy: str


@dataclass
class TransitionSet:
    x: np.ndarray
    u: np.ndarray
    y: np.ndarray
    episode: np.ndarray
    source_index: np.ndarray

    def __len__(self) -> int:
        return len(self.x)


@dataclass
class IdentifiedModel:
    A: np.ndarray
    B: np.ndarray
    c: np.ndarray
    Q: np.ndarray
    regressor_mean: np.ndarray
    regressor_scale: np.ndarray
    ridge: float


# ---------------------------------------------------------------------------
# Parsing and column detection
# ---------------------------------------------------------------------------


def comma_list(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def first_existing(columns: Iterable[str], candidates: Sequence[str]) -> str | None:
    colset = set(columns)
    return next((name for name in candidates if name in colset), None)


def detect_state_columns(df: pd.DataFrame) -> list[str]:
    selected: list[str] = []
    missing: list[str] = []
    for semantic_name, aliases in STATE_ALIASES.items():
        found = first_existing(df.columns, aliases)
        if found is None:
            missing.append(f"{semantic_name}: one of {aliases}")
        else:
            selected.append(found)
    if missing:
        raise ValueError(
            "Could not auto-detect the four nominal states. Missing:\n  - "
            + "\n  - ".join(missing)
            + "\nPass --states explicitly."
        )
    return selected


def detect_order_column(df: pd.DataFrame) -> str:
    found = first_existing(df.columns, ORDER_CANDIDATES)
    if found is None:
        # The synthetic row order is still valid within each input file / episode.
        return "_source_row"
    return found


def add_control_columns(df: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    """Select or derive control columns without silently assuming wheel signs."""
    df = df.copy()

    if args.controls:
        controls = comma_list(args.controls)
        missing = [c for c in controls if c not in df.columns]
        if missing:
            raise ValueError(f"Missing explicit control columns: {missing}")
        return df, controls

    scalar = first_existing(df.columns, SCALAR_CONTROL_CANDIDATES)
    left = args.left_control_col or first_existing(df.columns, LEFT_CONTROL_CANDIDATES)
    right = args.right_control_col or first_existing(df.columns, RIGHT_CONTROL_CANDIDATES)

    mode = args.control_mode
    if mode == "auto":
        if scalar is not None:
            return df, [scalar]
        if left is not None and right is not None:
            return df, [left, right]
        raise ValueError(
            "Could not auto-detect a control input. Pass --controls, or specify "
            "--left-control-col/--right-control-col."
        )

    if mode == "single":
        if scalar is None:
            raise ValueError(
                f"No scalar control found among {SCALAR_CONTROL_CANDIDATES}. "
                "Pass --controls explicitly."
            )
        return df, [scalar]

    if left is None or right is None:
        raise ValueError(
            f"control-mode={mode!r} requires left and right control columns. "
            "Pass --left-control-col and --right-control-col."
        )
    if left not in df.columns or right not in df.columns:
        raise ValueError(f"Missing wheel control columns: left={left!r}, right={right!r}")

    left_signed = args.left_control_sign * df[left].astype(float)
    right_signed = args.right_control_sign * df[right].astype(float)

    if mode == "both":
        df["u_left_signed"] = left_signed
        df["u_right_signed"] = right_signed
        return df, ["u_left_signed", "u_right_signed"]

    df["u_common"] = 0.5 * (left_signed + right_signed)
    if mode == "common":
        return df, ["u_common"]

    if mode == "common-diff":
        df["u_diff"] = 0.5 * (right_signed - left_signed)
        return df, ["u_common", "u_diff"]

    raise ValueError(f"Unsupported control mode: {mode}")


# ---------------------------------------------------------------------------
# Dataset loading, filtering, splitting, and transition construction
# ---------------------------------------------------------------------------


def load_csvs(paths: Sequence[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    source_row_offset = 0
    for file_id, path in enumerate(paths):
        if not path.exists():
            raise FileNotFoundError(f"CSV not found: {path}")
        frame = pd.read_csv(path)
        frame["_source_file"] = str(path)
        frame["_file_id"] = file_id
        frame["_source_row"] = np.arange(len(frame), dtype=np.int64) + source_row_offset
        source_row_offset += len(frame) + 1

        if "episode" not in frame.columns:
            frame["episode"] = 0
        # Make episode IDs globally unique across multiple files.
        frame["_episode_global"] = (
            frame["episode"].astype(str).map(lambda x: f"file{file_id}:ep{x}")
        )
        frames.append(frame)

    if not frames:
        raise ValueError("No CSV files were provided.")
    return pd.concat(frames, ignore_index=True, sort=False)


def apply_nominal_filters(
    df: pd.DataFrame,
    state_cols: Sequence[str],
    control_cols: Sequence[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, int]]:
    out = df.copy()
    counts: dict[str, int] = {"raw_rows": len(out)}

    required = list(state_cols) + list(control_cols)
    if "time_s" in out.columns:
        required.append("time_s")
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=required)
    counts["after_finite_required"] = len(out)

    pitch_col = state_cols[0]
    if args.max_abs_pitch_deg is not None:
        limit = math.radians(args.max_abs_pitch_deg)
        out = out[np.abs(out[pitch_col].astype(float)) <= limit]
        counts["after_pitch_filter"] = len(out)

    if not args.keep_saturated and "lqr_saturated" in out.columns:
        saturated = out["lqr_saturated"].astype(float).fillna(0.0) != 0.0
        out = out[~saturated]
        counts["after_saturation_filter"] = len(out)

    if not args.keep_fallen and "fallen" in out.columns:
        fallen = out["fallen"].astype(float).fillna(0.0) != 0.0
        out = out[~fallen]
        counts["after_fallen_filter"] = len(out)

    if args.max_abs_yaw_setpoint is not None and "yaw_setpoint_rad_s" in out.columns:
        out = out[
            np.abs(out["yaw_setpoint_rad_s"].astype(float))
            <= args.max_abs_yaw_setpoint
        ]
        counts["after_yaw_filter"] = len(out)

    if args.query:
        try:
            out = out.query(args.query, engine="python")
        except Exception as exc:  # pandas raises several query-related exception types
            raise ValueError(f"Invalid --query expression: {args.query!r}") from exc
        counts["after_custom_query"] = len(out)

    if len(out) < 10:
        raise ValueError(
            f"Only {len(out)} rows remain after filtering. Relax the filters or inspect the CSV columns."
        )

    return out.copy(), counts


def split_dataframe(df: pd.DataFrame, val_ratio: float, test_ratio: float, seed: int) -> SplitFrames:
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0):
        raise ValueError("val_ratio and test_ratio must be in [0, 1).")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1.")

    episodes = df["_episode_global"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)

    if len(episodes) >= 3:
        shuffled = episodes.copy()
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
        n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
        while n_test + n_val >= n:
            if n_val >= n_test and n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                break

        test_eps = set(shuffled[:n_test])
        val_eps = set(shuffled[n_test : n_test + n_val])
        train_eps = set(shuffled[n_test + n_val :])

        train = df[df["_episode_global"].isin(train_eps)].copy()
        val = df[df["_episode_global"].isin(val_eps)].copy()
        test = df[df["_episode_global"].isin(test_eps)].copy()
        return SplitFrames(train, val, test, "episode")

    # Fallback: chronological split within each episode. We create split-specific
    # pseudo-episodes so transitions never cross train/val/test boundaries.
    parts: dict[str, list[pd.DataFrame]] = {"train": [], "val": [], "test": []}
    for episode, group in df.groupby("_episode_global", sort=False):
        group = group.sort_values(detect_order_column(group)).copy()
        n = len(group)
        n_train = max(2, int(math.floor(n * (1.0 - val_ratio - test_ratio))))
        n_val = int(math.floor(n * val_ratio))
        n_train = min(n_train, n)
        n_val = min(n_val, max(0, n - n_train))

        ranges = {
            "train": (0, n_train),
            "val": (n_train, n_train + n_val),
            "test": (n_train + n_val, n),
        }
        for split_name, (a, b) in ranges.items():
            if b - a >= 2:
                piece = group.iloc[a:b].copy()
                piece["_episode_global"] = f"{episode}:{split_name}"
                parts[split_name].append(piece)

    def combine(name: str) -> pd.DataFrame:
        if not parts[name]:
            return df.iloc[0:0].copy()
        return pd.concat(parts[name], ignore_index=True, sort=False)

    return SplitFrames(combine("train"), combine("val"), combine("test"), "chronological")


def infer_nominal_dt(df: pd.DataFrame) -> tuple[float | None, dict[str, float]]:
    if "time_s" not in df.columns:
        return None, {}
    dt_values: list[np.ndarray] = []
    for _, group in df.groupby("_episode_global", sort=False):
        t = np.sort(group["time_s"].astype(float).to_numpy())
        if len(t) >= 2:
            d = np.diff(t)
            d = d[np.isfinite(d) & (d > 0)]
            if len(d):
                dt_values.append(d)
    if not dt_values:
        return None, {}
    dt = np.concatenate(dt_values)
    stats = {
        "median": float(np.median(dt)),
        "mean": float(np.mean(dt)),
        "std": float(np.std(dt)),
        "min": float(np.min(dt)),
        "max": float(np.max(dt)),
    }
    return stats["median"], stats


def _contiguous_mask(group: pd.DataFrame, order_col: str, max_gap_factor: float) -> np.ndarray:
    """Return a boolean mask for valid row-to-next-row transitions."""
    n = len(group)
    if n < 2:
        return np.zeros(0, dtype=bool)

    source_rows = group["_source_row"].to_numpy(dtype=np.int64)
    mask = np.diff(source_rows) == 1

    if order_col == "control_step":
        step = group[order_col].to_numpy(dtype=float)
        mask &= np.isclose(np.diff(step), 1.0)
    elif order_col == "time_s":
        t = group[order_col].to_numpy(dtype=float)
        dt = np.diff(t)
        positive = dt[np.isfinite(dt) & (dt > 0)]
        if len(positive):
            local_median = float(np.median(positive))
            mask &= (dt > 0) & (dt <= max_gap_factor * local_median)
        else:
            mask &= False
    else:
        order = group[order_col].to_numpy(dtype=float)
        mask &= np.diff(order) > 0

    return mask


def build_transitions(
    df: pd.DataFrame,
    state_cols: Sequence[str],
    control_cols: Sequence[str],
    control_lag: int,
    max_gap_factor: float,
) -> TransitionSet:
    if control_lag < 0:
        raise ValueError("control_lag must be >= 0.")

    xs: list[np.ndarray] = []
    us: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    eps: list[np.ndarray] = []
    src: list[np.ndarray] = []

    order_col = detect_order_column(df)
    for episode, group in df.groupby("_episode_global", sort=False):
        group = group.sort_values(order_col).reset_index(drop=True)
        if len(group) < control_lag + 2:
            continue

        contiguous = _contiguous_mask(group, order_col, max_gap_factor)
        states = group[list(state_cols)].to_numpy(dtype=float)
        controls = group[list(control_cols)].to_numpy(dtype=float)
        source_index = group["_source_row"].to_numpy(dtype=np.int64)

        # Transition i is x[i] -> x[i+1]. With control_lag=L, it uses u[i-L].
        transition_indices = np.arange(control_lag, len(group) - 1)
        valid = contiguous[transition_indices]
        transition_indices = transition_indices[valid]
        if len(transition_indices) == 0:
            continue

        xs.append(states[transition_indices])
        us.append(controls[transition_indices - control_lag])
        ys.append(states[transition_indices + 1])
        eps.append(np.full(len(transition_indices), episode, dtype=object))
        src.append(source_index[transition_indices])

    if not xs:
        nx = len(state_cols)
        nu = len(control_cols)
        return TransitionSet(
            np.empty((0, nx)),
            np.empty((0, nu)),
            np.empty((0, nx)),
            np.empty((0,), dtype=object),
            np.empty((0,), dtype=np.int64),
        )

    return TransitionSet(
        x=np.vstack(xs),
        u=np.vstack(us),
        y=np.vstack(ys),
        episode=np.concatenate(eps),
        source_index=np.concatenate(src),
    )


# ---------------------------------------------------------------------------
# Identification and metrics
# ---------------------------------------------------------------------------


def fit_affine_ridge(
    transitions: TransitionSet,
    ridge: float,
    q_eigenvalue_floor: float,
) -> IdentifiedModel:
    if len(transitions) == 0:
        raise ValueError("No training transitions are available.")
    if ridge < 0:
        raise ValueError("ridge must be >= 0.")

    z = np.hstack([transitions.x, transitions.u])
    mean = np.mean(z, axis=0)
    scale = np.std(z, axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    zs = (z - mean) / scale

    phi = np.hstack([zs, np.ones((len(zs), 1))])
    penalty = np.eye(phi.shape[1])
    penalty[-1, -1] = 0.0  # do not regularize the affine intercept

    lhs = phi.T @ phi + ridge * penalty
    rhs = phi.T @ transitions.y
    try:
        coeff = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        coeff = np.linalg.pinv(lhs) @ rhs

    scaled_linear = coeff[:-1].T
    intercept_scaled = coeff[-1]

    linear = scaled_linear / scale[np.newaxis, :]
    intercept = intercept_scaled - linear @ mean

    nx = transitions.x.shape[1]
    A = linear[:, :nx]
    B = linear[:, nx:]
    c = intercept

    residuals = transitions.y - (transitions.x @ A.T + transitions.u @ B.T + c)
    if len(residuals) >= 2:
        Q = np.cov(residuals, rowvar=False, ddof=1)
    else:
        Q = np.diag(np.maximum(np.square(residuals[0]), q_eigenvalue_floor))
    Q = np.atleast_2d(Q).astype(float)
    Q = 0.5 * (Q + Q.T)

    eigvals, eigvecs = np.linalg.eigh(Q)
    eigvals = np.maximum(eigvals, q_eigenvalue_floor)
    Q = (eigvecs * eigvals) @ eigvecs.T
    Q = 0.5 * (Q + Q.T)

    return IdentifiedModel(A, B, c, Q, mean, scale, ridge)


def predict_one_step(model: IdentifiedModel, transitions: TransitionSet) -> np.ndarray:
    return transitions.x @ model.A.T + transitions.u @ model.B.T + model.c


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, names: Sequence[str]) -> dict:
    if len(y_true) == 0:
        return {
            "n_samples": 0,
            "per_state": {name: {"rmse": None, "mae": None, "r2": None} for name in names},
        }

    err = y_pred - y_true
    rmse = np.sqrt(np.mean(err**2, axis=0))
    mae = np.mean(np.abs(err), axis=0)
    denom = np.sum((y_true - np.mean(y_true, axis=0)) ** 2, axis=0)
    numer = np.sum(err**2, axis=0)
    r2 = np.where(denom > 1e-15, 1.0 - numer / denom, np.nan)

    return {
        "n_samples": int(len(y_true)),
        "per_state": {
            name: {
                "rmse": float(rmse[i]),
                "mae": float(mae[i]),
                "r2": None if not np.isfinite(r2[i]) else float(r2[i]),
            }
            for i, name in enumerate(names)
        },
    }


def system_diagnostics(A: np.ndarray, B: np.ndarray) -> dict:
    eigvals = np.linalg.eigvals(A)
    nx = A.shape[0]
    ctrb = np.hstack([np.linalg.matrix_power(A, i) @ B for i in range(nx)])
    return {
        "A_eigenvalues": [
            {"real": float(np.real(v)), "imag": float(np.imag(v))} for v in eigvals
        ],
        "A_spectral_radius": float(np.max(np.abs(eigvals))),
        "controllability_rank": int(np.linalg.matrix_rank(ctrb)),
        "state_dimension": int(nx),
        "control_dimension": int(B.shape[1]),
    }


# ---------------------------------------------------------------------------
# Multi-step rollout evaluation
# ---------------------------------------------------------------------------


def split_into_contiguous_segments(
    df: pd.DataFrame,
    state_cols: Sequence[str],
    control_cols: Sequence[str],
    control_lag: int,
    max_gap_factor: float,
) -> list[dict]:
    """Build state/control sequences that contain no filtered-row or time gaps."""
    segments: list[dict] = []
    order_col = detect_order_column(df)

    for episode, group in df.groupby("_episode_global", sort=False):
        group = group.sort_values(order_col).reset_index(drop=True)
        if len(group) < control_lag + 2:
            continue
        transition_ok = _contiguous_mask(group, order_col, max_gap_factor)

        # Split where the transition from row i to i+1 is invalid.
        start = 0
        for i, ok in enumerate(transition_ok):
            if not ok:
                piece = group.iloc[start : i + 1].copy()
                if len(piece) >= control_lag + 2:
                    segments.append(
                        _piece_to_segment(piece, episode, state_cols, control_cols, control_lag)
                    )
                start = i + 1
        piece = group.iloc[start:].copy()
        if len(piece) >= control_lag + 2:
            segments.append(_piece_to_segment(piece, episode, state_cols, control_cols, control_lag))

    return segments


def _piece_to_segment(
    piece: pd.DataFrame,
    episode: str,
    state_cols: Sequence[str],
    control_cols: Sequence[str],
    control_lag: int,
) -> dict:
    states_all = piece[list(state_cols)].to_numpy(dtype=float)
    controls_all = piece[list(control_cols)].to_numpy(dtype=float)

    # First usable transition begins at state index control_lag.
    states = states_all[control_lag:]
    controls = controls_all[: len(states) - 1]
    return {
        "episode": episode,
        "states": states,
        "controls": controls,
        "source_rows": piece["_source_row"].to_numpy(dtype=np.int64)[control_lag:],
    }


def rollout(model: IdentifiedModel, x0: np.ndarray, controls: np.ndarray) -> np.ndarray:
    predicted = np.empty((len(controls) + 1, len(x0)), dtype=float)
    predicted[0] = x0
    for k, uk in enumerate(controls):
        predicted[k + 1] = model.A @ predicted[k] + model.B @ uk + model.c
    return predicted


def evaluate_windowed_rollouts(
    model: IdentifiedModel,
    segments: Sequence[dict],
    state_names: Sequence[str],
    horizon: int,
    window_stride: int,
) -> tuple[pd.DataFrame, dict]:
    if horizon < 1:
        raise ValueError("rollout_horizon must be >= 1.")
    if window_stride < 1:
        raise ValueError("rollout_stride must be >= 1.")

    sq_error_sum = np.zeros((horizon, len(state_names)), dtype=float)
    abs_error_sum = np.zeros((horizon, len(state_names)), dtype=float)
    counts = np.zeros(horizon, dtype=np.int64)

    total_windows = 0
    for segment in segments:
        states = segment["states"]
        controls = segment["controls"]
        if len(states) < 2:
            continue

        max_start = len(states) - 1
        for start in range(0, max_start, window_stride):
            steps = min(horizon, len(controls) - start)
            if steps <= 0:
                continue
            pred = rollout(model, states[start], controls[start : start + steps])
            err = pred[1:] - states[start + 1 : start + steps + 1]
            sq_error_sum[:steps] += err**2
            abs_error_sum[:steps] += np.abs(err)
            counts[:steps] += 1
            total_windows += 1

    rows: list[dict] = []
    for lead in range(horizon):
        row: dict[str, float | int] = {
            "horizon_steps": lead + 1,
            "count": int(counts[lead]),
        }
        for i, name in enumerate(state_names):
            if counts[lead] > 0:
                row[f"{name}__rmse"] = float(np.sqrt(sq_error_sum[lead, i] / counts[lead]))
                row[f"{name}__mae"] = float(abs_error_sum[lead, i] / counts[lead])
            else:
                row[f"{name}__rmse"] = np.nan
                row[f"{name}__mae"] = np.nan
        rows.append(row)

    horizon_df = pd.DataFrame(rows)
    valid_rows = horizon_df[horizon_df["count"] > 0]
    summary: dict[str, object] = {
        "n_segments": int(len(segments)),
        "n_windows": int(total_windows),
        "requested_horizon": int(horizon),
        "maximum_evaluated_horizon": int(valid_rows["horizon_steps"].max()) if len(valid_rows) else 0,
        "final_available_horizon": {},
    }
    if len(valid_rows):
        last = valid_rows.iloc[-1]
        summary["final_available_horizon"] = {
            "horizon_steps": int(last["horizon_steps"]),
            "count": int(last["count"]),
            "per_state": {
                name: {
                    "rmse": float(last[f"{name}__rmse"]),
                    "mae": float(last[f"{name}__mae"]),
                }
                for name in state_names
            },
        }
    return horizon_df, summary


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def matrix_to_list(matrix: np.ndarray) -> list:
    return np.asarray(matrix, dtype=float).tolist()


def save_model_files(
    out_dir: Path,
    model: IdentifiedModel,
    state_names: Sequence[str],
    control_names: Sequence[str],
    dt: float | None,
    diagnostics: dict,
) -> None:
    np.savez(
        out_dir / "nominal_dynamics.npz",
        A_d=model.A,
        B_d=model.B,
        c=model.c,
        Q=model.Q,
        state_names=np.asarray(state_names, dtype=str),
        control_names=np.asarray(control_names, dtype=str),
        dt=np.nan if dt is None else dt,
        ridge=model.ridge,
        regressor_mean=model.regressor_mean,
        regressor_scale=model.regressor_scale,
    )

    payload = {
        "equation": "x[k+1] = A_d x[k] + B_d u[k] + c + w[k], w ~ N(0,Q)",
        "state_names": list(state_names),
        "control_names": list(control_names),
        "sample_time_s": dt,
        "ridge": model.ridge,
        "A_d": matrix_to_list(model.A),
        "B_d": matrix_to_list(model.B),
        "c": matrix_to_list(model.c),
        "Q": matrix_to_list(model.Q),
        "diagnostics": diagnostics,
    }
    with (out_dir / "nominal_dynamics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Human-copyable Python representation.
    with (out_dir / "nominal_dynamics_constants.py").open("w", encoding="utf-8") as f:
        f.write("# Auto-generated by fit_nominal_dynamics.py\n")
        f.write("import numpy as np\n\n")
        f.write(f"STATE_NAMES = {list(state_names)!r}\n")
        f.write(f"CONTROL_NAMES = {list(control_names)!r}\n")
        f.write(f"DT = {dt!r}\n")
        f.write(f"A_D = np.array({model.A.tolist()!r}, dtype=float)\n")
        f.write(f"B_D = np.array({model.B.tolist()!r}, dtype=float)\n")
        f.write(f"C = np.array({model.c.tolist()!r}, dtype=float)\n")
        f.write(f"Q = np.array({model.Q.tolist()!r}, dtype=float)\n")


def save_one_step_predictions(
    path: Path,
    transitions: TransitionSet,
    predictions: np.ndarray,
    state_names: Sequence[str],
) -> None:
    if len(transitions) == 0:
        pd.DataFrame().to_csv(path, index=False)
        return
    data: dict[str, object] = {
        "episode": transitions.episode,
        "source_row": transitions.source_index,
    }
    for i, name in enumerate(state_names):
        data[f"{name}__current"] = transitions.x[:, i]
        data[f"{name}__true_next"] = transitions.y[:, i]
        data[f"{name}__pred_next"] = predictions[:, i]
        data[f"{name}__error"] = predictions[:, i] - transitions.y[:, i]
    pd.DataFrame(data).to_csv(path, index=False)


def plot_one_step_trace(
    path: Path,
    transitions: TransitionSet,
    predictions: np.ndarray,
    state_names: Sequence[str],
    max_points: int,
) -> None:
    if len(transitions) == 0:
        return
    n = min(len(transitions), max_points)
    for i, name in enumerate(state_names):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(np.arange(n), transitions.y[:n, i], label="true next state")
        ax.plot(np.arange(n), predictions[:n, i], label="one-step prediction")
        ax.set_xlabel("test transition index")
        ax.set_ylabel(name)
        ax.set_title(f"One-step prediction: {name}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path / f"one_step_{safe_filename(name)}.png", dpi=160)
        plt.close(fig)


def plot_rollout_horizon(path: Path, horizon_df: pd.DataFrame, state_names: Sequence[str]) -> None:
    valid = horizon_df[horizon_df["count"] > 0]
    if valid.empty:
        return
    for name in state_names:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(valid["horizon_steps"], valid[f"{name}__rmse"])
        ax.set_xlabel("prediction horizon [steps]")
        ax.set_ylabel("RMSE")
        ax.set_title(f"Open-loop rollout RMSE: {name}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(path / f"rollout_horizon_{safe_filename(name)}.png", dpi=160)
        plt.close(fig)


def plot_full_rollout_segments(
    path: Path,
    model: IdentifiedModel,
    segments: Sequence[dict],
    state_names: Sequence[str],
    max_segments: int,
    max_steps: int,
) -> None:
    for segment_index, segment in enumerate(segments[:max_segments]):
        states = segment["states"][: max_steps + 1]
        controls = segment["controls"][: max(0, len(states) - 1)]
        if len(states) < 2:
            continue
        pred = rollout(model, states[0], controls)
        for i, name in enumerate(state_names):
            fig, ax = plt.subplots(figsize=(10, 4.5))
            ax.plot(np.arange(len(states)), states[:, i], label="true")
            ax.plot(np.arange(len(pred)), pred[:, i], label="open-loop rollout")
            ax.set_xlabel("step")
            ax.set_ylabel(name)
            ax.set_title(f"Segment {segment_index} rollout: {name}")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(
                path / f"segment_{segment_index:02d}_{safe_filename(name)}.png",
                dpi=160,
            )
            plt.close(fig)


def safe_filename(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text)


def print_matrix(name: str, value: np.ndarray) -> None:
    print(f"{name} =")
    print(np.array2string(value, precision=8, suppress_small=False))


def print_metric_table(split_name: str, metrics: dict) -> None:
    print(f"\n[{split_name}] one-step metrics, n={metrics['n_samples']:,}")
    for state_name, values in metrics["per_state"].items():
        rmse = values["rmse"]
        mae = values["mae"]
        r2 = values["r2"]
        if rmse is None:
            print(f"  {state_name:40s} no samples")
        else:
            r2_text = "nan" if r2 is None else f"{r2:.6g}"
            print(
                f"  {state_name:40s} RMSE={rmse:.6g} | "
                f"MAE={mae:.6g} | R2={r2_text}"
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit x[k+1] = A_d x[k] + B_d u[k] + c and estimate Q from MuJoCo CSV logs."
    )
    parser.add_argument("--csv", nargs="+", required=True, type=Path, help="One or more dataset CSV files.")
    parser.add_argument("--out-dir", type=Path, default=Path("models/nominal_dynamics"))

    parser.add_argument(
        "--states",
        default="",
        help=(
            "Comma-separated state columns. Default: auto-detect pitch, pitch-rate, "
            "forward position, and forward velocity."
        ),
    )
    parser.add_argument(
        "--controls",
        default="",
        help="Comma-separated control columns. Overrides --control-mode auto-detection.",
    )
    parser.add_argument(
        "--control-mode",
        choices=["auto", "single", "both", "common", "common-diff"],
        default="auto",
    )
    parser.add_argument("--left-control-col", default="")
    parser.add_argument("--right-control-col", default="")
    parser.add_argument("--left-control-sign", type=float, default=1.0)
    parser.add_argument("--right-control-sign", type=float, default=1.0)
    parser.add_argument(
        "--control-lag",
        type=int,
        default=0,
        help="Use u[k-control_lag] for the transition x[k] -> x[k+1].",
    )

    parser.add_argument("--max-abs-pitch-deg", type=float, default=10.0)
    parser.add_argument("--max-abs-yaw-setpoint", type=float, default=0.05)
    parser.add_argument("--keep-saturated", action="store_true")
    parser.add_argument("--keep-fallen", action="store_true")
    parser.add_argument(
        "--query",
        default="",
        help='Optional pandas query for nominal conditions, e.g. "friction == 1.0 and slope_rad == 0".',
    )
    parser.add_argument(
        "--max-gap-factor",
        type=float,
        default=1.5,
        help="Reject time gaps larger than this times the local median sample period.",
    )

    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ridge", type=float, default=1e-8)
    parser.add_argument("--q-eigenvalue-floor", type=float, default=1e-12)

    parser.add_argument("--rollout-horizon", type=int, default=200)
    parser.add_argument(
        "--rollout-stride",
        type=int,
        default=10,
        help="Start a rollout window every N test samples.",
    )
    parser.add_argument("--plot-segments", type=int, default=3)
    parser.add_argument("--plot-max-steps", type=int, default=1000)
    parser.add_argument("--one-step-plot-points", type=int, default=2000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    np.set_printoptions(linewidth=160, precision=8, suppress=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = args.out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    df = load_csvs(args.csv)
    state_cols = comma_list(args.states) if args.states else detect_state_columns(df)
    missing_states = [c for c in state_cols if c not in df.columns]
    if missing_states:
        raise ValueError(f"Missing state columns: {missing_states}")

    df, control_cols = add_control_columns(df, args)
    filtered, filter_counts = apply_nominal_filters(df, state_cols, control_cols, args)
    dt, dt_stats = infer_nominal_dt(filtered)
    splits = split_dataframe(filtered, args.val_ratio, args.test_ratio, args.seed)

    train_t = build_transitions(
        splits.train, state_cols, control_cols, args.control_lag, args.max_gap_factor
    )
    val_t = build_transitions(
        splits.val, state_cols, control_cols, args.control_lag, args.max_gap_factor
    )
    test_t = build_transitions(
        splits.test, state_cols, control_cols, args.control_lag, args.max_gap_factor
    )

    if len(train_t) < max(20, 5 * (len(state_cols) + len(control_cols) + 1)):
        raise ValueError(
            f"Only {len(train_t)} training transitions remain. More nominal data are needed."
        )

    model = fit_affine_ridge(train_t, args.ridge, args.q_eigenvalue_floor)
    diagnostics = system_diagnostics(model.A, model.B)

    predictions = {
        "train": predict_one_step(model, train_t),
        "val": predict_one_step(model, val_t) if len(val_t) else np.empty_like(val_t.y),
        "test": predict_one_step(model, test_t) if len(test_t) else np.empty_like(test_t.y),
    }
    one_step_metrics = {
        "train": regression_metrics(train_t.y, predictions["train"], state_cols),
        "val": regression_metrics(val_t.y, predictions["val"], state_cols),
        "test": regression_metrics(test_t.y, predictions["test"], state_cols),
    }

    rollout_source = splits.test if len(splits.test) >= 2 else splits.val
    rollout_split_name = "test" if len(splits.test) >= 2 else "val"
    segments = split_into_contiguous_segments(
        rollout_source,
        state_cols,
        control_cols,
        args.control_lag,
        args.max_gap_factor,
    )
    horizon_df, rollout_summary = evaluate_windowed_rollouts(
        model,
        segments,
        state_cols,
        args.rollout_horizon,
        args.rollout_stride,
    )
    rollout_summary["evaluation_split"] = rollout_split_name

    save_model_files(
        args.out_dir,
        model,
        state_cols,
        control_cols,
        dt,
        diagnostics,
    )
    save_one_step_predictions(
        args.out_dir / "one_step_test_predictions.csv",
        test_t,
        predictions["test"],
        state_cols,
    )
    horizon_df.to_csv(args.out_dir / "rollout_rmse_by_horizon.csv", index=False)

    plot_one_step_trace(
        plot_dir,
        test_t,
        predictions["test"],
        state_cols,
        args.one_step_plot_points,
    )
    plot_rollout_horizon(plot_dir, horizon_df, state_cols)
    plot_full_rollout_segments(
        plot_dir,
        model,
        segments,
        state_cols,
        args.plot_segments,
        args.plot_max_steps,
    )

    report = {
        "input_csv": [str(path) for path in args.csv],
        "state_names": state_cols,
        "control_names": control_cols,
        "control_mode": args.control_mode,
        "control_lag": args.control_lag,
        "split_parameters": {
            "seed": int(args.seed),
            "val_ratio": float(args.val_ratio),
            "test_ratio": float(args.test_ratio),
        },
        "split_episodes": {
            "train": [str(value) for value in splits.train["_episode_global"].drop_duplicates()],
            "val": [str(value) for value in splits.val["_episode_global"].drop_duplicates()],
            "test": [str(value) for value in splits.test["_episode_global"].drop_duplicates()],
        },
        "filter_counts": filter_counts,
        "split_strategy": splits.strategy,
        "rows": {
            "train": int(len(splits.train)),
            "val": int(len(splits.val)),
            "test": int(len(splits.test)),
        },
        "transitions": {
            "train": int(len(train_t)),
            "val": int(len(val_t)),
            "test": int(len(test_t)),
        },
        "sample_time_s": dt,
        "sample_time_statistics": dt_stats,
        "one_step_metrics": one_step_metrics,
        "rollout_summary": rollout_summary,
        "diagnostics": diagnostics,
    }
    with (args.out_dir / "identification_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== Nominal dynamics identification ===")
    print(f"CSV files           : {len(args.csv)}")
    print(f"State columns       : {state_cols}")
    print(f"Control columns     : {control_cols}")
    print(f"Split strategy      : {splits.strategy}")
    print(
        "Rows train/val/test: "
        f"{len(splits.train):,}/{len(splits.val):,}/{len(splits.test):,}"
    )
    print(
        "Transitions        : "
        f"{len(train_t):,}/{len(val_t):,}/{len(test_t):,}"
    )
    if dt is not None:
        print(f"Nominal dt          : {dt:.9g} s")
    else:
        print("Nominal dt          : unavailable (no time_s column)")

    print()
    print_matrix("A_d", model.A)
    print_matrix("B_d", model.B)
    print_matrix("c", model.c)
    print_matrix("Q", model.Q)

    print(f"\nA spectral radius   : {diagnostics['A_spectral_radius']:.8g}")
    print(
        "Controllability    : "
        f"rank {diagnostics['controllability_rank']}/{diagnostics['state_dimension']}"
    )

    print_metric_table("train", one_step_metrics["train"])
    print_metric_table("val", one_step_metrics["val"])
    print_metric_table("test", one_step_metrics["test"])

    final_rollout = rollout_summary.get("final_available_horizon", {})
    if final_rollout:
        print(
            f"\n[{rollout_split_name}] rollout horizon "
            f"{final_rollout['horizon_steps']} steps, count={final_rollout['count']:,}"
        )
        for name, values in final_rollout["per_state"].items():
            print(
                f"  {name:40s} RMSE={values['rmse']:.6g} | MAE={values['mae']:.6g}"
            )
    else:
        print("\nNo validation/test rollout segment was available.")

    print(f"\nSaved outputs to: {args.out_dir.resolve()}")
    print("  - nominal_dynamics.npz")
    print("  - nominal_dynamics.json")
    print("  - nominal_dynamics_constants.py")
    print("  - identification_report.json")
    print("  - one_step_test_predictions.csv")
    print("  - rollout_rmse_by_horizon.csv")
    print("  - plots/*.png")


if __name__ == "__main__":
    main()
