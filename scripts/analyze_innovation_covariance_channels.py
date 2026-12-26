#!/usr/bin/env python3
"""Channel-wise innovation covariance diagnostics for the corrected affine KF.

This script replays the frozen onset-corrected six-state affine Kalman filter
and records the *full* innovation covariance

    S_k = H P_k^- H^T + R

at every update.  It then separates three questions that cannot be answered by
mean NIS alone:

1. Which measurement channel has normalized innovation energy below/above one?
2. Is S too large because of the propagated prior term H P^- H^T or because R
   is larger than the actual injected/observed measurement noise?
3. After full Cholesky whitening, are the innovations approximately zero-mean,
   unit-covariance, and temporally white?

Measurement order
-----------------
    0: gyro             = omega + b_g + noise
    1: encoder_velocity = v + b_s + noise
    2: vision_position  = s + noise
    3: vision_velocity  = v + noise

Recommended use
---------------
Run on validation first, because changing Q/R after inspecting held-out test
would turn that test set into tuning data.

python3 scripts/analyze_innovation_covariance_channels.py \
  --identification-report \
    models/nominal_dynamics_torque_aligned_v002/identification_report.json \
  --model \
    models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \
  --correction-model \
    models/onset_correction_v002/onset_residual_correction.npz \
  --split validation \
  --out-dir runs/innovation_channels_validation_v002 \
  --warmup-steps 50

Dependencies
------------
    numpy, pandas, matplotlib

The following project scripts must be in the same scripts/ directory:
    replay_affine_kf_torque_v1.py
    evaluate_affine_kf_heldout_test.py
    evaluate_affine_kf_onset_corrected.py
    onset_correction_core.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import replay_affine_kf_torque_v1 as base
    import evaluate_affine_kf_heldout_test as held
    import evaluate_affine_kf_onset_corrected as corrected_eval
    from onset_correction_core import (
        CorrectedAffineKalmanFilter,
        load_correction_model,
        project_psd,
    )
except ImportError as exc:  # pragma: no cover - repository-layout dependent
    raise RuntimeError(
        "Place this script beside replay_affine_kf_torque_v1.py, "
        "evaluate_affine_kf_heldout_test.py, "
        "evaluate_affine_kf_onset_corrected.py, and onset_correction_core.py."
    ) from exc


CHANNELS: tuple[str, ...] = (
    "gyro",
    "encoder_velocity",
    "vision_position",
    "vision_velocity",
)

WINDOWS: tuple[str, ...] = (
    "overall",
    "first_5_ms",
    "remaining_10_50_ms",
    "onset_0_50_ms",
    "recovery_50_100_ms",
    "steady_after_100_ms",
)

MATRIX_TYPES: tuple[str, ...] = (
    "empirical_innovation_covariance",
    "mean_predicted_S",
    "mean_HPH",
    "configured_R",
    "empirical_measurement_noise_covariance",
    "whitened_innovation_covariance",
    "empirical_innovation_correlation",
    "mean_predicted_S_correlation",
    "empirical_measurement_noise_correlation",
    "whitened_innovation_correlation",
)


def comma_list(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Analyze channel-wise innovation covariance of the onset-corrected affine KF."
    )
    p.add_argument("--identification-report", required=True, type=Path)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--correction-model", required=True, type=Path)
    p.add_argument("--csv", nargs="+", type=Path, default=None)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="validation",
        help="Use validation for Q/R diagnosis. Test should remain final evaluation data.",
    )

    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument(
        "--q-mode",
        choices=["auto", "baseline", "onset-baseline", "single", "two-mode"],
        default="auto",
    )
    p.add_argument(
        "--mean-correction",
        choices=["auto", "on", "off"],
        default="auto",
    )

    p.add_argument("--control-column", default="")
    p.add_argument(
        "--control-alignment",
        choices=["auto", "end-row", "start-row"],
        default="auto",
    )
    p.add_argument("--command-columns", default="")
    p.add_argument("--command-change-tolerance", type=float, default=1.0e-12)
    p.add_argument("--onset-end-ms", type=float, default=50.0)
    p.add_argument("--recovery-end-ms", type=float, default=100.0)

    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--allow-unverified-split", action="store_true")

    # These settings reconstruct the same augmented A/H/R used at fit/evaluation.
    p.add_argument("--q-scale", type=float, default=1.0)
    p.add_argument("--q-gyro-bias", type=float, default=None)
    p.add_argument("--q-slip", type=float, default=None)
    p.add_argument("--slip-phi", type=float, default=None)
    p.add_argument("--slip-time-constant", type=float, default=None)
    p.add_argument("--slip-phi-min", type=float, default=-0.999)
    p.add_argument("--slip-phi-max", type=float, default=0.999999)
    p.add_argument("--process-fit-ratio", type=float, default=1.0)
    p.add_argument("--process-fit-seed", type=int, default=0)
    p.add_argument("--dt-tolerance", type=float, default=1.0e-9)

    p.add_argument("--gyro-std", type=float, default=0.010)
    p.add_argument("--encoder-velocity-std", type=float, default=0.000523259)
    p.add_argument("--vision-position-std", type=float, default=0.005)
    p.add_argument("--vision-velocity-std", type=float, default=0.030)

    p.add_argument("--init-pitch-source", choices=["truth", "zero"], default="truth")
    p.add_argument("--init-position-std", type=float, default=0.010)
    p.add_argument("--init-velocity-std", type=float, default=0.050)
    p.add_argument("--init-pitch-std", type=float, default=0.030)
    p.add_argument("--init-pitch-rate-std", type=float, default=0.300)
    p.add_argument("--init-gyro-bias-std", type=float, default=0.050)
    p.add_argument("--init-slip-std", type=float, default=0.050)
    p.add_argument("--covariance-floor", type=float, default=1.0e-12)

    p.add_argument(
        "--max-lag",
        type=int,
        default=20,
        help="Maximum lag, in samples, for whitened-innovation autocorrelation output.",
    )
    p.add_argument(
        "--save-samples",
        action="store_true",
        help="Also save the per-update channel diagnostic table. It can be large.",
    )
    return p.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0.")
    if args.max_lag < 1:
        raise ValueError("--max-lag must be >= 1.")
    if args.onset_end_ms <= 0.0 or args.recovery_end_ms <= args.onset_end_ms:
        raise ValueError("Require 0 < onset-end-ms < recovery-end-ms.")
    if not 0.0 < args.process_fit_ratio <= 1.0:
        raise ValueError("--process-fit-ratio must be in (0,1].")


def covariance_to_correlation(covariance: np.ndarray) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=float)
    std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    denom = np.outer(std, std)
    out = np.zeros_like(covariance)
    np.divide(covariance, denom, out=out, where=denom > 0.0)
    np.fill_diagonal(out, np.where(std > 0.0, 1.0, 0.0))
    return out


def safe_cov(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2-D sample matrix, got {values.shape}")
    if len(values) < 2:
        return np.full((values.shape[1], values.shape[1]), np.nan)
    return np.cov(values, rowvar=False, ddof=1)


def safe_mean_matrix(matrices: np.ndarray) -> np.ndarray:
    matrices = np.asarray(matrices, dtype=float)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError(f"Expected (n,4,4), got {matrices.shape}")
    if len(matrices) == 0:
        return np.full((4, 4), np.nan)
    return np.mean(matrices, axis=0)


def lagged_correlation_by_episode(
    frame: pd.DataFrame,
    column: str,
    lag: int,
) -> tuple[float, int]:
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    for _, group in frame.groupby("episode", sort=False):
        values = group.sort_values("episode_row")[column].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) <= lag:
            continue
        x_parts.append(values[:-lag])
        y_parts.append(values[lag:])
    if not x_parts:
        return float("nan"), 0
    x = np.concatenate(x_parts)
    y = np.concatenate(y_parts)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if len(x) < 3 or np.std(x) <= 1.0e-15 or np.std(y) <= 1.0e-15:
        return float("nan"), int(len(x))
    return float(np.corrcoef(x, y)[0, 1]), int(len(x))


def measurement_truth_prediction(truth: np.ndarray) -> np.ndarray:
    """Return h(x_true) in the fixed measurement order."""
    truth = np.asarray(truth, dtype=float).reshape(6)
    s, v, _theta, omega, gyro_bias, slip = truth
    return np.array(
        [
            omega + gyro_bias,
            v + slip,
            s,
            v,
        ],
        dtype=float,
    )


def resolve_setup_and_frame(
    args: argparse.Namespace,
    correction: Any,
) -> tuple[dict[str, Any], pd.DataFrame]:
    # Reuse the same guarded reconstruction used by the final corrected test evaluator.
    setup = corrected_eval.resolve_setup(args, correction)

    all_df = held.load_identification_csvs(setup["csv_paths"])
    split_key = "val" if args.split == "validation" else args.split
    selected_episodes = setup["split"][split_key]
    frame = all_df[all_df["episode"].isin(selected_episodes)].copy()
    if frame.empty:
        raise ValueError(f"Selected split {args.split!r} contains no rows.")
    sort_columns = (
        ["episode", "control_step"]
        if "control_step" in frame.columns
        else ["episode", "time_s"]
    )
    frame = frame.sort_values(sort_columns).reset_index(drop=True)
    return setup, frame


def resolve_modes(args: argparse.Namespace, correction: Any) -> tuple[str, bool]:
    q_mode = correction.selected_q_mode if args.q_mode == "auto" else args.q_mode
    selected_enable = bool(correction.metadata.get("selected_mean_correction_enabled", True))
    if args.mean_correction == "auto":
        enable_correction = selected_enable
    else:
        enable_correction = args.mean_correction == "on"
    return q_mode, enable_correction


def replay_with_full_innovation_covariance(
    frame: pd.DataFrame,
    augmented: Any,
    correction: Any,
    q_mode: str,
    enable_correction: bool,
    args: argparse.Namespace,
    control_column: str,
    alignment: str,
    command_columns: Sequence[str],
) -> pd.DataFrame:
    initial_covariance = base.initial_covariance(args)
    onset_end_s = args.onset_end_ms / 1000.0
    recovery_end_s = args.recovery_end_ms / 1000.0
    H = np.asarray(augmented.H, dtype=float)
    R = np.asarray(augmented.R, dtype=float)
    rows: list[dict[str, Any]] = []

    for episode, group in frame.groupby("episode", sort=False):
        group = group.reset_index(drop=True)
        phases, elapsed, changed = held.command_phase_labels(
            group,
            command_columns=command_columns,
            command_tolerance=args.command_change_tolerance,
            onset_end_s=onset_end_s,
            recovery_end_s=recovery_end_s,
        )
        first = group.iloc[0]
        estimator = CorrectedAffineKalmanFilter(
            augmented_model=augmented,
            correction_model=correction,
            initial_mean=base.initial_state_from_row(first, args.init_pitch_source),
            initial_covariance=initial_covariance,
            covariance_floor=args.covariance_floor,
            q_mode=q_mode,
            enable_mean_correction=enable_correction,
        )

        for i in range(1, len(group)):
            row = group.iloc[i]
            control = corrected_eval.target_control(group, i, control_column, alignment)
            previous_control = corrected_eval.target_control(
                group, i - 1, control_column, alignment
            )
            if not np.isfinite(previous_control):
                previous_control = control

            measurement = base.measurement_from_row(row)
            truth = base.truth_from_row(row)
            step = estimator.step(
                control=control,
                previous_control=previous_control,
                gate=bool(changed[i]),
                measurement=measurement,
            )

            innovation = np.asarray(step.innovation, dtype=float).reshape(4)
            S = project_psd(step.innovation_covariance, args.covariance_floor)
            HPH = 0.5 * (
                H @ step.predicted_covariance @ H.T
                + (H @ step.predicted_covariance @ H.T).T
            )

            # Full whitening: w = L^{-1} nu, where S = L L^T.
            try:
                chol = np.linalg.cholesky(S)
                whitened = np.linalg.solve(chol, innovation)
            except np.linalg.LinAlgError:
                eigvals, eigvecs = np.linalg.eigh(S)
                eigvals = np.maximum(eigvals, args.covariance_floor)
                inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
                whitened = inv_sqrt @ innovation

            diag_std = np.sqrt(np.maximum(np.diag(S), args.covariance_floor))
            standardized = innovation / diag_std
            measurement_noise = measurement - measurement_truth_prediction(truth)

            out: dict[str, Any] = {
                "episode": str(episode),
                "control_step": int(row["control_step"]) if "control_step" in row.index else i,
                "time_s": float(row["time_s"]),
                "episode_row": int(i),
                "command_phase": str(phases[i]),
                "time_since_command_onset_s": float(elapsed[i]),
                "command_changed": int(changed[i]),
                "control_input": float(control),
                "previous_control_input": float(previous_control),
                "delta_control_input": float(control - previous_control),
                "nis": float(step.nis),
            }

            for a, channel in enumerate(CHANNELS):
                out[f"innovation__{channel}"] = float(innovation[a])
                out[f"standardized_innovation__{channel}"] = float(standardized[a])
                out[f"whitened_innovation__{channel}"] = float(whitened[a])
                out[f"diagonal_nis__{channel}"] = float(standardized[a] ** 2)
                out[f"measurement_noise__{channel}"] = float(measurement_noise[a])
                out[f"S_std__{channel}"] = float(diag_std[a])

            for a, row_channel in enumerate(CHANNELS):
                for b, col_channel in enumerate(CHANNELS):
                    suffix = f"{row_channel}__{col_channel}"
                    out[f"S__{suffix}"] = float(S[a, b])
                    out[f"HPH__{suffix}"] = float(HPH[a, b])
                    out[f"R__{suffix}"] = float(R[a, b])
            rows.append(out)

    return pd.DataFrame(rows)


def window_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "overall": pd.Series(True, index=frame.index),
        "first_5_ms": frame["command_changed"].eq(1),
        "remaining_10_50_ms": (
            frame["command_phase"].eq("onset_0_50_ms")
            & frame["command_changed"].eq(0)
        ),
        "onset_0_50_ms": frame["command_phase"].eq("onset_0_50_ms"),
        "recovery_50_100_ms": frame["command_phase"].eq("recovery_50_100_ms"),
        "steady_after_100_ms": frame["command_phase"].eq("steady_after_100_ms"),
    }


def matrix_stack(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    arrays = np.empty((len(frame), 4, 4), dtype=float)
    for a, row_channel in enumerate(CHANNELS):
        for b, col_channel in enumerate(CHANNELS):
            arrays[:, a, b] = frame[
                f"{prefix}__{row_channel}__{col_channel}"
            ].to_numpy(dtype=float)
    return arrays


def channel_summary_for_window(window: str, frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return [
            {
                "window": window,
                "channel": channel,
                "n_rows": 0,
            }
            for channel in CHANNELS
        ]

    S_mean = safe_mean_matrix(matrix_stack(frame, "S"))
    HPH_mean = safe_mean_matrix(matrix_stack(frame, "HPH"))
    R_mean = safe_mean_matrix(matrix_stack(frame, "R"))
    innovation = frame[
        [f"innovation__{channel}" for channel in CHANNELS]
    ].to_numpy(dtype=float)
    noise = frame[
        [f"measurement_noise__{channel}" for channel in CHANNELS]
    ].to_numpy(dtype=float)
    empirical_innovation_cov = safe_cov(innovation)
    empirical_noise_cov = safe_cov(noise)

    rows: list[dict[str, Any]] = []
    for j, channel in enumerate(CHANNELS):
        nu = innovation[:, j]
        standardized = frame[f"standardized_innovation__{channel}"].to_numpy(dtype=float)
        whitened = frame[f"whitened_innovation__{channel}"].to_numpy(dtype=float)
        diag_nis = standardized**2
        S_var = float(S_mean[j, j])
        HPH_var = float(HPH_mean[j, j])
        R_var = float(R_mean[j, j])
        empirical_var = float(empirical_innovation_cov[j, j])
        empirical_noise_var = float(empirical_noise_cov[j, j])
        lag1, lag1_pairs = lagged_correlation_by_episode(
            frame, f"whitened_innovation__{channel}", lag=1
        )

        rows.append(
            {
                "window": window,
                "channel": channel,
                "n_rows": int(len(frame)),
                "innovation_mean": float(np.mean(nu)),
                "innovation_std": float(np.std(nu, ddof=1)) if len(nu) >= 2 else float("nan"),
                "innovation_rms": float(np.sqrt(np.mean(nu**2))),
                "empirical_innovation_variance": empirical_var,
                "mean_predicted_S_variance": S_var,
                "empirical_over_predicted_S_variance": (
                    empirical_var / S_var if S_var > 0.0 else float("nan")
                ),
                "mean_predicted_S_std": math.sqrt(max(S_var, 0.0)),
                "mean_HPH_variance": HPH_var,
                "configured_R_variance": R_var,
                "configured_R_std": math.sqrt(max(R_var, 0.0)),
                "HPH_fraction_of_S": HPH_var / S_var if S_var > 0.0 else float("nan"),
                "R_fraction_of_S": R_var / S_var if S_var > 0.0 else float("nan"),
                "diagonal_nis_mean": float(np.mean(diag_nis)),
                "diagonal_nis_median": float(np.median(diag_nis)),
                "standardized_innovation_mean": float(np.mean(standardized)),
                "standardized_innovation_std": (
                    float(np.std(standardized, ddof=1))
                    if len(standardized) >= 2
                    else float("nan")
                ),
                "marginal_95_coverage": float(np.mean(np.abs(standardized) <= 1.959963984540054)),
                "whitened_mean": float(np.mean(whitened)),
                "whitened_std": (
                    float(np.std(whitened, ddof=1))
                    if len(whitened) >= 2
                    else float("nan")
                ),
                "whitened_lag1_autocorrelation": lag1,
                "whitened_lag1_pairs": lag1_pairs,
                "measurement_noise_mean": float(np.mean(noise[:, j])),
                "measurement_noise_std": (
                    float(np.std(noise[:, j], ddof=1))
                    if len(noise) >= 2
                    else float("nan")
                ),
                "empirical_measurement_noise_variance": empirical_noise_var,
                "empirical_noise_over_R_variance": (
                    empirical_noise_var / R_var if R_var > 0.0 else float("nan")
                ),
            }
        )
    return rows


def matrix_rows_for_window(window: str, frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    innovation = frame[
        [f"innovation__{channel}" for channel in CHANNELS]
    ].to_numpy(dtype=float)
    whitened = frame[
        [f"whitened_innovation__{channel}" for channel in CHANNELS]
    ].to_numpy(dtype=float)
    noise = frame[
        [f"measurement_noise__{channel}" for channel in CHANNELS]
    ].to_numpy(dtype=float)

    empirical_innovation_cov = safe_cov(innovation)
    mean_S = safe_mean_matrix(matrix_stack(frame, "S"))
    mean_HPH = safe_mean_matrix(matrix_stack(frame, "HPH"))
    configured_R = safe_mean_matrix(matrix_stack(frame, "R"))
    empirical_noise_cov = safe_cov(noise)
    whitened_cov = safe_cov(whitened)

    matrices: dict[str, np.ndarray] = {
        "empirical_innovation_covariance": empirical_innovation_cov,
        "mean_predicted_S": mean_S,
        "mean_HPH": mean_HPH,
        "configured_R": configured_R,
        "empirical_measurement_noise_covariance": empirical_noise_cov,
        "whitened_innovation_covariance": whitened_cov,
        "empirical_innovation_correlation": covariance_to_correlation(
            empirical_innovation_cov
        ),
        "mean_predicted_S_correlation": covariance_to_correlation(mean_S),
        "empirical_measurement_noise_correlation": covariance_to_correlation(
            empirical_noise_cov
        ),
        "whitened_innovation_correlation": covariance_to_correlation(whitened_cov),
    }

    rows: list[dict[str, Any]] = []
    for matrix_type in MATRIX_TYPES:
        matrix = matrices[matrix_type]
        for i, row_channel in enumerate(CHANNELS):
            for j, col_channel in enumerate(CHANNELS):
                rows.append(
                    {
                        "window": window,
                        "matrix_type": matrix_type,
                        "row_channel": row_channel,
                        "col_channel": col_channel,
                        "value": float(matrix[i, j]),
                    }
                )
    return rows


def joint_summary_for_window(window: str, frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"window": window, "n_rows": 0}
    whitened = frame[
        [f"whitened_innovation__{channel}" for channel in CHANNELS]
    ].to_numpy(dtype=float)
    whitened_cov = safe_cov(whitened)
    whitened_corr = covariance_to_correlation(whitened_cov)
    eigvals = np.linalg.eigvalsh(whitened_cov)
    offdiag = whitened_corr - np.diag(np.diag(whitened_corr))
    return {
        "window": window,
        "n_rows": int(len(frame)),
        "nis_mean": float(np.mean(frame["nis"])),
        "nis_median": float(np.median(frame["nis"])),
        "whitened_mean_norm": float(np.linalg.norm(np.mean(whitened, axis=0))),
        "whitened_cov_frobenius_distance_to_I": float(
            np.linalg.norm(whitened_cov - np.eye(4), ord="fro")
        ),
        "whitened_cov_trace": float(np.trace(whitened_cov)),
        "whitened_cov_min_eigenvalue": float(np.min(eigvals)),
        "whitened_cov_max_eigenvalue": float(np.max(eigvals)),
        "whitened_max_abs_offdiag_correlation": float(np.max(np.abs(offdiag))),
    }


def autocorrelation_table(frame: pd.DataFrame, max_lag: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    masks = window_masks(frame)
    for window in WINDOWS:
        subset = frame[masks[window]].copy()
        for channel in CHANNELS:
            column = f"whitened_innovation__{channel}"
            for lag in range(1, max_lag + 1):
                corr, pairs = lagged_correlation_by_episode(subset, column, lag)
                rows.append(
                    {
                        "window": window,
                        "channel": channel,
                        "lag_samples": lag,
                        "correlation": corr,
                        "n_pairs": pairs,
                    }
                )
    return pd.DataFrame(rows)


def build_diagnosis(
    channel_summary: pd.DataFrame,
    joint_summary: pd.DataFrame,
) -> dict[str, Any]:
    steady = channel_summary[
        channel_summary["window"].eq("steady_after_100_ms")
    ].copy()
    findings: list[dict[str, Any]] = []
    for _, row in steady.iterrows():
        channel = str(row["channel"])
        diag_nis = float(row["diagonal_nis_mean"])
        noise_ratio = float(row["empirical_noise_over_R_variance"])
        hph_fraction = float(row["HPH_fraction_of_S"])

        if noise_ratio < 0.80:
            noise_assessment = "configured R is larger than empirical measurement-noise variance"
        elif noise_ratio > 1.20:
            noise_assessment = "configured R is smaller than empirical measurement-noise variance"
        else:
            noise_assessment = "configured R is close to empirical measurement-noise variance"

        if diag_nis < 0.80:
            consistency = "channel innovation energy is below its predicted marginal variance"
        elif diag_nis > 1.20:
            consistency = "channel innovation energy is above its predicted marginal variance"
        else:
            consistency = "channel marginal innovation energy is near expectation"

        likely_source = "mixed/undetermined"
        if diag_nis < 0.80 and noise_ratio < 0.80 and (1.0 - hph_fraction) >= 0.5:
            likely_source = "R-dominated conservative S"
        elif diag_nis < 0.80 and hph_fraction >= 0.5 and 0.80 <= noise_ratio <= 1.20:
            likely_source = "HPH-dominated conservative S"
        elif diag_nis < 0.80 and hph_fraction >= 0.5 and noise_ratio < 0.80:
            likely_source = "both HPH and R may be conservative"

        findings.append(
            {
                "channel": channel,
                "diagonal_nis_mean": diag_nis,
                "empirical_noise_over_R_variance": noise_ratio,
                "HPH_fraction_of_S": hph_fraction,
                "R_fraction_of_S": float(row["R_fraction_of_S"]),
                "innovation_assessment": consistency,
                "measurement_noise_assessment": noise_assessment,
                "indicative_source": likely_source,
            }
        )

    steady_joint_row = joint_summary[
        joint_summary["window"].eq("steady_after_100_ms")
    ]
    steady_joint = (
        steady_joint_row.iloc[0].to_dict() if len(steady_joint_row) else {}
    )
    return {
        "scope": "diagnostic only; do not automatically rescale Q or R from this report",
        "steady_channel_findings": findings,
        "steady_joint_whitening": steady_joint,
        "interpretation_rules": {
            "diagonal_nis_mean": "approximately 1 per channel",
            "empirical_noise_over_R_variance": "approximately 1 when R matches actual sensor noise",
            "whitened_covariance": "approximately I_4 when full S is calibrated",
            "whitened_autocorrelation": "approximately 0 at nonzero lags",
        },
    }


def plot_channel_nis(channel_summary: pd.DataFrame, path: Path) -> None:
    selected_windows = [
        "first_5_ms",
        "onset_0_50_ms",
        "recovery_50_100_ms",
        "steady_after_100_ms",
    ]
    pivot = (
        channel_summary[channel_summary["window"].isin(selected_windows)]
        .pivot(index="channel", columns="window", values="diagonal_nis_mean")
        .reindex(index=CHANNELS, columns=selected_windows)
    )
    ax = pivot.plot(kind="bar", figsize=(11, 5))
    ax.axhline(1.0, linewidth=1.0)
    ax.set_ylabel("Mean diagonal NIS (expected 1)")
    ax.set_xlabel("Measurement channel")
    ax.set_title("Channel-wise normalized innovation energy")
    ax.tick_params(axis="x", rotation=15)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=160)
    plt.close(ax.figure)


def plot_variance_decomposition(channel_summary: pd.DataFrame, path: Path) -> None:
    steady = (
        channel_summary[channel_summary["window"].eq("steady_after_100_ms")]
        .set_index("channel")
        .reindex(CHANNELS)
    )
    table = pd.DataFrame(
        {
            "empirical innovation var": steady["empirical_innovation_variance"],
            "mean HPH var": steady["mean_HPH_variance"],
            "configured R var": steady["configured_R_variance"],
        }
    )
    ax = table.plot(kind="bar", figsize=(11, 5), logy=True)
    ax.set_ylabel("Variance (log scale)")
    ax.set_xlabel("Measurement channel")
    ax.set_title("Steady-state innovation variance and S decomposition")
    ax.tick_params(axis="x", rotation=15)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=160)
    plt.close(ax.figure)


def plot_whitened_covariance(matrix_df: pd.DataFrame, path: Path) -> None:
    selected = matrix_df[
        matrix_df["window"].eq("steady_after_100_ms")
        & matrix_df["matrix_type"].eq("whitened_innovation_covariance")
    ]
    matrix = (
        selected.pivot(index="row_channel", columns="col_channel", values="value")
        .reindex(index=CHANNELS, columns=CHANNELS)
        .to_numpy(dtype=float)
    )
    fig, ax = plt.subplots(figsize=(6.2, 5.3))
    image = ax.imshow(matrix)
    fig.colorbar(image, ax=ax, label="Covariance")
    ax.set_xticks(range(4), CHANNELS, rotation=25, ha="right")
    ax.set_yticks(range(4), CHANNELS)
    ax.set_title("Steady-state covariance of whitened innovations")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def print_console_summary(
    args: argparse.Namespace,
    q_mode: str,
    enable_correction: bool,
    split_episodes: Sequence[Any],
    channel_summary: pd.DataFrame,
    joint_summary: pd.DataFrame,
) -> None:
    steady = (
        channel_summary[channel_summary["window"].eq("steady_after_100_ms")]
        .set_index("channel")
        .reindex(CHANNELS)
    )
    joint = joint_summary[joint_summary["window"].eq("steady_after_100_ms")]

    print("=== Channel-wise innovation covariance analysis ===")
    print(f"split                 : {args.split}")
    print(f"episodes              : {list(split_episodes)}")
    print(f"mean correction       : {enable_correction}")
    print(f"Q mode                : {q_mode}")
    print(f"warmup                : {args.warmup_steps} steps")
    print("\nSteady-state channel summary (expected diagonal NIS ≈ 1):")
    for channel, row in steady.iterrows():
        print(
            f"  {channel:18s} "
            f"diagNIS={row['diagonal_nis_mean']:.4f} | "
            f"Var(nu)/E[Sjj]={row['empirical_over_predicted_S_variance']:.4f} | "
            f"Var(noise)/R={row['empirical_noise_over_R_variance']:.4f} | "
            f"S split HPH/R={row['HPH_fraction_of_S']:.3f}/{row['R_fraction_of_S']:.3f} | "
            f"lag1={row['whitened_lag1_autocorrelation']:.4f}"
        )
    if len(joint):
        row = joint.iloc[0]
        print("\nSteady-state full whitening:")
        print(f"  NIS mean                 : {row['nis_mean']:.6g} (expected 4)")
        print(
            "  ||Cov(w)-I||_F          : "
            f"{row['whitened_cov_frobenius_distance_to_I']:.6g}"
        )
        print(
            "  Cov(w) eigenvalue range : "
            f"[{row['whitened_cov_min_eigenvalue']:.6g}, "
            f"{row['whitened_cov_max_eigenvalue']:.6g}]"
        )
        print(
            "  max |offdiag corr(w)|   : "
            f"{row['whitened_max_abs_offdiag_correlation']:.6g}"
        )


def main() -> None:
    args = parse_args()
    validate_args(args)
    correction_path = args.correction_model.expanduser().resolve()
    correction = load_correction_model(correction_path)
    setup, selected_frame = resolve_setup_and_frame(args, correction)
    q_mode, enable_correction = resolve_modes(args, correction)

    replay = replay_with_full_innovation_covariance(
        frame=selected_frame,
        augmented=setup["augmented"],
        correction=correction,
        q_mode=q_mode,
        enable_correction=enable_correction,
        args=args,
        control_column=setup["control_column"],
        alignment=setup["alignment"],
        command_columns=setup["command_columns"],
    )
    replay = replay[replay["episode_row"] >= args.warmup_steps].copy()
    if replay.empty:
        raise ValueError("No diagnostic rows remain after warmup.")

    masks = window_masks(replay)
    channel_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    joint_rows: list[dict[str, Any]] = []
    for window in WINDOWS:
        subset = replay[masks[window]].copy()
        channel_rows.extend(channel_summary_for_window(window, subset))
        matrix_rows.extend(matrix_rows_for_window(window, subset))
        joint_rows.append(joint_summary_for_window(window, subset))

    channel_df = pd.DataFrame(channel_rows)
    matrix_df = pd.DataFrame(matrix_rows)
    joint_df = pd.DataFrame(joint_rows)
    autocorr_df = autocorrelation_table(replay, args.max_lag)
    diagnosis = build_diagnosis(channel_df, joint_df)

    split_key = "val" if args.split == "validation" else args.split
    metadata = {
        "analysis": "channel-wise innovation covariance and whitening",
        "split": args.split,
        "split_source": setup["split_source"],
        "episode_ids": setup["split"][split_key],
        "mean_correction_enabled": bool(enable_correction),
        "q_mode": q_mode,
        "control_column": setup["control_column"],
        "control_alignment": setup["alignment"],
        "command_columns": setup["command_columns"],
        "warmup_steps": int(args.warmup_steps),
        "warmup_s": float(args.warmup_steps * setup["augmented"].dt),
        "measurement_channels": list(CHANNELS),
        "configured_R": np.asarray(setup["augmented"].R, dtype=float).tolist(),
        "rows_after_warmup": int(len(replay)),
        "warning": (
            "Use validation for tuning. If this report is generated on test, "
            "do not tune Q/R from it without collecting a new final test set."
        ),
    }

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    channel_path = out_dir / "innovation_channel_summary.csv"
    matrix_path = out_dir / "innovation_covariance_matrices.csv"
    joint_path = out_dir / "innovation_whitening_summary.csv"
    autocorr_path = out_dir / "whitened_innovation_autocorrelation.csv"
    diagnosis_path = out_dir / "innovation_diagnosis.json"
    metadata_path = out_dir / "analysis_metadata.json"

    channel_df.to_csv(channel_path, index=False)
    matrix_df.to_csv(matrix_path, index=False)
    joint_df.to_csv(joint_path, index=False)
    autocorr_df.to_csv(autocorr_path, index=False)
    diagnosis_path.write_text(
        json.dumps(diagnosis, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.save_samples:
        replay.to_csv(out_dir / "innovation_channel_samples.csv", index=False)

    plot_channel_nis(channel_df, out_dir / "channel_diagonal_nis.png")
    plot_variance_decomposition(
        channel_df, out_dir / "steady_innovation_variance_decomposition.png"
    )
    plot_whitened_covariance(
        matrix_df, out_dir / "steady_whitened_innovation_covariance.png"
    )

    print_console_summary(
        args=args,
        q_mode=q_mode,
        enable_correction=enable_correction,
        split_episodes=setup["split"][split_key],
        channel_summary=channel_df,
        joint_summary=joint_df,
    )
    print("\nSaved:")
    for path in (
        channel_path,
        matrix_path,
        joint_path,
        autocorr_path,
        diagnosis_path,
        metadata_path,
        out_dir / "channel_diagonal_nis.png",
        out_dir / "steady_innovation_variance_decomposition.png",
        out_dir / "steady_whitened_innovation_covariance.png",
    ):
        print(f"  - {path}")
    if args.save_samples:
        print(f"  - {out_dir / 'innovation_channel_samples.csv'}")


if __name__ == "__main__":
    main()
