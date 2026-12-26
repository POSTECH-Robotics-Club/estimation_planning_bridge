#!/usr/bin/env python3
"""Validation-only selective-Q calibration for the onset-corrected affine KF.

Why this script exists
----------------------
The channel-wise innovation analysis can show a situation such as:

    Var(measurement noise) / R ~= 1
    but Var(innovation) / predicted S << 1

for only selected channels.  In that case R is already calibrated, while the
predicted state-uncertainty contribution H P^- H^T is too large in those
measurement directions.  A global Q rescale is undesirable because channels
that are already calibrated (e.g. vision) can be damaged.

This script therefore tunes only two process-noise directions on VALIDATION:

  * slip_error_m_s        -> primarily affects encoder z_e = v + b_s + noise
  * pitch_rate_rad_s      -> primarily affects gyro   z_g = omega + b_g + noise

The candidate covariance is generated with a congruence transform

    Q_candidate = D Q_baseline D

where

    D = diag(1, 1, 1, sqrt(alpha_omega), 1, sqrt(alpha_slip)).

This preserves positive semidefiniteness while scaling the selected variances
and their existing cross-covariances consistently.

IMPORTANT
---------
* Uses VALIDATION episodes only for calibration/model selection.
* Does NOT touch R.
* Keeps the already-fitted gated delta-u mean correction enabled.
* The final TEST set must not be used by this script.
* Selection is consistency-constrained: NIS is not optimized at the expense
  of NEES or steady-state RMSE.

Typical usage
-------------
python3 scripts/calibrate_selective_q_validation.py \
  --identification-report \
    models/nominal_dynamics_torque_aligned_v002/identification_report.json \
  --model \
    models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \
  --correction-model \
    models/onset_correction_v002/onset_residual_correction.npz \
  --out-dir \
    models/selective_q_calibration_v001 \
  --warmup-steps 50

Dependencies in scripts/
------------------------
replay_affine_kf_torque_v1.py
evaluate_affine_kf_heldout_test.py
evaluate_affine_kf_onset_corrected.py
onset_correction_core.py
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

try:
    import replay_affine_kf_torque_v1 as base
    import evaluate_affine_kf_heldout_test as held
    import evaluate_affine_kf_onset_corrected as corrected_eval
    from onset_correction_core import (
        CANONICAL_STATE_NAMES,
        CorrectedAffineKalmanFilter,
        load_correction_model,
        save_correction_model,
    )
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "Place this script beside replay_affine_kf_torque_v1.py, "
        "evaluate_affine_kf_heldout_test.py, "
        "evaluate_affine_kf_onset_corrected.py, and onset_correction_core.py."
    ) from exc


CHANNELS = (
    "gyro",
    "encoder_velocity",
    "vision_position",
    "vision_velocity",
)


def parse_float_list(text: str) -> list[float]:
    values: list[float] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if not np.isfinite(value) or value <= 0.0:
            raise argparse.ArgumentTypeError("All scale values must be finite and > 0.")
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("At least one positive scale is required.")
    return values


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Validation-only selective Q calibration for slip and pitch-rate directions."
    )
    p.add_argument("--identification-report", required=True, type=Path)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--correction-model", required=True, type=Path)
    p.add_argument("--csv", nargs="+", type=Path, default=None)
    p.add_argument("--out-dir", required=True, type=Path)

    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument(
        "--slip-scales",
        type=parse_float_list,
        default=parse_float_list("1,0.3,0.1,0.03,0.01"),
        help="Multipliers applied to slip process variance Q[5,5].",
    )
    p.add_argument(
        "--pitch-rate-scales",
        type=parse_float_list,
        default=parse_float_list("1,0.5,0.25,0.1"),
        help="Multipliers applied to pitch-rate process variance Q[3,3].",
    )

    # Selection guards.  The default bounds are deliberately conservative.
    p.add_argument("--steady-rmse-tolerance", type=float, default=0.05)
    p.add_argument("--steady-nees-min", type=float, default=5.0)
    p.add_argument("--steady-nees-max", type=float, default=7.0)
    p.add_argument("--first5-nees-min", type=float, default=4.0)
    p.add_argument("--first5-nees-max", type=float, default=8.0)
    p.add_argument("--vision-diag-nis-min", type=float, default=0.80)
    p.add_argument("--vision-diag-nis-max", type=float, default=1.20)

    # Same reconstruction settings as the frozen evaluator.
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
    return p.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")
    if args.steady_rmse_tolerance < 0.0:
        raise ValueError("--steady-rmse-tolerance must be >= 0")
    if args.steady_nees_min >= args.steady_nees_max:
        raise ValueError("Require steady-nees-min < steady-nees-max")
    if args.first5_nees_min >= args.first5_nees_max:
        raise ValueError("Require first5-nees-min < first5-nees-max")
    if args.vision_diag_nis_min >= args.vision_diag_nis_max:
        raise ValueError("Require vision-diag-nis-min < vision-diag-nis-max")


def build_candidate_q(Q_baseline: np.ndarray, slip_scale: float, pitch_rate_scale: float) -> np.ndarray:
    """Congruence-scale selected Q directions while preserving PSD."""
    Q = np.asarray(Q_baseline, dtype=float)
    if Q.shape != (6, 6):
        raise ValueError(f"Expected 6x6 Q, got {Q.shape}")
    D = np.eye(6, dtype=float)
    D[3, 3] = math.sqrt(float(pitch_rate_scale))
    D[5, 5] = math.sqrt(float(slip_scale))
    out = D @ Q @ D
    return 0.5 * (out + out.T)


def lag1_by_episode(frame: pd.DataFrame, column: str) -> float:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for _, group in frame.groupby("episode", sort=False):
        values = group.sort_values("episode_row")[column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        values = values[finite]
        if len(values) < 3:
            continue
        xs.append(values[:-1])
        ys.append(values[1:])
    if not xs:
        return float("nan")
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    if len(x) < 3 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def replay_validation(
    frame: pd.DataFrame,
    augmented: Any,
    correction: Any,
    args: argparse.Namespace,
    control_column: str,
    alignment: str,
    command_columns: Sequence[str],
) -> pd.DataFrame:
    """Replay validation and retain the covariance terms needed for diagnosis."""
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
            q_mode="baseline",
            enable_mean_correction=True,
        )

        for i in range(1, len(group)):
            row = group.iloc[i]
            control = corrected_eval.target_control(group, i, control_column, alignment)
            previous_control = corrected_eval.target_control(group, i - 1, control_column, alignment)
            if not np.isfinite(previous_control):
                previous_control = control

            truth = base.truth_from_row(row)
            step = estimator.step(
                control=control,
                previous_control=previous_control,
                gate=bool(changed[i]),
                measurement=base.measurement_from_row(row),
            )

            post_error = base.state_error(step.posterior_mean, truth)
            nees = base.safe_nees(post_error, step.posterior_covariance)
            Pp = np.asarray(step.predicted_covariance, dtype=float)
            S = np.asarray(step.innovation_covariance, dtype=float)
            nu = np.asarray(step.innovation, dtype=float)
            diagS = np.maximum(np.diag(S), args.covariance_floor)
            diag_nis = np.square(nu) / diagS

            try:
                L = np.linalg.cholesky(S)
                white = np.linalg.solve(L, nu)
            except np.linalg.LinAlgError:
                vals, vecs = np.linalg.eigh(0.5 * (S + S.T))
                vals = np.maximum(vals, args.covariance_floor)
                invsqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
                white = invsqrt @ nu

            # HPH decompositions for the two problematic measurement directions.
            # gyro h = [0,0,0,1,1,0]
            gyro_rate = float(Pp[3, 3])
            gyro_bias = float(Pp[4, 4])
            gyro_cross = float(2.0 * Pp[3, 4])
            gyro_hph = gyro_rate + gyro_bias + gyro_cross
            # encoder h = [0,1,0,0,0,1]
            enc_vel = float(Pp[1, 1])
            enc_slip = float(Pp[5, 5])
            enc_cross = float(2.0 * Pp[1, 5])
            enc_hph = enc_vel + enc_slip + enc_cross

            out: dict[str, Any] = {
                "episode": str(episode),
                "episode_row": int(i),
                "control_step": int(row["control_step"]) if "control_step" in row.index else int(i),
                "command_changed": int(changed[i]),
                "command_phase": str(phases[i]),
                "time_since_command_onset_s": float(elapsed[i]),
                "nis": float(step.nis),
                "nees": float(nees),
                "gyro_hph_pitch_rate": gyro_rate,
                "gyro_hph_gyro_bias": gyro_bias,
                "gyro_hph_cross_2P": gyro_cross,
                "gyro_hph_total": gyro_hph,
                "encoder_hph_velocity": enc_vel,
                "encoder_hph_slip": enc_slip,
                "encoder_hph_cross_2P": enc_cross,
                "encoder_hph_total": enc_hph,
            }
            for j, state in enumerate(CANONICAL_STATE_NAMES):
                out[f"error__{state}"] = float(post_error[j])
            for j, channel in enumerate(CHANNELS):
                out[f"diag_nis__{channel}"] = float(diag_nis[j])
                out[f"white__{channel}"] = float(white[j])
                out[f"S__{channel}"] = float(diagS[j])
                out[f"R__{channel}"] = float(R[j, j])
            rows.append(out)

    return pd.DataFrame(rows)


def rms(frame: pd.DataFrame, state: str) -> float:
    x = frame[f"error__{state}"].to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def mean_or_nan(frame: pd.DataFrame, column: str) -> float:
    x = frame[column].to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else float("nan")


def summarize_candidate(replay: pd.DataFrame, warmup_steps: int) -> dict[str, Any]:
    eval_df = replay[replay["episode_row"] >= warmup_steps].copy()
    if eval_df.empty:
        raise ValueError("No validation rows remain after warmup.")
    steady = eval_df[eval_df["command_phase"].eq("steady_after_100_ms")].copy()
    first5 = eval_df[eval_df["command_changed"].eq(1)].copy()
    if steady.empty:
        raise ValueError("No steady_after_100_ms rows available in validation split.")
    if first5.empty:
        raise ValueError("No first-5-ms command-change rows available in validation split.")

    out: dict[str, Any] = {
        "steady_rows": int(len(steady)),
        "first5_rows": int(len(first5)),
        "steady_nis_mean": mean_or_nan(steady, "nis"),
        "steady_nees_mean": mean_or_nan(steady, "nees"),
        "first5_nis_mean": mean_or_nan(first5, "nis"),
        "first5_nees_mean": mean_or_nan(first5, "nees"),
    }
    for state in CANONICAL_STATE_NAMES:
        out[f"steady_rmse__{state}"] = rms(steady, state)
        out[f"first5_rmse__{state}"] = rms(first5, state)
    for channel in CHANNELS:
        out[f"steady_diag_nis__{channel}"] = mean_or_nan(steady, f"diag_nis__{channel}")
        out[f"steady_lag1__{channel}"] = lag1_by_episode(steady, f"white__{channel}")
        out[f"first5_diag_nis__{channel}"] = mean_or_nan(first5, f"diag_nis__{channel}")
    return out


def decomposition_table(replay: pd.DataFrame, warmup_steps: int) -> pd.DataFrame:
    steady = replay[
        (replay["episode_row"] >= warmup_steps)
        & replay["command_phase"].eq("steady_after_100_ms")
    ].copy()
    rows: list[dict[str, Any]] = []
    specs = {
        "gyro": [
            ("pitch_rate_variance", "gyro_hph_pitch_rate"),
            ("gyro_bias_variance", "gyro_hph_gyro_bias"),
            ("2_cross_covariance", "gyro_hph_cross_2P"),
        ],
        "encoder_velocity": [
            ("velocity_variance", "encoder_hph_velocity"),
            ("slip_variance", "encoder_hph_slip"),
            ("2_cross_covariance", "encoder_hph_cross_2P"),
        ],
    }
    totals = {
        "gyro": "gyro_hph_total",
        "encoder_velocity": "encoder_hph_total",
    }
    for channel, terms in specs.items():
        total = mean_or_nan(steady, totals[channel])
        for term_name, column in terms:
            value = mean_or_nan(steady, column)
            rows.append(
                {
                    "channel": channel,
                    "term": term_name,
                    "mean_variance_contribution": value,
                    "fraction_of_mean_HPH": value / total if np.isfinite(total) and abs(total) > 0 else np.nan,
                    "mean_HPH_total": total,
                }
            )
    return pd.DataFrame(rows)


def add_selection_columns(table: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    table = table.copy()
    baseline = table[
        np.isclose(table["slip_scale"], 1.0)
        & np.isclose(table["pitch_rate_scale"], 1.0)
    ]
    if len(baseline) != 1:
        raise ValueError("Grid must include exactly one baseline candidate (1.0, 1.0).")
    b = baseline.iloc[0]

    ratios: list[float] = []
    for _, row in table.iterrows():
        state_ratios = []
        for state in CANONICAL_STATE_NAMES:
            denom = float(b[f"steady_rmse__{state}"])
            numer = float(row[f"steady_rmse__{state}"])
            if denom > 0.0 and np.isfinite(denom) and np.isfinite(numer):
                state_ratios.append(numer / denom)
        ratios.append(max(state_ratios) if state_ratios else float("inf"))
    table["steady_max_rmse_ratio_vs_baseline"] = ratios

    vision_ok = (
        table["steady_diag_nis__vision_position"].between(
            args.vision_diag_nis_min, args.vision_diag_nis_max
        )
        & table["steady_diag_nis__vision_velocity"].between(
            args.vision_diag_nis_min, args.vision_diag_nis_max
        )
    )
    nees_ok = table["steady_nees_mean"].between(args.steady_nees_min, args.steady_nees_max)
    first5_nees_ok = table["first5_nees_mean"].between(args.first5_nees_min, args.first5_nees_max)
    rmse_ok = table["steady_max_rmse_ratio_vs_baseline"] <= (1.0 + args.steady_rmse_tolerance)
    table["vision_feasible"] = vision_ok
    table["steady_nees_feasible"] = nees_ok
    table["first5_nees_feasible"] = first5_nees_ok
    table["steady_rmse_feasible"] = rmse_ok
    table["feasible"] = vision_ok & nees_ok & first5_nees_ok & rmse_ok

    eps = 1e-12
    # Primary target: the two under-energetic channels should approach unit marginal NIS.
    # Secondary target: full NIS should approach 4 while temporal anticorrelation decreases.
    table["objective"] = (
        np.abs(np.log(np.maximum(table["steady_diag_nis__encoder_velocity"], eps)))
        + np.abs(np.log(np.maximum(table["steady_diag_nis__gyro"], eps)))
        + 0.50 * np.abs(np.log(np.maximum(table["steady_nis_mean"], eps) / 4.0))
        + 0.15 * np.abs(table["steady_lag1__encoder_velocity"])
        + 0.15 * np.abs(table["steady_lag1__gyro"])
    )
    # Infeasible rows are never preferred over feasible rows.
    table["selection_score"] = table["objective"] + np.where(table["feasible"], 0.0, 1.0e6)
    return table


def pretty_print_decomposition(decomp: pd.DataFrame) -> None:
    print("\nBaseline steady HPH decomposition:")
    for channel in ("gyro", "encoder_velocity"):
        part = decomp[decomp["channel"].eq(channel)]
        total = float(part["mean_HPH_total"].iloc[0]) if len(part) else float("nan")
        print(f"  {channel}: mean HPH={total:.6g}")
        for _, row in part.iterrows():
            print(
                f"    {str(row['term']):24s} "
                f"value={float(row['mean_variance_contribution']):.6g} "
                f"fraction={float(row['fraction_of_mean_HPH']): .3f}"
            )


def pretty_print_grid(table: pd.DataFrame, selected_index: int) -> None:
    cols = [
        "slip_scale",
        "pitch_rate_scale",
        "steady_diag_nis__encoder_velocity",
        "steady_diag_nis__gyro",
        "steady_nis_mean",
        "steady_nees_mean",
        "first5_nees_mean",
        "steady_max_rmse_ratio_vs_baseline",
        "steady_lag1__encoder_velocity",
        "steady_lag1__gyro",
        "feasible",
        "objective",
    ]
    view = table.sort_values(["selection_score", "objective"]).head(12)[cols].copy()
    print("\nTop validation candidates:")
    print(view.round(4).to_string(index=False))
    s = table.loc[selected_index]
    print("\nSelected validation candidate:")
    print(f"  slip Q scale       : {s['slip_scale']:.6g}")
    print(f"  pitch-rate Q scale : {s['pitch_rate_scale']:.6g}")
    print(f"  encoder diag NIS   : {s['steady_diag_nis__encoder_velocity']:.6g}")
    print(f"  gyro diag NIS      : {s['steady_diag_nis__gyro']:.6g}")
    print(f"  steady full NIS    : {s['steady_nis_mean']:.6g}")
    print(f"  steady NEES        : {s['steady_nees_mean']:.6g}")
    print(f"  first-5-ms NEES    : {s['first5_nees_mean']:.6g}")
    print(f"  max steady RMSE ratio vs baseline: {s['steady_max_rmse_ratio_vs_baseline']:.6g}")
    print(f"  feasible           : {bool(s['feasible'])}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    correction_path = args.correction_model.expanduser().resolve()
    correction = load_correction_model(correction_path)
    setup = corrected_eval.resolve_setup(args, correction)

    all_df = held.load_identification_csvs(setup["csv_paths"])
    validation_episodes = setup["split"]["val"]
    validation_df = all_df[all_df["episode"].isin(validation_episodes)].copy()
    if validation_df.empty:
        raise ValueError("Validation split contains no rows.")
    sort_cols = ["episode", "control_step"] if "control_step" in validation_df.columns else ["episode", "time_s"]
    validation_df = validation_df.sort_values(sort_cols).reset_index(drop=True)

    # Guard against silently calibrating a model with correction disabled.
    selected_enable = bool(correction.metadata.get("selected_mean_correction_enabled", True))
    if not selected_enable:
        raise ValueError(
            "Correction archive says selected_mean_correction_enabled=False. "
            "Selective-Q calibration here assumes the gated delta-u mean correction is enabled."
        )

    baseline_Q = np.asarray(correction.Q_baseline, dtype=float)
    grid_rows: list[dict[str, Any]] = []
    baseline_replay: pd.DataFrame | None = None
    replays: dict[tuple[float, float], pd.DataFrame] = {}

    slip_scales = sorted(set(float(x) for x in args.slip_scales), reverse=True)
    pitch_scales = sorted(set(float(x) for x in args.pitch_rate_scales), reverse=True)
    if not any(np.isclose(x, 1.0) for x in slip_scales):
        slip_scales.append(1.0)
    if not any(np.isclose(x, 1.0) for x in pitch_scales):
        pitch_scales.append(1.0)

    print("=== Validation-only selective-Q calibration ===")
    print(f"validation episodes : {validation_episodes}")
    print(f"grid size           : {len(slip_scales)} x {len(pitch_scales)} = {len(slip_scales)*len(pitch_scales)}")
    print("R                    : frozen (not changed)")
    print("mean correction      : gated delta-u correction ON")

    for slip_scale in slip_scales:
        for pitch_scale in pitch_scales:
            Q_candidate = build_candidate_q(baseline_Q, slip_scale, pitch_scale)
            candidate = replace(
                correction,
                Q_baseline=Q_candidate,
                selected_q_mode="baseline",
            )
            replay = replay_validation(
                frame=validation_df,
                augmented=setup["augmented"],
                correction=candidate,
                args=args,
                control_column=setup["control_column"],
                alignment=setup["alignment"],
                command_columns=setup["command_columns"],
            )
            metrics = summarize_candidate(replay, args.warmup_steps)
            metrics.update(
                {
                    "slip_scale": float(slip_scale),
                    "pitch_rate_scale": float(pitch_scale),
                    "Q_pitch_rate_var": float(Q_candidate[3, 3]),
                    "Q_slip_var": float(Q_candidate[5, 5]),
                }
            )
            grid_rows.append(metrics)
            replays[(float(slip_scale), float(pitch_scale))] = replay
            if np.isclose(slip_scale, 1.0) and np.isclose(pitch_scale, 1.0):
                baseline_replay = replay

    grid = pd.DataFrame(grid_rows)
    grid = add_selection_columns(grid, args)
    feasible = grid[grid["feasible"]]
    if len(feasible):
        selected_index = int(feasible["objective"].idxmin())
        selection_reason = "lowest objective among candidates satisfying all validation constraints"
    else:
        # Safety fallback: no tuning is selected when constraints cannot be met.
        baseline_idx = grid[
            np.isclose(grid["slip_scale"], 1.0)
            & np.isclose(grid["pitch_rate_scale"], 1.0)
        ].index
        selected_index = int(baseline_idx[0])
        selection_reason = "no tuned candidate satisfied all constraints; fallback to baseline Q"

    if baseline_replay is None:
        raise RuntimeError("Internal error: baseline replay not generated.")
    decomp = decomposition_table(baseline_replay, args.warmup_steps)
    pretty_print_decomposition(decomp)
    pretty_print_grid(grid, selected_index)

    selected = grid.loc[selected_index]
    selected_key = (float(selected["slip_scale"]), float(selected["pitch_rate_scale"]))
    selected_replay = replays[selected_key]
    selected_Q = build_candidate_q(
        baseline_Q,
        slip_scale=float(selected["slip_scale"]),
        pitch_rate_scale=float(selected["pitch_rate_scale"]),
    )

    metadata = dict(correction.metadata)
    metadata.update(
        {
            "selective_q_calibration": {
                "source_split": "validation",
                "validation_episode_ids": [str(x) for x in validation_episodes],
                "test_used_for_calibration": False,
                "selected_slip_scale": float(selected["slip_scale"]),
                "selected_pitch_rate_scale": float(selected["pitch_rate_scale"]),
                "selection_reason": selection_reason,
                "R_modified": False,
                "mean_correction_enabled": True,
                "steady_rmse_tolerance": float(args.steady_rmse_tolerance),
                "steady_nees_bounds": [float(args.steady_nees_min), float(args.steady_nees_max)],
                "first5_nees_bounds": [float(args.first5_nees_min), float(args.first5_nees_max)],
                "vision_diag_nis_bounds": [float(args.vision_diag_nis_min), float(args.vision_diag_nis_max)],
            }
        }
    )
    calibrated_model = replace(
        correction,
        Q_baseline=selected_Q,
        selected_q_mode="baseline",
        metadata=metadata,
    )

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_path = out_dir / "selective_q_grid_results.csv"
    decomp_path = out_dir / "baseline_hph_state_decomposition.csv"
    model_path = out_dir / "onset_residual_correction_selective_q.npz"
    report_path = out_dir / "selective_q_calibration_report.json"
    selected_replay_path = out_dir / "selected_validation_replay.csv"

    grid.sort_values(["selection_score", "objective"]).to_csv(grid_path, index=False)
    decomp.to_csv(decomp_path, index=False)
    save_correction_model(model_path, calibrated_model)
    selected_replay.to_csv(selected_replay_path, index=False)

    report = {
        "scope": "validation-only selective-Q calibration",
        "split_source": setup["split_source"],
        "validation_episode_ids": [str(x) for x in validation_episodes],
        "test_episode_ids_not_used": [str(x) for x in setup["split"]["test"]],
        "R_modified": False,
        "mean_correction_enabled": True,
        "baseline_Q_diagonal": np.diag(baseline_Q).tolist(),
        "selected_Q_diagonal": np.diag(selected_Q).tolist(),
        "selected": {
            "slip_scale": float(selected["slip_scale"]),
            "pitch_rate_scale": float(selected["pitch_rate_scale"]),
            "feasible": bool(selected["feasible"]),
            "selection_reason": selection_reason,
            "steady_diag_nis_encoder_velocity": float(selected["steady_diag_nis__encoder_velocity"]),
            "steady_diag_nis_gyro": float(selected["steady_diag_nis__gyro"]),
            "steady_diag_nis_vision_position": float(selected["steady_diag_nis__vision_position"]),
            "steady_diag_nis_vision_velocity": float(selected["steady_diag_nis__vision_velocity"]),
            "steady_nis_mean": float(selected["steady_nis_mean"]),
            "steady_nees_mean": float(selected["steady_nees_mean"]),
            "first5_nees_mean": float(selected["first5_nees_mean"]),
            "steady_max_rmse_ratio_vs_baseline": float(selected["steady_max_rmse_ratio_vs_baseline"]),
            "objective": float(selected["objective"]),
        },
        "files": {
            "grid_results": str(grid_path),
            "baseline_hph_decomposition": str(decomp_path),
            "calibrated_correction_model": str(model_path),
            "selected_validation_replay": str(selected_replay_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSelection reason: {selection_reason}")
    print("\nSaved:")
    for path in (grid_path, decomp_path, model_path, report_path, selected_replay_path):
        print(f"  - {path}")


if __name__ == "__main__":
    main()
