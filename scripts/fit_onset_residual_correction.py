#!/usr/bin/env python3
"""Fit and validate a gated delta-u correction for the six-state affine KF.

This script implements the leakage-safe workflow:

1. Load the exact train/validation/test episode split used for nominal dynamics.
2. Keep the held-out TEST episodes completely untouched.
3. On TRAIN episodes, compute ground-truth one-step process residuals.
4. Fit a low-dimensional command-onset correction

       correction[k] = gate[k] * (D * delta_u[k] + intercept)

   for [s, v, pitch, pitch_rate, slip].
5. Re-estimate Q from corrected TRAIN residuals.
6. Compare on VALIDATION episodes only:

       M0: baseline affine KF + baseline Q
       M1: onset correction + baseline Q everywhere
       M2: onset correction + Q_onset only at command onset, baseline Q otherwise

   Optional diagnostic candidates can also compare re-estimated single/two-mode
   Q, but they are disabled by default because they can make the steady-state
   filter overconfident.

7. Save the correction coefficients, all Q candidates, and the validation-based
   selected Q mode.  The separate held-out evaluator should be run only after
   model selection is finished.

Typical command
---------------
python3 scripts/fit_onset_residual_correction.py \
  --identification-report \
    models/nominal_dynamics_torque_aligned_v002/identification_report.json \
  --model \
    models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \
  --out-dir models/onset_correction_v001 \
  --control-column actuator_torque_sum_nm \
  --control-alignment end-row \
  --command-columns speed_setpoint_m_s \
  --validation-warmup-steps 50
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

try:
    import replay_affine_kf_torque_v1 as base
    import evaluate_affine_kf_heldout_test as held
    from onset_correction_core import (
        CANONICAL_STATE_NAMES,
        CorrectedAffineKalmanFilter,
        OnsetCorrectionModel,
        covariance_from_residuals,
        fit_scalar_feature_ridge,
        project_psd,
        safe_quadratic_form,
        save_correction_model,
        wrap_to_pi,
    )
except ImportError as exc:  # pragma: no cover - repository layout dependent
    raise RuntimeError(
        "Place this file, onset_correction_core.py, "
        "evaluate_affine_kf_heldout_test.py, and replay_affine_kf_torque_v1.py "
        "in the same scripts/ directory."
    ) from exc


DEFAULT_CANDIDATES = (
    ("M0_baseline", False, "baseline"),
    ("M1_corrected_baselineQ", True, "baseline"),
    ("M2_corrected_onsetQ_baselineNormalQ", True, "onset-baseline"),
)

OPTIONAL_REESTIMATED_Q_CANDIDATES = (
    ("M3_corrected_singleQ", True, "single"),
    ("M4_corrected_twoModeQ", True, "two-mode"),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fit a gated delta-u onset residual correction using train/validation only."
    )
    p.add_argument("--identification-report", required=True, type=Path)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--csv", nargs="+", type=Path, default=None)
    p.add_argument("--out-dir", required=True, type=Path)

    p.add_argument("--control-column", default="actuator_torque_sum_nm")
    p.add_argument(
        "--control-alignment",
        choices=["auto", "end-row", "start-row"],
        default="end-row",
    )
    p.add_argument("--command-columns", default="speed_setpoint_m_s")
    p.add_argument("--command-change-tolerance", type=float, default=1.0e-12)
    p.add_argument("--onset-end-ms", type=float, default=50.0)
    p.add_argument("--recovery-end-ms", type=float, default=100.0)

    # Split reconstruction for legacy reports.
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--allow-unverified-split", action="store_true")

    # Baseline augmented-process settings.  These mirror the held-out evaluator.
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

    # Measurement and initialization settings for validation replay.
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
    p.add_argument("--validation-warmup-steps", type=int, default=50)

    # Low-dimensional residual correction.
    p.add_argument(
        "--ridge",
        type=float,
        default=1.0e-4,
        help="Ridge penalty on the normalized delta-u slope.",
    )
    p.add_argument(
        "--fit-intercept",
        action="store_true",
        help="Also fit a gated onset intercept. Default is the simpler through-origin model.",
    )
    p.add_argument(
        "--minimum-train-onset-events",
        type=int,
        default=20,
        help="Refuse to fit when too few train command-onset events are available.",
    )

    # Q re-estimation and regularization.
    p.add_argument("--single-q-shrinkage", type=float, default=0.05)
    p.add_argument("--normal-q-shrinkage", type=float, default=0.05)
    p.add_argument("--onset-q-shrinkage", type=float, default=0.30)
    p.add_argument(
        "--q-diagonal-floor-ratio",
        type=float,
        default=1.0e-3,
        help="Minimum corrected-Q diagonal as a fraction of its shrinkage target.",
    )
    p.add_argument("--covariance-floor", type=float, default=1.0e-12)

    # Validation-based model choice.
    p.add_argument(
        "--steady-rmse-tolerance",
        type=float,
        default=0.05,
        help="Corrected candidate must keep every steady-state RMSE within this fraction of M0.",
    )
    p.add_argument(
        "--simplicity-margin",
        type=float,
        default=0.10,
        help="Prefer M1 when its validation objective is within this fraction of M2.",
    )
    p.add_argument(
        "--save-all-validation-replays",
        action="store_true",
        help="Save the full validation replay for all evaluated candidates, not only the selected one.",
    )
    p.add_argument(
        "--include-reestimated-q-candidates",
        action="store_true",
        help=(
            "Also evaluate the old corrected-single-Q and corrected-two-mode-Q "
            "diagnostic candidates. Disabled by default because the re-estimated "
            "normal Q may degrade steady-state consistency."
        ),
    )
    return p.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.validation_warmup_steps < 0:
        raise ValueError("--validation-warmup-steps must be >= 0.")
    if args.minimum_train_onset_events < 2:
        raise ValueError("--minimum-train-onset-events must be >= 2.")
    if args.ridge < 0.0 or not np.isfinite(args.ridge):
        raise ValueError("--ridge must be finite and non-negative.")
    if not 0.0 < args.process_fit_ratio <= 1.0:
        raise ValueError("--process-fit-ratio must be in (0,1].")
    if args.onset_end_ms <= 0.0 or args.recovery_end_ms <= args.onset_end_ms:
        raise ValueError("Require 0 < onset-end-ms < recovery-end-ms.")
    if args.steady_rmse_tolerance < 0.0:
        raise ValueError("--steady-rmse-tolerance must be non-negative.")
    for name in ("single_q_shrinkage", "normal_q_shrinkage", "onset_q_shrinkage"):
        value = float(getattr(args, name))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_','-')} must be in [0,1].")


def setup_data_and_model(args: argparse.Namespace) -> dict[str, Any]:
    report_path = args.identification_report.expanduser().resolve()
    report = held.load_report(report_path)
    if args.csv:
        csv_paths = [path.expanduser().resolve() for path in args.csv]
    else:
        raw_paths = report.get("input_csv")
        if not isinstance(raw_paths, list) or not raw_paths:
            raise ValueError("Report has no input_csv list. Pass --csv explicitly.")
        csv_paths = [held.resolve_input_path(raw, report_path) for raw in raw_paths]

    model_path = (
        args.model.expanduser().resolve()
        if args.model is not None
        else (report_path.parent / "nominal_dynamics.npz").resolve()
    )
    identified = base.load_identified_model(model_path)
    all_df = held.load_identification_csvs(csv_paths)
    split, split_source = held.split_from_report_or_verified_reconstruction(
        report=report,
        report_path=report_path,
        all_df=all_df,
        n_files=len(csv_paths),
        split_seed=args.split_seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        allow_unverified=args.allow_unverified_split,
    )

    all_ids = set(all_df["episode"].astype(str).unique())
    unknown = sorted((set(split["train"]) | set(split["val"]) | set(split["test"])) - all_ids)
    if unknown:
        raise ValueError(f"Split contains episode IDs absent from loaded CSVs: {unknown}")
    overlap = (
        set(split["train"]) & set(split["val"])
        | set(split["train"]) & set(split["test"])
        | set(split["val"]) & set(split["test"])
    )
    if overlap:
        raise ValueError(f"Split contains overlap: {sorted(overlap)}")

    train_df = all_df[all_df["episode"].isin(split["train"])].copy()
    val_df = all_df[all_df["episode"].isin(split["val"])].copy()
    if train_df.empty or val_df.empty:
        raise ValueError(
            f"Train and validation must both be non-empty: train={len(train_df)}, val={len(val_df)}"
        )

    sort_columns = ["episode", "control_step"] if "control_step" in all_df.columns else ["episode", "time_s"]
    train_df = train_df.sort_values(sort_columns).reset_index(drop=True)
    val_df = val_df.sort_values(sort_columns).reset_index(drop=True)

    control_column = base.choose_control_column(
        all_df,
        model_control_name=identified.control_names[0],
        explicit=args.control_column,
    )
    alignment = base.resolve_control_alignment(args.control_alignment, control_column)
    command_columns = held.comma_list(args.command_columns)
    if not command_columns:
        raise ValueError("At least one command column is required.")

    required = {
        "episode",
        "time_s",
        control_column,
        *command_columns,
        *base.TRUTH_COLUMNS,
        *base.MEASUREMENT_COLUMNS,
    }
    missing = sorted(required.difference(all_df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    numeric = all_df[list(required - {"episode"})].replace([np.inf, -np.inf], np.nan)
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError(f"Required numeric columns contain NaN/Inf: {bad}")

    dataset_dt = base.infer_dataset_dt(all_df)
    process_fit_df, process_fit_episodes = base.select_process_fit_episodes(
        train_df,
        ratio=args.process_fit_ratio,
        seed=args.process_fit_seed,
    )
    augmented = base.build_augmented_model(
        identified=identified,
        dataset_dt=dataset_dt,
        process_fit_df=process_fit_df,
        args=args,
    )
    A4, B4, c4, _, _ = base.reorder_identified_model(identified)

    return {
        "report_path": report_path,
        "report": report,
        "csv_paths": csv_paths,
        "model_path": model_path,
        "identified": identified,
        "all_df": all_df,
        "train_df": train_df,
        "val_df": val_df,
        "split": split,
        "split_source": split_source,
        "control_column": control_column,
        "alignment": alignment,
        "command_columns": command_columns,
        "augmented": augmented,
        "A4": A4,
        "B4": B4,
        "c4": c4,
        "process_fit_episodes": process_fit_episodes,
    }


def target_control(group: pd.DataFrame, target_index: int, column: str, alignment: str) -> float:
    source_index = target_index if alignment == "end-row" else target_index - 1
    if source_index < 0 or source_index >= len(group):
        return float("nan")
    return float(group.iloc[source_index][column])


def build_transition_table(
    df: pd.DataFrame,
    A4: np.ndarray,
    B4: np.ndarray,
    c4: np.ndarray,
    slip_phi: float,
    control_column: str,
    alignment: str,
    command_columns: Sequence[str],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    onset_end_s = args.onset_end_ms / 1000.0
    recovery_end_s = args.recovery_end_ms / 1000.0

    for episode, group in df.groupby("episode", sort=False):
        group = group.reset_index(drop=True)
        if len(group) < 2:
            continue
        phases, elapsed, changed = held.command_phase_labels(
            group,
            command_columns=command_columns,
            command_tolerance=args.command_change_tolerance,
            onset_end_s=onset_end_s,
            recovery_end_s=recovery_end_s,
        )
        for i in range(1, len(group)):
            previous = group.iloc[i - 1]
            current = group.iloc[i]
            x_previous = base.truth_from_row(previous)
            x_current = base.truth_from_row(current)
            control = target_control(group, i, control_column, alignment)
            previous_control = target_control(group, i - 1, control_column, alignment)
            if not np.isfinite(previous_control):
                previous_control = control
            delta_control = control - previous_control

            prediction4 = A4 @ x_previous[:4] + B4.reshape(4, -1) @ np.array([control]) + c4
            prediction4 = np.asarray(prediction4, dtype=float).reshape(4)
            prediction4[2] = float(wrap_to_pi(prediction4[2]))
            residual4 = x_current[:4] - prediction4
            residual4[2] = float(wrap_to_pi(residual4[2]))
            residual_bg = float(x_current[4] - x_previous[4])
            residual_slip = float(x_current[5] - slip_phi * x_previous[5])
            residual6 = np.concatenate([residual4, [residual_bg, residual_slip]])

            row: dict[str, Any] = {
                "episode": str(episode),
                "episode_row": int(i),
                "control_step": int(current["control_step"]) if "control_step" in current.index else int(i),
                "time_s": float(current["time_s"]),
                "command_phase": str(phases[i]),
                "time_since_command_onset_s": float(elapsed[i]),
                "command_changed": int(changed[i]),
                "control_input": float(control),
                "previous_control_input": float(previous_control),
                "delta_control_input": float(delta_control),
            }
            for command in command_columns:
                row[f"command__{command}"] = float(current[command])
                row[f"delta_command__{command}"] = float(current[command] - previous[command])
            for state_index, state_name in enumerate(CANONICAL_STATE_NAMES):
                row[f"true_previous_{state_name}"] = float(x_previous[state_index])
                row[f"true_current_{state_name}"] = float(x_current[state_index])
                row[f"process_residual_{state_name}"] = float(residual6[state_index])
            rows.append(row)
    return pd.DataFrame(rows)


def residual_matrix(table: pd.DataFrame) -> np.ndarray:
    return table[[f"process_residual_{name}" for name in CANONICAL_STATE_NAMES]].to_numpy(dtype=float)


def corrected_residual_matrix(
    table: pd.DataFrame,
    physical_slope: np.ndarray,
    physical_intercept: np.ndarray,
    slip_slope: float,
    slip_intercept: float,
) -> np.ndarray:
    residual = residual_matrix(table).copy()
    gate = table["command_changed"].to_numpy(dtype=bool)
    du = table["delta_control_input"].to_numpy(dtype=float)
    correction = np.zeros_like(residual)
    correction[gate, :4] = (
        du[gate, None] * physical_slope[None, :] + physical_intercept[None, :]
    )
    correction[gate, 5] = du[gate] * slip_slope + slip_intercept
    return residual - correction


def fit_summary(
    table: pd.DataFrame,
    corrected: np.ndarray,
    Q_baseline: np.ndarray,
) -> pd.DataFrame:
    baseline = residual_matrix(table)
    rows: list[dict[str, Any]] = []
    groups = {
        "overall": np.ones(len(table), dtype=bool),
        "first_5_ms": table["command_changed"].to_numpy(dtype=bool),
        "remaining_10_50_ms": (
            table["command_phase"].eq("onset_0_50_ms").to_numpy()
            & ~table["command_changed"].to_numpy(dtype=bool)
        ),
        "steady_after_100_ms": table["command_phase"].eq("steady_after_100_ms").to_numpy(),
    }
    for group_name, mask in groups.items():
        for i, state in enumerate(CANONICAL_STATE_NAMES):
            for label, values in (("before", baseline[mask, i]), ("after", corrected[mask, i])):
                if len(values) == 0:
                    continue
                rows.append(
                    {
                        "group": group_name,
                        "state": state,
                        "model": label,
                        "n": int(len(values)),
                        "mean": float(np.mean(values)),
                        "rmse": float(np.sqrt(np.mean(np.square(values)))),
                        "q_baseline_std": float(np.sqrt(Q_baseline[i, i])),
                    }
                )
    return pd.DataFrame(rows)


def replay_validation(
    df: pd.DataFrame,
    augmented: Any,
    correction: OnsetCorrectionModel,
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
    output_rows: list[dict[str, Any]] = []

    for episode, group in df.groupby("episode", sort=False):
        group = group.reset_index(drop=True)
        if group.empty:
            continue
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

        for i in range(len(group)):
            row = group.iloc[i]
            truth = base.truth_from_row(row)
            if i == 0:
                control = float("nan")
                previous_control = float("nan")
                predicted = estimator.mean.copy()
                P_pred = estimator.covariance.copy()
                posterior = estimator.mean.copy()
                P_post = estimator.covariance.copy()
                innovation = np.full(4, np.nan)
                nis = float("nan")
                nll = float("nan")
                applied_correction = np.zeros(6)
            else:
                control = target_control(group, i, control_column, alignment)
                previous_control = target_control(group, i - 1, control_column, alignment)
                if not np.isfinite(previous_control):
                    previous_control = control
                step = estimator.step(
                    control=control,
                    previous_control=previous_control,
                    gate=bool(changed[i]),
                    measurement=base.measurement_from_row(row),
                )
                predicted = step.predicted_mean
                P_pred = step.predicted_covariance
                posterior = step.posterior_mean
                P_post = step.posterior_covariance
                innovation = step.innovation
                nis = step.nis
                nll = step.innovation_nll
                applied_correction = step.applied_correction

            pred_error = base.state_error(predicted, truth)
            post_error = base.state_error(posterior, truth)
            nees = base.safe_nees(post_error, P_post)
            out: dict[str, Any] = {
                "episode": str(episode),
                "control_step": int(row["control_step"]) if "control_step" in row.index else int(i),
                "time_s": float(row["time_s"]),
                "episode_row": int(i),
                "is_initial_row": int(i == 0),
                "command_phase": str(phases[i]),
                "time_since_command_onset_s": float(elapsed[i]),
                "command_changed": int(changed[i]),
                "control_input": control,
                "previous_control_input": previous_control,
                "delta_control_input": control - previous_control if i > 0 else float("nan"),
                "nis": nis,
                "nees": nees,
                "innovation_nll": nll,
                "innovation_gyro": float(innovation[0]),
                "innovation_encoder_velocity": float(innovation[1]),
                "innovation_vision_position": float(innovation[2]),
                "innovation_vision_velocity": float(innovation[3]),
            }
            for command in command_columns:
                out[f"command__{command}"] = float(row[command])
            for j, state in enumerate(CANONICAL_STATE_NAMES):
                out[f"applied_correction_{state}"] = float(applied_correction[j])
            base.append_state_columns(out, "pred", predicted)
            base.append_state_columns(out, "kf", posterior)
            base.append_state_columns(out, "true", truth)
            base.append_state_columns(out, "pred_error", pred_error)
            base.append_state_columns(out, "error", post_error)
            out.update(base.covariance_row("pred", P_pred))
            out.update(base.covariance_row("kf", P_post))
            output_rows.append(out)
    return pd.DataFrame(output_rows)


def subset_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"n_rows": 0, "state_metrics": {}, "consistency": {}}
    return {
        "n_rows": int(len(frame)),
        "state_metrics": held.state_metrics(frame),
        "consistency": held.consistency_metrics(frame),
    }


def process_metrics_for_candidate(
    table: pd.DataFrame,
    correction: OnsetCorrectionModel,
    enable_correction: bool,
    q_mode: str,
) -> dict[str, float | int | None]:
    baseline = residual_matrix(table)
    if enable_correction:
        corrected = corrected_residual_matrix(
            table,
            correction.physical_slope,
            correction.physical_intercept,
            correction.slip_slope,
            correction.slip_intercept,
        )
    else:
        corrected = baseline

    md4: list[float] = []
    md6: list[float] = []
    for i, row in table.iterrows():
        gate = bool(row["command_changed"])
        Q = correction.process_covariance(gate=gate, q_mode=q_mode)
        residual = corrected[table.index.get_loc(i)]
        md4.append(safe_quadratic_form(residual[:4], Q[:4, :4]))
        md6.append(safe_quadratic_form(residual, Q))
    table_local = table.copy()
    table_local["md4"] = md4
    table_local["md6"] = md6

    out: dict[str, float | int | None] = {}
    for name, mask in {
        "overall": np.ones(len(table_local), dtype=bool),
        "first5": table_local["command_changed"].to_numpy(dtype=bool),
        "steady": table_local["command_phase"].eq("steady_after_100_ms").to_numpy(),
    }.items():
        part = table_local[mask]
        out[f"{name}_process_n"] = int(len(part))
        out[f"{name}_physical_md2_mean"] = float(part["md4"].mean()) if len(part) else None
        out[f"{name}_augmented_md2_mean"] = float(part["md6"].mean()) if len(part) else None
    return out


def candidate_row(
    name: str,
    enable_correction: bool,
    q_mode: str,
    replay: pd.DataFrame,
    process_metrics: dict[str, Any],
    warmup_steps: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    eval_df = replay[
        (replay["episode_row"] >= warmup_steps)
        & (replay["is_initial_row"] == 0)
    ].copy()
    first5 = eval_df[eval_df["command_changed"] == 1]
    steady = eval_df[eval_df["command_phase"] == "steady_after_100_ms"]
    overall_metrics = subset_metrics(eval_df)
    first5_metrics = subset_metrics(first5)
    steady_metrics = subset_metrics(steady)

    row: dict[str, Any] = {
        "candidate": name,
        "mean_correction": bool(enable_correction),
        "q_mode": q_mode,
        **process_metrics,
    }
    for prefix, metrics in (
        ("overall", overall_metrics),
        ("first5", first5_metrics),
        ("steady", steady_metrics),
    ):
        consistency = metrics["consistency"]
        row[f"{prefix}_n_rows"] = metrics["n_rows"]
        row[f"{prefix}_nis_mean"] = consistency.get("nis_mean")
        row[f"{prefix}_nees_mean"] = consistency.get("nees_mean")
        row[f"{prefix}_innovation_joint_95_coverage"] = consistency.get(
            "innovation_joint_95_coverage"
        )
        row[f"{prefix}_state_joint_95_coverage"] = consistency.get(
            "state_joint_95_coverage"
        )
        for state in CANONICAL_STATE_NAMES:
            state_values = metrics["state_metrics"].get(state, {})
            row[f"{prefix}_{state}__rmse"] = state_values.get("rmse")
            row[f"{prefix}_{state}__coverage95"] = state_values.get(
                "marginal_95_coverage"
            )

    nested = {
        "candidate": name,
        "mean_correction": bool(enable_correction),
        "q_mode": q_mode,
        "overall": overall_metrics,
        "first_5_ms": first5_metrics,
        "steady_after_100_ms": steady_metrics,
        "process": process_metrics,
    }
    return row, nested


def choose_candidate(comparison: pd.DataFrame, args: argparse.Namespace) -> tuple[str, str, dict[str, Any], pd.DataFrame]:
    baseline = comparison[comparison["candidate"] == "M0_baseline"].iloc[0]
    result = comparison.copy()
    steady_ratios: list[float] = []
    objectives: list[float] = []
    feasible: list[bool] = []

    base_first5_md = max(float(baseline["first5_augmented_md2_mean"]), 1.0e-30)
    base_first5_nis = max(float(baseline["first5_nis_mean"]), 1.0e-30)
    base_first5_nees = max(float(baseline["first5_nees_mean"]), 1.0e-30)

    for _, row in result.iterrows():
        ratios = []
        for state in CANONICAL_STATE_NAMES:
            b = baseline[f"steady_{state}__rmse"]
            value = row[f"steady_{state}__rmse"]
            if b is None or value is None or not np.isfinite(b) or b <= 0.0:
                continue
            ratios.append(float(value) / float(b))
        max_ratio = max(ratios) if ratios else float("inf")
        steady_ratios.append(max_ratio)
        is_feasible = (
            row["candidate"] == "M0_baseline"
            or max_ratio <= 1.0 + args.steady_rmse_tolerance
        )
        feasible.append(bool(is_feasible))

        md_term = float(row["first5_augmented_md2_mean"]) / base_first5_md
        nis_term = float(row["first5_nis_mean"]) / base_first5_nis
        nees_term = float(row["first5_nees_mean"]) / base_first5_nees
        steady_nis = max(float(row["steady_nis_mean"]), 1.0e-30)
        consistency_term = abs(math.log(steady_nis / 4.0))
        objective = 0.40 * md_term + 0.30 * nis_term + 0.20 * nees_term + 0.10 * consistency_term
        if not is_feasible:
            objective += 100.0 * max(0.0, max_ratio - (1.0 + args.steady_rmse_tolerance))
        objectives.append(objective)

    result["steady_max_rmse_ratio_vs_M0"] = steady_ratios
    result["steady_rmse_feasible"] = feasible
    result["validation_objective"] = objectives

    corrected = result[
        (result["candidate"] != "M0_baseline")
        & result["steady_rmse_feasible"]
    ].copy()
    if corrected.empty:
        selected_name = "M0_baseline"
        reason = "No corrected candidate satisfied the steady-state RMSE guard."
    else:
        best = corrected.sort_values("validation_objective").iloc[0]
        simple = corrected[
            corrected["candidate"] == "M1_corrected_baselineQ"
        ]
        if (
            not simple.empty
            and float(simple.iloc[0]["validation_objective"])
            <= float(best["validation_objective"]) * (1.0 + args.simplicity_margin)
        ):
            selected_name = "M1_corrected_baselineQ"
            reason = (
                "Correction + baseline Q was within the simplicity margin of "
                "the best feasible corrected candidate."
            )
        else:
            selected_name = str(best["candidate"])
            reason = "Selected the feasible corrected candidate with the lowest validation objective."

    selected_mode = {
        "M0_baseline": "baseline",
        "M1_corrected_baselineQ": "baseline",
        "M2_corrected_onsetQ_baselineNormalQ": "onset-baseline",
        "M3_corrected_singleQ": "single",
        "M4_corrected_twoModeQ": "two-mode",
    }[selected_name]
    diagnostics = {
        "reason": reason,
        "steady_rmse_tolerance": args.steady_rmse_tolerance,
        "simplicity_margin": args.simplicity_margin,
        "selected_candidate": selected_name,
        "selected_q_mode": selected_mode,
        "comparison_with_selection_columns": result.to_dict(orient="records"),
    }
    return selected_name, selected_mode, diagnostics, result


def main() -> None:
    args = parse_args()
    validate_args(args)
    setup = setup_data_and_model(args)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_table = build_transition_table(
        setup["train_df"],
        setup["A4"],
        setup["B4"],
        setup["c4"],
        setup["augmented"].slip_phi,
        setup["control_column"],
        setup["alignment"],
        setup["command_columns"],
        args,
    )
    val_table = build_transition_table(
        setup["val_df"],
        setup["A4"],
        setup["B4"],
        setup["c4"],
        setup["augmented"].slip_phi,
        setup["control_column"],
        setup["alignment"],
        setup["command_columns"],
        args,
    )
    if train_table.empty or val_table.empty:
        raise ValueError("No train/validation transitions were constructed.")

    train_onset = train_table[train_table["command_changed"] == 1].copy()
    val_onset = val_table[val_table["command_changed"] == 1].copy()
    if len(train_onset) < args.minimum_train_onset_events:
        raise ValueError(
            f"Only {len(train_onset)} train onset events were found; "
            f"need at least {args.minimum_train_onset_events}."
        )
    if val_onset.empty:
        raise ValueError("Validation split has no command-onset events.")

    target_columns = [
        "process_residual_position_m",
        "process_residual_velocity_m_s",
        "process_residual_pitch_rad",
        "process_residual_pitch_rate_rad_s",
        "process_residual_slip_error_m_s",
    ]
    slopes, intercepts, regression_diagnostics = fit_scalar_feature_ridge(
        train_onset["delta_control_input"].to_numpy(dtype=float),
        train_onset[target_columns].to_numpy(dtype=float),
        ridge=args.ridge,
        fit_intercept=args.fit_intercept,
    )
    physical_slope = slopes[:4]
    physical_intercept = intercepts[:4]
    slip_slope = float(slopes[4])
    slip_intercept = float(intercepts[4])

    train_corrected = corrected_residual_matrix(
        train_table,
        physical_slope,
        physical_intercept,
        slip_slope,
        slip_intercept,
    )
    Q_baseline = np.asarray(setup["augmented"].Q, dtype=float)
    gate_train = train_table["command_changed"].to_numpy(dtype=bool)

    Q_single = covariance_from_residuals(
        train_corrected,
        target=Q_baseline,
        shrinkage=args.single_q_shrinkage,
        diagonal_floor_ratio=args.q_diagonal_floor_ratio,
        eigenvalue_floor=args.covariance_floor,
    )
    Q_normal = covariance_from_residuals(
        train_corrected[~gate_train],
        target=Q_baseline,
        shrinkage=args.normal_q_shrinkage,
        diagonal_floor_ratio=args.q_diagonal_floor_ratio,
        eigenvalue_floor=args.covariance_floor,
    )
    Q_onset = covariance_from_residuals(
        train_corrected[gate_train],
        target=Q_baseline,
        shrinkage=args.onset_q_shrinkage,
        diagonal_floor_ratio=args.q_diagonal_floor_ratio,
        eigenvalue_floor=args.covariance_floor,
    )

    provisional_metadata = {
        "fit_split": "train only",
        "validation_split": "validation only",
        "test_split_used": False,
    }
    provisional = OnsetCorrectionModel(
        physical_slope=physical_slope,
        physical_intercept=physical_intercept,
        slip_slope=slip_slope,
        slip_intercept=slip_intercept,
        Q_baseline=project_psd(Q_baseline, args.covariance_floor),
        Q_single=Q_single,
        Q_normal=Q_normal,
        Q_onset=Q_onset,
        selected_q_mode="baseline",
        dt=float(setup["augmented"].dt),
        slip_phi=float(setup["augmented"].slip_phi),
        control_column=setup["control_column"],
        control_alignment=setup["alignment"],
        command_columns=tuple(setup["command_columns"]),
        fit_intercept=bool(args.fit_intercept),
        metadata=provisional_metadata,
    )

    comparison_rows: list[dict[str, Any]] = []
    nested_metrics: dict[str, Any] = {}
    validation_replays: dict[str, pd.DataFrame] = {}
    candidates = list(DEFAULT_CANDIDATES)
    if args.include_reestimated_q_candidates:
        candidates.extend(OPTIONAL_REESTIMATED_Q_CANDIDATES)

    for name, enable_correction, q_mode in candidates:
        replay = replay_validation(
            setup["val_df"],
            setup["augmented"],
            provisional,
            q_mode=q_mode,
            enable_correction=enable_correction,
            args=args,
            control_column=setup["control_column"],
            alignment=setup["alignment"],
            command_columns=setup["command_columns"],
        )
        process_metrics = process_metrics_for_candidate(
            val_table,
            provisional,
            enable_correction=enable_correction,
            q_mode=q_mode,
        )
        row, nested = candidate_row(
            name,
            enable_correction,
            q_mode,
            replay,
            process_metrics,
            warmup_steps=args.validation_warmup_steps,
        )
        comparison_rows.append(row)
        nested_metrics[name] = nested
        validation_replays[name] = replay

    comparison = pd.DataFrame(comparison_rows)
    selected_name, selected_mode, selection, comparison = choose_candidate(comparison, args)
    selected_enable_correction = selected_name != "M0_baseline"

    metadata: dict[str, Any] = {
        "equation": (
            "x4[k]=A4*x4[k-1]+B4*u[k]+c4+g[k]*(D4*delta_u[k]+d4); "
            "b_s[k]=phi*b_s[k-1]+g[k]*(d_s*delta_u[k]+c_s)"
        ),
        "identified_model": str(setup["model_path"]),
        "identification_report": str(setup["report_path"]),
        "input_csv": [str(path) for path in setup["csv_paths"]],
        "split_source": setup["split_source"],
        "split_episodes": setup["split"],
        "data_leakage_guard": {
            "coefficient_fit": "train episodes only",
            "Q_reestimation": "train episodes only",
            "model_selection": "validation episodes only",
            "test_values_used_for_fit_or_selection": False,
        },
        "counts": {
            "train_transitions": int(len(train_table)),
            "train_onset_events": int(len(train_onset)),
            "validation_transitions": int(len(val_table)),
            "validation_onset_events": int(len(val_onset)),
        },
        "regression": {
            "ridge": float(args.ridge),
            "fit_intercept": bool(args.fit_intercept),
            "diagnostics": regression_diagnostics,
            "physical_slope": physical_slope.tolist(),
            "physical_intercept": physical_intercept.tolist(),
            "slip_slope": slip_slope,
            "slip_intercept": slip_intercept,
        },
        "Q_strategy": {
            "recommended_candidates": [
                "correction + baseline Q",
                "correction + onset Q with baseline Q in normal operation",
            ],
            "normal_Q_is_never_reestimated_in_recommended_candidates": True,
        },
        "Q_reestimation": {
            "single_q_shrinkage": args.single_q_shrinkage,
            "normal_q_shrinkage": args.normal_q_shrinkage,
            "onset_q_shrinkage": args.onset_q_shrinkage,
            "q_diagonal_floor_ratio": args.q_diagonal_floor_ratio,
            "include_reestimated_q_candidates": bool(
                args.include_reestimated_q_candidates
            ),
            "Q_baseline_diagonal": np.diag(Q_baseline).tolist(),
            "Q_single_diagonal": np.diag(Q_single).tolist(),
            "Q_normal_diagonal": np.diag(Q_normal).tolist(),
            "Q_onset_diagonal": np.diag(Q_onset).tolist(),
        },
        "selection": selection,
        "selected_mean_correction_enabled": bool(selected_enable_correction),
    }

    final_model = OnsetCorrectionModel(
        physical_slope=physical_slope,
        physical_intercept=physical_intercept,
        slip_slope=slip_slope,
        slip_intercept=slip_intercept,
        Q_baseline=Q_baseline,
        Q_single=Q_single,
        Q_normal=Q_normal,
        Q_onset=Q_onset,
        selected_q_mode=selected_mode,
        dt=float(setup["augmented"].dt),
        slip_phi=float(setup["augmented"].slip_phi),
        control_column=setup["control_column"],
        control_alignment=setup["alignment"],
        command_columns=tuple(setup["command_columns"]),
        fit_intercept=bool(args.fit_intercept),
        metadata=metadata,
    )

    model_path = out_dir / "onset_residual_correction.npz"
    report_path = out_dir / "onset_residual_correction_report.json"
    comparison_path = out_dir / "validation_model_comparison.csv"
    metrics_path = out_dir / "validation_metrics.json"
    train_table_path = out_dir / "train_process_residuals.csv"
    train_onset_path = out_dir / "train_onset_fit_samples.csv"
    val_table_path = out_dir / "validation_process_residuals.csv"
    fit_summary_path = out_dir / "train_residual_before_after_summary.csv"
    selected_replay_path = out_dir / "validation_selected_replay.csv"

    save_correction_model(model_path, final_model)
    report_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    comparison.to_csv(comparison_path, index=False)
    metrics_path.write_text(json.dumps(nested_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    train_corrected_columns = train_table.copy()
    for i, state in enumerate(CANONICAL_STATE_NAMES):
        train_corrected_columns[f"corrected_process_residual_{state}"] = train_corrected[:, i]
    train_corrected_columns.to_csv(train_table_path, index=False)
    train_corrected_columns[train_corrected_columns["command_changed"] == 1].to_csv(
        train_onset_path, index=False
    )
    val_table.to_csv(val_table_path, index=False)
    fit_summary(train_table, train_corrected, Q_baseline).to_csv(fit_summary_path, index=False)
    validation_replays[selected_name].to_csv(selected_replay_path, index=False)
    if args.save_all_validation_replays:
        for candidate, frame in validation_replays.items():
            frame.to_csv(out_dir / f"validation_replay_{candidate}.csv", index=False)

    print("=== Gated delta-u onset correction fit ===")
    print(f"split source              : {setup['split_source']}")
    print(
        "train/val/test episodes   : "
        f"{len(setup['split']['train'])}/{len(setup['split']['val'])}/{len(setup['split']['test'])}"
    )
    print(f"TRAIN transitions/events  : {len(train_table):,}/{len(train_onset):,}")
    print(f"VAL transitions/events    : {len(val_table):,}/{len(val_onset):,}")
    print(f"control/alignment         : {setup['control_column']} ({setup['alignment']})")
    print(f"dt                        : {setup['augmented'].dt:.9g} s")
    print(f"slip phi                  : {setup['augmented'].slip_phi:.9g}")
    print("\nFitted slopes per 1 N·m delta-u:")
    for state, value in zip((*CANONICAL_STATE_NAMES[:4], "slip_error_m_s"), slopes):
        print(f"  {state:22s}: {value: .9g}")
    if args.fit_intercept:
        print("Fitted gated intercepts:")
        for state, value in zip((*CANONICAL_STATE_NAMES[:4], "slip_error_m_s"), intercepts):
            print(f"  {state:22s}: {value: .9g}")

    print("\nValidation comparison:")
    for _, row in comparison.iterrows():
        print(f"  [{row['candidate']}]  Q={row['q_mode']}")
        print(
            "    first 5 ms : "
            f"MD2={row['first5_augmented_md2_mean']:.6g}, "
            f"NIS={row['first5_nis_mean']:.6g}, "
            f"NEES={row['first5_nees_mean']:.6g}"
        )
        print(
            "    steady     : "
            f"NIS={row['steady_nis_mean']:.6g}, "
            f"NEES={row['steady_nees_mean']:.6g}, "
            f"max RMSE ratio={row['steady_max_rmse_ratio_vs_M0']:.6g}"
        )
        print(
            "    selection  : "
            f"feasible={bool(row['steady_rmse_feasible'])}, "
            f"objective={row['validation_objective']:.6g}"
        )
    print(f"\nSelected candidate        : {selected_name}")
    print(f"Selected Q mode           : {selected_mode}")
    print(f"Selection reason          : {selection['reason']}")
    if selected_name == "M0_baseline":
        print(
            "[WARN] Validation rejected the corrected candidates. The model archive "
            "was still saved for diagnosis, but auto evaluation will use baseline Q "
            "and should be run with mean correction disabled."
        )

    print("\nSaved:")
    for path in (
        model_path,
        report_path,
        comparison_path,
        metrics_path,
        train_table_path,
        train_onset_path,
        val_table_path,
        fit_summary_path,
        selected_replay_path,
    ):
        print(f"  - {path}")


if __name__ == "__main__":
    main()
