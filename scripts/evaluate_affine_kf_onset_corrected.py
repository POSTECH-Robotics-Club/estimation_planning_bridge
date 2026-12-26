#!/usr/bin/env python3
"""Evaluate the validation-selected onset-corrected affine KF on held-out TEST.

The correction archive must have been created by
fit_onset_residual_correction.py.  No coefficient or covariance is fitted in
this script.  It only loads the frozen correction/Q choice and replays the
held-out test episodes.

Typical command
---------------
python3 scripts/evaluate_affine_kf_onset_corrected.py \
  --identification-report \
    models/nominal_dynamics_torque_aligned_v002/identification_report.json \
  --model \
    models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \
  --correction-model \
    models/onset_correction_v001/onset_residual_correction.npz \
  --out-dir runs/kf_affine_onset_corrected_test_v001 \
  --warmup-steps 50 \
  --baseline-dir runs/kf_affine_heldout_test_v002
"""

from __future__ import annotations

import argparse
import json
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
        load_correction_model,
    )
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "Place this file, onset_correction_core.py, "
        "evaluate_affine_kf_heldout_test.py, and replay_affine_kf_torque_v1.py "
        "in the same scripts/ directory."
    ) from exc


WINDOWS = (
    "overall",
    "first_5_ms",
    "onset_0_50_ms",
    "recovery_50_100_ms",
    "steady_after_100_ms",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate the frozen onset-corrected affine KF on held-out test episodes."
    )
    p.add_argument("--identification-report", required=True, type=Path)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--correction-model", required=True, type=Path)
    p.add_argument("--csv", nargs="+", type=Path, default=None)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--baseline-dir", type=Path, default=None)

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
        help="auto follows the validation selection stored in the correction archive.",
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

    # Baseline augmented-model settings.  A/H/R must match the fit run.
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
        raise ValueError("--warmup-steps must be >= 0.")
    if args.onset_end_ms <= 0.0 or args.recovery_end_ms <= args.onset_end_ms:
        raise ValueError("Require 0 < onset-end-ms < recovery-end-ms.")
    if not 0.0 < args.process_fit_ratio <= 1.0:
        raise ValueError("--process-fit-ratio must be in (0,1].")


def target_control(group: pd.DataFrame, target_index: int, column: str, alignment: str) -> float:
    source_index = target_index if alignment == "end-row" else target_index - 1
    if source_index < 0 or source_index >= len(group):
        return float("nan")
    return float(group.iloc[source_index][column])


def resolve_setup(args: argparse.Namespace, correction: Any) -> dict[str, Any]:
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
    test_df = all_df[all_df["episode"].isin(split["test"])].copy()
    train_df = all_df[all_df["episode"].isin(split["train"])].copy()
    if test_df.empty or train_df.empty:
        raise ValueError(f"Empty train/test split: train={len(train_df)}, test={len(test_df)}")
    sort_columns = ["episode", "control_step"] if "control_step" in all_df.columns else ["episode", "time_s"]
    test_df = test_df.sort_values(sort_columns).reset_index(drop=True)
    train_df = train_df.sort_values(sort_columns).reset_index(drop=True)

    requested_control = args.control_column.strip() or correction.control_column
    control_column = base.choose_control_column(
        all_df,
        model_control_name=identified.control_names[0],
        explicit=requested_control,
    )
    requested_alignment = (
        correction.control_alignment
        if args.control_alignment == "auto"
        else args.control_alignment
    )
    alignment = base.resolve_control_alignment(requested_alignment, control_column)
    command_columns = (
        held.comma_list(args.command_columns)
        if args.command_columns.strip()
        else list(correction.command_columns)
    )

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

    if abs(float(augmented.dt) - float(correction.dt)) > 1.0e-10:
        raise ValueError(
            f"Correction dt={correction.dt} does not match replay dt={augmented.dt}."
        )
    if abs(float(augmented.slip_phi) - float(correction.slip_phi)) > 1.0e-8:
        raise ValueError(
            "Correction slip_phi does not match the reconstructed augmented model: "
            f"{correction.slip_phi} vs {augmented.slip_phi}. Use the same fit settings."
        )
    if control_column != correction.control_column:
        raise ValueError(
            f"Correction was fit for {correction.control_column!r}, but replay uses {control_column!r}."
        )
    if alignment != correction.control_alignment:
        raise ValueError(
            f"Correction was fit with {correction.control_alignment!r}, but replay uses {alignment!r}."
        )
    if tuple(command_columns) != tuple(correction.command_columns):
        raise ValueError(
            "Command columns differ from the correction fit: "
            f"fit={correction.command_columns}, replay={tuple(command_columns)}"
        )

    return {
        "report_path": report_path,
        "csv_paths": csv_paths,
        "model_path": model_path,
        "split": split,
        "split_source": split_source,
        "test_df": test_df,
        "augmented": augmented,
        "process_fit_episodes": process_fit_episodes,
        "control_column": control_column,
        "alignment": alignment,
        "command_columns": command_columns,
    }


def replay_test(
    test_df: pd.DataFrame,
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
    rows: list[dict[str, Any]] = []

    for episode, group in test_df.groupby("episode", sort=False):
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
                correction_vector = np.zeros(6)
                Q_diag = np.diag(correction.process_covariance(False, q_mode))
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
                correction_vector = step.applied_correction
                Q_diag = np.diag(step.applied_process_covariance)

            pred_error = base.state_error(predicted, truth)
            post_error = base.state_error(posterior, truth)
            nees = base.safe_nees(post_error, P_post)
            out: dict[str, Any] = {
                "episode": str(episode),
                "episode_original": held.json_scalar(row.get("_episode_original")),
                "source_file": str(row.get("_source_file", "")),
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
                out[f"applied_correction_{state}"] = float(correction_vector[j])
                out[f"applied_Q_var_{state}"] = float(Q_diag[j])
            base.append_state_columns(out, "pred", predicted)
            base.append_state_columns(out, "kf", posterior)
            base.append_state_columns(out, "true", truth)
            base.append_state_columns(out, "pred_error", pred_error)
            base.append_state_columns(out, "error", post_error)
            out.update(base.covariance_row("pred", P_pred))
            out.update(base.covariance_row("kf", P_post))
            rows.append(out)
    return pd.DataFrame(rows)


def metrics_for_subset(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "state_metrics": held.state_metrics(frame),
        "consistency": held.consistency_metrics(frame),
        "episodes_with_samples": int(frame["episode"].nunique()) if len(frame) else 0,
    }


def summarize(replay: pd.DataFrame, warmup_steps: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    eval_df = replay[
        (replay["episode_row"] >= warmup_steps)
        & (replay["is_initial_row"] == 0)
    ].copy()
    if eval_df.empty:
        raise ValueError("No rows remain after warmup.")
    windows: dict[str, Any] = {
        "overall": metrics_for_subset(eval_df),
        "first_5_ms": metrics_for_subset(eval_df[eval_df["command_changed"] == 1]),
        "onset_0_50_ms": metrics_for_subset(
            eval_df[eval_df["command_phase"] == "onset_0_50_ms"]
        ),
        "recovery_50_100_ms": metrics_for_subset(
            eval_df[eval_df["command_phase"] == "recovery_50_100_ms"]
        ),
        "steady_after_100_ms": metrics_for_subset(
            eval_df[eval_df["command_phase"] == "steady_after_100_ms"]
        ),
    }
    return eval_df, windows


def flatten_state(windows: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for window in WINDOWS:
        for state, values in windows[window]["state_metrics"].items():
            rows.append({"window": window, "state": state, **values})
    return pd.DataFrame(rows)


def flatten_consistency(windows: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for window in WINDOWS:
        row: dict[str, Any] = {
            "window": window,
            "episodes_with_samples": windows[window]["episodes_with_samples"],
        }
        for key, value in windows[window]["consistency"].items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    row[f"{key}__{subkey}"] = subvalue
            else:
                row[key] = value
        rows.append(row)
    return pd.DataFrame(rows)


def compare_to_baseline(
    corrected_state: pd.DataFrame,
    corrected_consistency: pd.DataFrame,
    baseline_dir: Path,
) -> pd.DataFrame:
    baseline_state_path = baseline_dir / "window_state_metrics.csv"
    baseline_consistency_path = baseline_dir / "window_consistency_metrics.csv"
    if not baseline_state_path.exists() or not baseline_consistency_path.exists():
        raise FileNotFoundError(
            "Baseline directory must contain window_state_metrics.csv and "
            "window_consistency_metrics.csv."
        )
    baseline_state = pd.read_csv(baseline_state_path)
    baseline_consistency = pd.read_csv(baseline_consistency_path)

    state_merge = baseline_state.merge(
        corrected_state,
        on=["window", "state"],
        suffixes=("__baseline", "__corrected"),
        how="outer",
    )
    state_merge["metric_type"] = "state"
    if "rmse__baseline" in state_merge.columns:
        state_merge["rmse_ratio_corrected_over_baseline"] = (
            state_merge["rmse__corrected"] / state_merge["rmse__baseline"]
        )

    consistency_merge = baseline_consistency.merge(
        corrected_consistency,
        on="window",
        suffixes=("__baseline", "__corrected"),
        how="outer",
    )
    consistency_merge["state"] = "__consistency__"
    consistency_merge["metric_type"] = "consistency"
    return pd.concat([state_merge, consistency_merge], ignore_index=True, sort=False)


def main() -> None:
    args = parse_args()
    validate_args(args)
    correction_path = args.correction_model.expanduser().resolve()
    correction = load_correction_model(correction_path)
    setup = resolve_setup(args, correction)

    q_mode = correction.selected_q_mode if args.q_mode == "auto" else args.q_mode
    selected_enable = bool(correction.metadata.get("selected_mean_correction_enabled", True))
    if args.mean_correction == "auto":
        enable_correction = selected_enable
    else:
        enable_correction = args.mean_correction == "on"

    replay = replay_test(
        test_df=setup["test_df"],
        augmented=setup["augmented"],
        correction=correction,
        q_mode=q_mode,
        enable_correction=enable_correction,
        args=args,
        control_column=setup["control_column"],
        alignment=setup["alignment"],
        command_columns=setup["command_columns"],
    )
    eval_df, windows = summarize(replay, args.warmup_steps)
    state_df = flatten_state(windows)
    consistency_df = flatten_consistency(windows)

    metrics: dict[str, Any] = {
        "estimator": {
            "filter": "six-state affine KF with gated delta-u onset correction",
            "identified_model": str(setup["model_path"]),
            "correction_model": str(correction_path),
            "mean_correction_enabled": bool(enable_correction),
            "q_mode": q_mode,
            "control_column": setup["control_column"],
            "control_alignment": setup["alignment"],
            "command_columns": setup["command_columns"],
            "warmup_steps": int(args.warmup_steps),
            "warmup_s": float(args.warmup_steps * setup["augmented"].dt),
        },
        "split": {
            "source": setup["split_source"],
            "train": setup["split"]["train"],
            "val": setup["split"]["val"],
            "test": setup["split"]["test"],
        },
        "data_leakage_guard": {
            "fit_and_Q_source": "loaded frozen correction archive",
            "test_fit_performed": False,
            "test_episode_count": int(setup["test_df"]["episode"].nunique()),
        },
        "correction": {
            "physical_slope": correction.physical_slope.tolist(),
            "physical_intercept": correction.physical_intercept.tolist(),
            "slip_slope": correction.slip_slope,
            "slip_intercept": correction.slip_intercept,
            "selected_q_mode_in_archive": correction.selected_q_mode,
            "Q_used_normal_diagonal": np.diag(
                correction.process_covariance(False, q_mode)
            ).tolist(),
            "Q_used_onset_diagonal": np.diag(
                correction.process_covariance(True, q_mode)
            ).tolist(),
        },
        "evaluation": {
            "rows_replayed": int(len(replay)),
            "rows_after_warmup": int(len(eval_df)),
            "windows": windows,
        },
    }

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_path = out_dir / "corrected_test_replay.csv"
    metrics_path = out_dir / "corrected_test_metrics.json"
    state_path = out_dir / "window_state_metrics.csv"
    consistency_path = out_dir / "window_consistency_metrics.csv"
    split_path = out_dir / "split_manifest_used.json"

    replay.to_csv(replay_path, index=False)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    state_df.to_csv(state_path, index=False)
    consistency_df.to_csv(consistency_path, index=False)
    split_path.write_text(
        json.dumps(metrics["split"], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    comparison_path: Path | None = None
    if args.baseline_dir is not None:
        baseline_dir = args.baseline_dir.expanduser().resolve()
        comparison = compare_to_baseline(state_df, consistency_df, baseline_dir)
        comparison_path = out_dir / "baseline_vs_corrected_comparison.csv"
        comparison.to_csv(comparison_path, index=False)

    print("=== Held-out onset-corrected affine KF ===")
    print(f"split source               : {setup['split_source']}")
    print(f"test episode IDs           : {setup['split']['test']}")
    print(f"mean correction            : {enable_correction}")
    print(f"Q mode                     : {q_mode}")
    print(f"control                    : {setup['control_column']} ({setup['alignment']})")
    print(f"warmup                     : {args.warmup_steps} steps")

    for window in WINDOWS:
        consistency = windows[window]["consistency"]
        print(f"\n[{window}] rows={consistency['n_rows']:,}")
        for state, values in windows[window]["state_metrics"].items():
            rmse = values["rmse"]
            coverage = values["marginal_95_coverage"]
            if rmse is not None:
                print(f"  {state:22s} RMSE={rmse:.6g} | coverage95={coverage:.4f}")
        print(
            f"  NIS mean={consistency['nis_mean']} (expected 4), "
            f"NEES mean={consistency['nees_mean']} (expected 6)"
        )
        print(
            "  joint coverage95: "
            f"innovation={consistency['innovation_joint_95_coverage']}, "
            f"state={consistency['state_joint_95_coverage']}"
        )

    print("\nSaved:")
    for path in (replay_path, metrics_path, state_path, consistency_path, split_path):
        print(f"  - {path}")
    if comparison_path is not None:
        print(f"  - {comparison_path}")


if __name__ == "__main__":
    main()
