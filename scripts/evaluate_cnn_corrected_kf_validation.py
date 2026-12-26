#!/usr/bin/env python3
"""Compare nominal, linear-onset, and CNN-corrected affine KFs on VALIDATION only.

Purpose
-------
This is the integration test that should come immediately after training
``train_cnn_process_residual.py``.  The CNN checkpoint is frozen.  Q and R are
also frozen to the baseline values.  The only thing that changes between the
three filters is the process *mean* correction:

    M0_NOMINAL : x^- = A x^+ + B u + c
    M1_LINEAR  : x^- = A x^+ + B u + c + g D delta_u
    M2_CNN     : x^- = A x^+ + B u + c + r_CNN

All three filters see exactly the same measurements and use the same Q, R,
initial covariance, and Kalman update.  This isolates the value of the CNN
mean-residual predictor at the estimator level.

Causality
---------
For transition k-1 -> k the CNN sees raw sensor history only through k-1.
Current control u[k] and its causal context are allowed, but z[k] is not fed to
the CNN.  z[k] is used only by the ordinary KF measurement update.

Data leakage guard
------------------
This script evaluates VALIDATION episodes only.  TEST episodes are reconstructed
and checked, but never replayed.

Typical use
-----------
python3 scripts/evaluate_cnn_corrected_kf_validation.py \
  --identification-report \
    models/nominal_dynamics_torque_aligned_v002/identification_report.json \
  --model \
    models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \
  --correction-model \
    models/onset_correction_v002/onset_residual_correction.npz \
  --cnn-checkpoint \
    models/cnn_process_residual_v001/cnn_process_residual.pt \
  --out-dir \
    runs/cnn_kf_validation_v001 \
  --warmup-steps 50

Expected repository modules in scripts/
---------------------------------------
  replay_affine_kf_torque_v1.py
  evaluate_affine_kf_heldout_test.py
  onset_correction_core.py
  train_cnn_process_residual.py
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

try:
    import replay_affine_kf_torque_v1 as base
    import evaluate_affine_kf_heldout_test as held
    import train_cnn_process_residual as cnn_train
    from onset_correction_core import (
        CANONICAL_STATE_NAMES,
        load_correction_model,
        project_psd,
        wrap_to_pi,
    )
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "Place this script in scripts/ together with replay_affine_kf_torque_v1.py, "
        "evaluate_affine_kf_heldout_test.py, onset_correction_core.py, and "
        "train_cnn_process_residual.py."
    ) from exc


MODELS = ("M0_NOMINAL", "M1_LINEAR", "M2_CNN")
WINDOWS = (
    "overall",
    "first_5_ms",
    "onset_0_50_ms",
    "recovery_50_100_ms",
    "steady_after_100_ms",
)
TARGET_STATE_SET = {
    "position_m",
    "velocity_m_s",
    "pitch_rad",
    "pitch_rate_rad_s",
    "gyro_bias_rad_s",
    "slip_error_m_s",
}


def comma_list(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Validation-only KF integration test for a frozen residual CNN."
    )
    p.add_argument("--identification-report", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--correction-model", required=True, type=Path)
    p.add_argument("--cnn-checkpoint", required=True, type=Path)
    p.add_argument("--csv", nargs="+", type=Path, default=None)
    p.add_argument("--out-dir", required=True, type=Path)

    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--command-columns", default="")
    p.add_argument("--command-change-tolerance", type=float, default=1.0e-12)
    p.add_argument("--onset-end-ms", type=float, default=50.0)
    p.add_argument("--recovery-end-ms", type=float, default=100.0)

    # Exact split reconstruction for older identification reports.
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--allow-unverified-split", action="store_true")

    # Reconstruct the SAME baseline augmented model.  These defaults match the
    # earlier affine-KF replay/evaluation scripts.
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

    # Safety criterion used only for the compact recommendation.
    p.add_argument("--steady-rmse-tolerance", type=float, default=0.05)
    return p.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")
    if not 0.0 < args.process_fit_ratio <= 1.0:
        raise ValueError("--process-fit-ratio must be in (0,1]")
    if args.onset_end_ms <= 0 or args.recovery_end_ms <= args.onset_end_ms:
        raise ValueError("Require 0 < onset-end-ms < recovery-end-ms")
    if args.steady_rmse_tolerance < 0:
        raise ValueError("--steady-rmse-tolerance must be non-negative")


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def target_control(group: pd.DataFrame, index: int, column: str, alignment: str) -> float:
    source = index if alignment == "end-row" else index - 1
    if source < 0 or source >= len(group):
        return float("nan")
    return float(group.iloc[source][column])


def load_checkpoint(path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    # Keep this compatible with PyTorch versions before/after weights_only was added.
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    required = {
        "model_state_dict",
        "architecture",
        "sequence_features",
        "context_names",
        "target_names",
        "history",
        "dt",
        "control_column",
        "control_alignment",
        "command_columns",
        "sequence_mean",
        "sequence_std",
        "context_mean",
        "context_std",
        "target_mean",
        "target_std",
        "train_episode_ids",
        "validation_episode_ids",
        "test_episode_ids",
    }
    missing = sorted(required.difference(checkpoint))
    if missing:
        raise ValueError(f"CNN checkpoint is missing fields: {missing}")

    arch = checkpoint["architecture"]
    model = cnn_train.TemporalCNNResidual(
        sequence_channels=int(arch["sequence_channels"]),
        context_dim=int(arch["context_dim"]),
        output_dim=int(arch["output_dim"]),
        channels=[int(x) for x in arch["channels"]],
        kernel_size=int(arch["kernel_size"]),
        dropout=float(arch["dropout"]),
        head_hidden=int(arch["head_hidden"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)
    return model, checkpoint


# torch.nn.Module type without importing torch.nn just for annotation
nn = torch.nn


def load_setup(args: argparse.Namespace, checkpoint: dict[str, Any]) -> dict[str, Any]:
    report_path = args.identification_report.expanduser().resolve()
    report = held.load_report(report_path)

    if args.csv:
        csv_paths = [p.expanduser().resolve() for p in args.csv]
    else:
        raw_paths = report.get("input_csv")
        if not isinstance(raw_paths, list) or not raw_paths:
            raise ValueError("identification_report.json has no input_csv list; pass --csv")
        csv_paths = [held.resolve_input_path(raw, report_path) for raw in raw_paths]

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

    # Hard leakage guard: the checkpoint must have been trained/validated on the
    # exact split we are about to replay.
    for key, ckpt_key in (
        ("train", "train_episode_ids"),
        ("val", "validation_episode_ids"),
        ("test", "test_episode_ids"),
    ):
        if list(split[key]) != list(checkpoint[ckpt_key]):
            raise ValueError(
                f"Split mismatch for {key}: report={split[key]} vs checkpoint={checkpoint[ckpt_key]}"
            )

    train_df = all_df[all_df["episode"].isin(split["train"])].copy()
    val_df = all_df[all_df["episode"].isin(split["val"])].copy()
    if train_df.empty or val_df.empty:
        raise ValueError(f"Empty train/validation split: train={len(train_df)}, val={len(val_df)}")

    identified = base.load_identified_model(args.model.expanduser().resolve())
    correction = load_correction_model(args.correction_model.expanduser().resolve())

    control_column = base.choose_control_column(
        all_df,
        model_control_name=identified.control_names[0],
        explicit=correction.control_column,
    )
    alignment = base.resolve_control_alignment(correction.control_alignment, control_column)
    command_columns = comma_list(args.command_columns) or list(correction.command_columns)

    dataset_dt = base.infer_dataset_dt(all_df)
    process_fit_df, process_fit_episodes = base.select_process_fit_episodes(
        train_df, ratio=args.process_fit_ratio, seed=args.process_fit_seed
    )
    augmented = base.build_augmented_model(
        identified=identified,
        dataset_dt=dataset_dt,
        process_fit_df=process_fit_df,
        args=args,
    )

    # We explicitly freeze Q to the baseline correction archive, not a newly
    # re-estimated or selectively tuned Q.
    Q_baseline = np.asarray(correction.Q_baseline, dtype=float)

    # Consistency checks between the trained CNN and replay setup.
    if abs(float(checkpoint["dt"]) - float(augmented.dt)) > 1.0e-10:
        raise ValueError(f"CNN dt={checkpoint['dt']} != replay dt={augmented.dt}")
    if abs(float(correction.dt) - float(augmented.dt)) > 1.0e-10:
        raise ValueError(f"Correction dt={correction.dt} != replay dt={augmented.dt}")
    if str(checkpoint["control_column"]) != control_column:
        raise ValueError("CNN control column differs from current replay setup")
    if str(checkpoint["control_alignment"]) != alignment:
        raise ValueError("CNN control alignment differs from current replay setup")
    if tuple(str(x) for x in checkpoint["command_columns"]) != tuple(command_columns):
        raise ValueError("CNN command columns differ from current replay setup")

    seq_features = [str(x) for x in checkpoint["sequence_features"]]
    target_names = [str(x) for x in checkpoint["target_names"]]
    unknown_targets = sorted(set(target_names).difference(TARGET_STATE_SET))
    if unknown_targets:
        raise ValueError(f"Unsupported CNN target names: {unknown_targets}")

    required = {
        "episode",
        "time_s",
        control_column,
        *command_columns,
        *seq_features,
        *base.TRUTH_COLUMNS,
        *base.MEASUREMENT_COLUMNS,
    }
    missing = sorted(required.difference(all_df.columns))
    if missing:
        raise ValueError("Dataset is missing required columns:\n  - " + "\n  - ".join(missing))

    sort_cols = ["episode", "control_step"] if "control_step" in all_df.columns else ["episode", "time_s"]
    val_df = val_df.sort_values(sort_cols).reset_index(drop=True)

    return {
        "report_path": report_path,
        "split": split,
        "split_source": split_source,
        "train_df": train_df,
        "val_df": val_df,
        "identified": identified,
        "augmented": augmented,
        "Q_baseline": Q_baseline,
        "correction": correction,
        "control_column": control_column,
        "alignment": alignment,
        "command_columns": command_columns,
        "sequence_features": seq_features,
        "target_names": target_names,
        "process_fit_episodes": process_fit_episodes,
    }


@dataclass
class FilterState:
    mean: np.ndarray
    covariance: np.ndarray


def kf_step(
    state: FilterState,
    augmented: Any,
    Q: np.ndarray,
    control: float,
    measurement: np.ndarray,
    correction: np.ndarray,
    covariance_floor: float,
) -> dict[str, Any]:
    A = np.asarray(augmented.A, dtype=float)
    B = np.asarray(augmented.B, dtype=float)
    c = np.asarray(augmented.c, dtype=float)
    H = np.asarray(augmented.H, dtype=float)
    R = np.asarray(augmented.R, dtype=float)

    u = float(control)
    corr = np.asarray(correction, dtype=float).reshape(6)
    x_pred = A @ state.mean + B.reshape(6, -1) @ np.asarray([u]) + c + corr
    x_pred = np.asarray(x_pred, dtype=float).reshape(6)
    x_pred[2] = float(wrap_to_pi(x_pred[2]))
    P_pred = project_psd(A @ state.covariance @ A.T + Q, covariance_floor)

    z = np.asarray(measurement, dtype=float).reshape(H.shape[0])
    innovation = z - H @ x_pred
    S = project_psd(H @ P_pred @ H.T + R, covariance_floor)
    PHt = P_pred @ H.T
    try:
        K = np.linalg.solve(S, PHt.T).T
        solved = np.linalg.solve(S, innovation)
    except np.linalg.LinAlgError:
        S_pinv = np.linalg.pinv(S)
        K = PHt @ S_pinv
        solved = S_pinv @ innovation

    x_post = x_pred + K @ innovation
    x_post[2] = float(wrap_to_pi(x_post[2]))
    I = np.eye(6)
    residual_map = I - K @ H
    P_post = residual_map @ P_pred @ residual_map.T + K @ R @ K.T
    P_post = project_psd(P_post, covariance_floor)

    nis = float(innovation @ solved)
    sign, logdet = np.linalg.slogdet(S)
    nll = (
        float(0.5 * (nis + logdet + len(innovation) * math.log(2.0 * math.pi)))
        if sign > 0
        else float("nan")
    )

    state.mean = x_post
    state.covariance = P_post
    return {
        "predicted": x_pred,
        "P_pred": P_pred,
        "posterior": x_post,
        "P_post": P_post,
        "innovation": innovation,
        "S": S,
        "nis": nis,
        "nll": nll,
        "correction": corr,
    }


def cnn_correction(
    model: torch.nn.Module,
    checkpoint: dict[str, Any],
    group: pd.DataFrame,
    sensor_array: np.ndarray,
    i: int,
    control: float,
    previous_control: float,
    device: torch.device,
) -> np.ndarray:
    history = int(checkpoint["history"])
    if i < history:
        return np.zeros(6, dtype=float)

    # Strict causal sensor history [i-history, ..., i-1].
    seq = sensor_array[i - history : i].T.astype(np.float32)  # [C,T]
    seq_mean = np.asarray(checkpoint["sequence_mean"], dtype=np.float32).reshape(-1)
    seq_std = np.asarray(checkpoint["sequence_std"], dtype=np.float32).reshape(-1)
    seq = (seq - seq_mean[:, None]) / seq_std[:, None]

    cur = group.iloc[i]
    prev = group.iloc[i - 1]
    u = float(control)
    u_prev = float(previous_control)
    du = u - u_prev
    speed_cmd = float(cur["speed_setpoint_m_s"]) if "speed_setpoint_m_s" in group.columns else 0.0
    prev_speed = float(prev["speed_setpoint_m_s"]) if "speed_setpoint_m_s" in group.columns else speed_cmd
    delta_speed = speed_cmd - prev_speed
    context = np.asarray([u, u_prev, du, speed_cmd, delta_speed], dtype=np.float32)

    ctx_mean = np.asarray(checkpoint["context_mean"], dtype=np.float32).reshape(-1)
    ctx_std = np.asarray(checkpoint["context_std"], dtype=np.float32).reshape(-1)
    context = (context - ctx_mean) / ctx_std

    seq_t = torch.from_numpy(seq[None, :, :]).to(device)
    ctx_t = torch.from_numpy(context[None, :]).to(device)
    with torch.inference_mode():
        pred_norm = model(seq_t, ctx_t).detach().cpu().numpy()[0]

    y_mean = np.asarray(checkpoint["target_mean"], dtype=np.float32).reshape(-1)
    y_std = np.asarray(checkpoint["target_std"], dtype=np.float32).reshape(-1)
    pred = pred_norm * y_std + y_mean

    correction6 = np.zeros(6, dtype=float)
    for value, target in zip(pred, checkpoint["target_names"]):
        index = cnn_train.TARGET_TO_STATE_INDEX[str(target)]
        correction6[index] = float(value)
    return correction6


def replay_validation(
    setup: dict[str, Any],
    checkpoint: dict[str, Any],
    cnn_model: torch.nn.Module,
    args: argparse.Namespace,
    device: torch.device,
) -> pd.DataFrame:
    val_df = setup["val_df"]
    augmented = setup["augmented"]
    correction_model = setup["correction"]
    Q = setup["Q_baseline"]
    control_column = setup["control_column"]
    alignment = setup["alignment"]
    command_columns = setup["command_columns"]
    sequence_features = setup["sequence_features"]

    initial_covariance = base.initial_covariance(args)
    onset_end_s = args.onset_end_ms / 1000.0
    recovery_end_s = args.recovery_end_ms / 1000.0
    rows: list[dict[str, Any]] = []

    for episode, group in val_df.groupby("episode", sort=False):
        group = group.reset_index(drop=True)
        phases, elapsed, changed = held.command_phase_labels(
            group,
            command_columns=command_columns,
            command_tolerance=args.command_change_tolerance,
            onset_end_s=onset_end_s,
            recovery_end_s=recovery_end_s,
        )
        sensor_array = group[sequence_features].to_numpy(dtype=np.float32)
        if not np.isfinite(sensor_array).all():
            raise ValueError(f"NaN/Inf in CNN sequence features for episode {episode}")

        first = group.iloc[0]
        initial_mean = base.initial_state_from_row(first, args.init_pitch_source)
        filters = {
            name: FilterState(initial_mean.copy(), initial_covariance.copy())
            for name in MODELS
        }

        for i in range(len(group)):
            row = group.iloc[i]
            truth = base.truth_from_row(row)

            if i == 0:
                control = float("nan")
                previous_control = float("nan")
                step_by_model: dict[str, dict[str, Any]] = {}
                for name in MODELS:
                    mean = filters[name].mean.copy()
                    cov = filters[name].covariance.copy()
                    step_by_model[name] = {
                        "predicted": mean,
                        "P_pred": cov,
                        "posterior": mean,
                        "P_post": cov,
                        "innovation": np.full(4, np.nan),
                        "S": np.full((4, 4), np.nan),
                        "nis": float("nan"),
                        "nll": float("nan"),
                        "correction": np.zeros(6),
                    }
            else:
                control = target_control(group, i, control_column, alignment)
                previous_control = target_control(group, i - 1, control_column, alignment)
                if not np.isfinite(previous_control):
                    previous_control = control
                du = float(control - previous_control)

                corr0 = np.zeros(6, dtype=float)
                corr1 = correction_model.correction_vector(du, bool(changed[i]))
                corr2 = cnn_correction(
                    cnn_model,
                    checkpoint,
                    group,
                    sensor_array,
                    i,
                    control,
                    previous_control,
                    device,
                )
                corrections = {
                    "M0_NOMINAL": corr0,
                    "M1_LINEAR": corr1,
                    "M2_CNN": corr2,
                }
                measurement = base.measurement_from_row(row)
                step_by_model = {
                    name: kf_step(
                        filters[name],
                        augmented=augmented,
                        Q=Q,
                        control=control,
                        measurement=measurement,
                        correction=corrections[name],
                        covariance_floor=args.covariance_floor,
                    )
                    for name in MODELS
                }

            for name in MODELS:
                step = step_by_model[name]
                predicted = step["predicted"]
                posterior = step["posterior"]
                pred_error = base.state_error(predicted, truth)
                post_error = base.state_error(posterior, truth)
                nees = base.safe_nees(post_error, step["P_post"])
                innovation = step["innovation"]

                out: dict[str, Any] = {
                    "model": name,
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
                    "delta_control_input": (control - previous_control) if i > 0 else float("nan"),
                    "nis": step["nis"],
                    "nees": nees,
                    "innovation_nll": step["nll"],
                    "innovation_gyro": float(innovation[0]),
                    "innovation_encoder_velocity": float(innovation[1]),
                    "innovation_vision_position": float(innovation[2]),
                    "innovation_vision_velocity": float(innovation[3]),
                    "cnn_history_available": int(i >= int(checkpoint["history"])),
                }
                for j, state_name in enumerate(CANONICAL_STATE_NAMES):
                    out[f"applied_correction_{state_name}"] = float(step["correction"][j])
                base.append_state_columns(out, "pred", predicted)
                base.append_state_columns(out, "kf", posterior)
                base.append_state_columns(out, "true", truth)
                base.append_state_columns(out, "pred_error", pred_error)
                base.append_state_columns(out, "error", post_error)
                out.update(base.covariance_row("pred", step["P_pred"]))
                out.update(base.covariance_row("kf", step["P_post"]))
                rows.append(out)

    return pd.DataFrame(rows)


def subset_for_window(frame: pd.DataFrame, window: str) -> pd.DataFrame:
    if window == "overall":
        return frame
    if window == "first_5_ms":
        return frame[frame["command_changed"] == 1]
    if window == "onset_0_50_ms":
        return frame[frame["command_phase"] == "onset_0_50_ms"]
    if window == "recovery_50_100_ms":
        return frame[frame["command_phase"] == "recovery_50_100_ms"]
    if window == "steady_after_100_ms":
        return frame[frame["command_phase"] == "steady_after_100_ms"]
    raise KeyError(window)


def summarize_model(frame: pd.DataFrame, warmup_steps: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    state_rows: list[dict[str, Any]] = []
    consistency_rows: list[dict[str, Any]] = []

    for model_name in MODELS:
        model_df = frame[
            (frame["model"] == model_name)
            & (frame["episode_row"] >= warmup_steps)
            & (frame["is_initial_row"] == 0)
        ].copy()
        if model_df.empty:
            raise ValueError(f"No evaluation rows remain for {model_name}")

        for window in WINDOWS:
            subset = subset_for_window(model_df, window)
            state_metrics = held.state_metrics(subset)
            consistency = held.consistency_metrics(subset)
            for state, values in state_metrics.items():
                state_rows.append({"model": model_name, "window": window, "state": state, **values})
            flat: dict[str, Any] = {
                "model": model_name,
                "window": window,
                "episodes_with_samples": int(subset["episode"].nunique()) if len(subset) else 0,
            }
            for key, value in consistency.items():
                if isinstance(value, dict):
                    for subkey, subvalue in value.items():
                        flat[f"{key}__{subkey}"] = subvalue
                else:
                    flat[key] = value
            consistency_rows.append(flat)

    return pd.DataFrame(state_rows), pd.DataFrame(consistency_rows)


def pairwise_ratios(state_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for window in WINDOWS:
        for state in CANONICAL_STATE_NAMES:
            subset = state_df[(state_df["window"] == window) & (state_df["state"] == state)]
            values = {row["model"]: float(row["rmse"]) for _, row in subset.iterrows()}
            if all(name in values for name in MODELS):
                rows.append(
                    {
                        "window": window,
                        "state": state,
                        "rmse_M0": values["M0_NOMINAL"],
                        "rmse_M1": values["M1_LINEAR"],
                        "rmse_M2": values["M2_CNN"],
                        "M2_over_M1": values["M2_CNN"] / values["M1_LINEAR"] if values["M1_LINEAR"] > 0 else np.nan,
                        "M2_over_M0": values["M2_CNN"] / values["M0_NOMINAL"] if values["M0_NOMINAL"] > 0 else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def compact_summary(state_df: pd.DataFrame, cons_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name in MODELS:
        for window in WINDOWS:
            s = state_df[(state_df["model"] == model_name) & (state_df["window"] == window)]
            c = cons_df[(cons_df["model"] == model_name) & (cons_df["window"] == window)]
            if c.empty:
                continue
            row = c.iloc[0]
            rmse_map = {r["state"]: float(r["rmse"]) for _, r in s.iterrows()}
            rows.append(
                {
                    "model": model_name,
                    "window": window,
                    "n_rows": int(row.get("n_rows", 0)),
                    "nis_mean": row.get("nis_mean", np.nan),
                    "nees_mean": row.get("nees_mean", np.nan),
                    "innovation_joint_95_coverage": row.get("innovation_joint_95_coverage", np.nan),
                    "state_joint_95_coverage": row.get("state_joint_95_coverage", np.nan),
                    **{f"rmse__{k}": v for k, v in rmse_map.items()},
                }
            )
    return pd.DataFrame(rows)


def print_summary(compact: pd.DataFrame, ratios: pd.DataFrame, tolerance: float) -> dict[str, Any]:
    print("\n=== Validation KF integration summary ===")
    print("Q/R are identical for M0, M1, M2; only mean correction changes.\n")

    for window in WINDOWS:
        print(f"[{window}]")
        block = compact[compact["window"] == window]
        for model_name in MODELS:
            r = block[block["model"] == model_name]
            if r.empty:
                continue
            x = r.iloc[0]
            print(
                f"  {model_name:10s} NIS={float(x['nis_mean']):8.4f} | "
                f"NEES={float(x['nees_mean']):8.4f} | "
                f"state95={float(x['state_joint_95_coverage']):.4f}"
            )
        ratio_block = ratios[ratios["window"] == window]
        if not ratio_block.empty:
            mean_ratio = float(ratio_block["M2_over_M1"].mean())
            max_ratio = float(ratio_block["M2_over_M1"].max())
            print(f"  CNN/LINEAR state-RMSE ratio: mean={mean_ratio:.4f}, max={max_ratio:.4f}")
        print()

    steady = ratios[ratios["window"] == "steady_after_100_ms"]
    onset = ratios[ratios["window"] == "onset_0_50_ms"]
    first5 = ratios[ratios["window"] == "first_5_ms"]
    steady_max = float(steady["M2_over_M1"].max()) if len(steady) else float("nan")
    onset_mean = float(onset["M2_over_M1"].mean()) if len(onset) else float("nan")
    first5_mean = float(first5["M2_over_M1"].mean()) if len(first5) else float("nan")

    cnn_steady = compact[(compact["model"] == "M2_CNN") & (compact["window"] == "steady_after_100_ms")]
    cnn_first5 = compact[(compact["model"] == "M2_CNN") & (compact["window"] == "first_5_ms")]
    steady_nees = float(cnn_steady.iloc[0]["nees_mean"]) if len(cnn_steady) else float("nan")
    first5_nees = float(cnn_first5.iloc[0]["nees_mean"]) if len(cnn_first5) else float("nan")

    steady_safe = bool(np.isfinite(steady_max) and steady_max <= 1.0 + tolerance)
    onset_better = bool(np.isfinite(onset_mean) and onset_mean < 1.0)
    first5_not_worse = bool(np.isfinite(first5_mean) and first5_mean <= 1.05)
    covariance_reasonable = bool(
        np.isfinite(steady_nees)
        and np.isfinite(first5_nees)
        and 4.0 <= steady_nees <= 8.0
        and 3.0 <= first5_nees <= 9.0
    )
    pass_flag = steady_safe and onset_better and first5_not_worse and covariance_reasonable

    print("Decision-oriented checks (diagnostic, not a statistical proof):")
    print(f"  steady max CNN/LINEAR RMSE ratio <= {1+tolerance:.3f}: {steady_safe} ({steady_max:.4f})")
    print(f"  onset 0-50 ms mean CNN/LINEAR RMSE ratio < 1     : {onset_better} ({onset_mean:.4f})")
    print(f"  first-5-ms mean CNN/LINEAR RMSE ratio <= 1.05    : {first5_not_worse} ({first5_mean:.4f})")
    print(f"  CNN NEES remains broadly reasonable              : {covariance_reasonable} (steady={steady_nees:.3f}, first5={first5_nees:.3f})")
    print(f"  => CNN-KF validation candidate PASS               : {pass_flag}")

    return {
        "steady_max_rmse_ratio_M2_over_M1": steady_max,
        "onset_mean_rmse_ratio_M2_over_M1": onset_mean,
        "first5_mean_rmse_ratio_M2_over_M1": first5_mean,
        "cnn_steady_nees": steady_nees,
        "cnn_first5_nees": first5_nees,
        "steady_safe": steady_safe,
        "onset_better": onset_better,
        "first5_not_worse": first5_not_worse,
        "covariance_reasonable": covariance_reasonable,
        "pass": pass_flag,
    }


def main() -> None:
    args = parse_args()
    validate_args(args)
    device = choose_device(args.device)

    checkpoint_path = args.cnn_checkpoint.expanduser().resolve()
    cnn_model, checkpoint = load_checkpoint(checkpoint_path, device)
    setup = load_setup(args, checkpoint)

    if args.warmup_steps < int(checkpoint["history"]):
        print(
            f"WARNING: warmup={args.warmup_steps} < CNN history={checkpoint['history']}; "
            "some scored rows may not have a full CNN history."
        )

    print("=== Frozen CNN -> KF validation integration ===")
    print(f"split source         : {setup['split_source']}")
    print(f"validation episodes  : {setup['split']['val']}")
    print(f"test episodes        : {setup['split']['test']} (NOT REPLAYED)")
    print(f"CNN checkpoint       : {checkpoint_path}")
    print(f"CNN best epoch       : {checkpoint.get('best_epoch')}")
    print(f"history              : {checkpoint['history']} samples ({float(checkpoint['history']) * float(checkpoint['dt']) * 1000.0:.1f} ms)")
    print(f"device               : {device}")
    print("M0                   : nominal affine KF")
    print("M1                   : gated delta-u linear correction")
    print("M2                   : causal CNN residual correction")
    print("Q                    : baseline, frozen for all models")
    print("R                    : baseline, frozen for all models")
    print("causality            : CNN sensor history ends at k-1; z[k] only enters KF update")

    replay = replay_validation(setup, checkpoint, cnn_model, args, device)
    state_df, cons_df = summarize_model(replay, args.warmup_steps)
    ratios = pairwise_ratios(state_df)
    compact = compact_summary(state_df, cons_df)
    decision = print_summary(compact, ratios, args.steady_rmse_tolerance)

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    replay.to_csv(out_dir / "validation_kf_replay.csv", index=False)
    state_df.to_csv(out_dir / "validation_kf_state_metrics.csv", index=False)
    cons_df.to_csv(out_dir / "validation_kf_consistency_metrics.csv", index=False)
    ratios.to_csv(out_dir / "validation_kf_pairwise_rmse_ratios.csv", index=False)
    compact.to_csv(out_dir / "validation_kf_compact_summary.csv", index=False)

    report = {
        "purpose": "validation-only estimator-level integration of frozen residual CNN",
        "models": {
            "M0_NOMINAL": "affine KF, no mean correction",
            "M1_LINEAR": "affine KF + gated D*delta_u mean correction",
            "M2_CNN": "affine KF + causal CNN mean residual correction",
        },
        "q_policy": "same frozen baseline Q for all three models",
        "r_policy": "same frozen baseline R for all three models",
        "cnn_checkpoint": str(checkpoint_path),
        "cnn_history": int(checkpoint["history"]),
        "cnn_target_names": [str(x) for x in checkpoint["target_names"]],
        "split": setup["split"],
        "split_source": setup["split_source"],
        "test_replayed": False,
        "validation_decision": decision,
    }
    (out_dir / "cnn_kf_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nSaved:")
    for name in (
        "validation_kf_replay.csv",
        "validation_kf_state_metrics.csv",
        "validation_kf_consistency_metrics.csv",
        "validation_kf_pairwise_rmse_ratios.csv",
        "validation_kf_compact_summary.csv",
        "cnn_kf_validation_report.json",
    ):
        print(f"  - {out_dir / name}")

    print("\nInterpretation rule:")
    print("  * If M2 improves onset/recovery RMSE over M1 without degrading steady RMSE/NEES, freeze this CNN architecture.")
    print("  * Do NOT tune Q/R in this comparison; otherwise CNN mean-correction value is confounded with covariance tuning.")
    print("  * Only after validation succeeds should you run an untouched final-test evaluator or move to randomized-plant training.")


if __name__ == "__main__":
    main()
