#!/usr/bin/env python3
"""Train a causal 1D CNN to predict nominal-model process residuals.

Research role
-------------
This is intentionally the FIRST learning baseline after affine-KF
characterization.  The network does NOT directly output P or S and does not
change R.  Instead, it learns the mean process-model mismatch

    r[k] = x_true[k] - f_nominal(x_true[k-1], u[k])

from a causal history of raw measurements (ending at k-1) plus current control
context.  P and S should remain outputs of the KF/UKF recursion.

By default the CNN predicts five residual components:

    [position, velocity, pitch, pitch_rate, slip]

Gyro-bias residual is omitted because it was essentially zero in the nominal
simulation analysis.

Leakage policy
--------------
* TRAIN episodes: fit normalization statistics and CNN weights.
* VALIDATION episodes: early stopping and model comparison only.
* TEST episodes: never loaded into a training/evaluation sample.

Causality
---------
For transition k-1 -> k, the temporal CNN sees sensor rows only through k-1.
Current interval control u[k], delta-u[k], speed command, and delta command are
provided as a separate context vector because they are known before/during the
prediction interval.  Current measurement z[k] is NOT used to predict r[k].

The validation report compares three mean-correction baselines:

    ZERO   : no process mean correction
    LINEAR : existing gated delta-u correction
    CNN    : learned temporal CNN residual correction

Typical use
-----------
python3 scripts/train_cnn_process_residual.py \
  --identification-report \
    models/nominal_dynamics_torque_aligned_v002/identification_report.json \
  --model \
    models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \
  --correction-model \
    models/onset_correction_v002/onset_residual_correction.npz \
  --out-dir models/cnn_process_residual_v001 \
  --history 32 \
  --epochs 100 \
  --batch-size 512

Dependencies
------------
    numpy pandas torch matplotlib

Repository dependencies expected in scripts/
--------------------------------------------
    replay_affine_kf_torque_v1.py
    evaluate_affine_kf_heldout_test.py
    onset_correction_core.py
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    import replay_affine_kf_torque_v1 as base
    import evaluate_affine_kf_heldout_test as held
    from onset_correction_core import (
        CANONICAL_STATE_NAMES,
        load_correction_model,
        wrap_to_pi,
    )
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "Place this script in the repository scripts/ directory together with "
        "replay_affine_kf_torque_v1.py, evaluate_affine_kf_heldout_test.py, "
        "and onset_correction_core.py."
    ) from exc


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_SEQUENCE_FEATURES = (
    # Raw IMU / wheel / vision measurements only.  No ground truth here.
    "gyro_y_meas_rad_s",
    "acc_x_meas_m_s2",
    "acc_z_meas_m_s2",
    "enc_l_vel_meas_rad_s",
    "enc_r_vel_meas_rad_s",
    "enc_forward_vel_meas_m_s",
    "vision_forward_position_meas_m",
    "vision_forward_velocity_meas_m_s",
)

# The context variables are derived at runtime and are available causally for
# the k-1 -> k prediction interval.
DEFAULT_CONTEXT_NAMES = (
    "control_input",
    "previous_control_input",
    "delta_control_input",
    "speed_setpoint_m_s",
    "delta_speed_setpoint_m_s",
)

DEFAULT_TARGET_NAMES = (
    "position_m",
    "velocity_m_s",
    "pitch_rad",
    "pitch_rate_rad_s",
    "slip_error_m_s",
)

TARGET_TO_STATE_INDEX = {
    "position_m": 0,
    "velocity_m_s": 1,
    "pitch_rad": 2,
    "pitch_rate_rad_s": 3,
    "gyro_bias_rad_s": 4,
    "slip_error_m_s": 5,
}


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------


def comma_list(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def int_list(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError("Expected positive comma-separated integers.")
    return values


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a causal temporal 1D CNN on nominal process residual labels."
    )
    p.add_argument("--identification-report", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--correction-model", required=True, type=Path)
    p.add_argument("--csv", nargs="+", type=Path, default=None)
    p.add_argument("--out-dir", required=True, type=Path)

    p.add_argument(
        "--sequence-features",
        default=",".join(DEFAULT_SEQUENCE_FEATURES),
        help="Comma-separated raw sensor columns used by the temporal CNN.",
    )
    p.add_argument(
        "--targets",
        default=",".join(DEFAULT_TARGET_NAMES),
        help=(
            "Residual targets to predict. Supported: "
            + ",".join(TARGET_TO_STATE_INDEX)
        ),
    )
    p.add_argument("--history", type=int, default=32, help="Past sensor samples ending at k-1.")
    p.add_argument("--warmup-steps", type=int, default=50)

    # Exact split reconstruction for older identification reports.
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--allow-unverified-split", action="store_true")

    # Command phase labels.
    p.add_argument("--command-columns", default="speed_setpoint_m_s")
    p.add_argument("--command-change-tolerance", type=float, default=1.0e-12)
    p.add_argument("--onset-end-ms", type=float, default=50.0)
    p.add_argument("--recovery-end-ms", type=float, default=100.0)

    # CNN architecture.
    p.add_argument("--channels", type=int_list, default=[64, 128, 128])
    p.add_argument("--kernel-size", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--head-hidden", type=int, default=128)

    # Optimization.
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--min-delta", type=float, default=1.0e-5)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--loss", choices=["mse", "huber"], default="huber")
    p.add_argument("--huber-beta", type=float, default=1.0)

    # Residual events are very sparse.  These are LOSS weights, not dataset
    # duplication.  They stop a network from winning by predicting zero only.
    p.add_argument("--weight-first5", type=float, default=50.0)
    p.add_argument("--weight-onset", type=float, default=8.0)
    p.add_argument("--weight-recovery", type=float, default=2.0)
    p.add_argument("--weight-steady", type=float, default=1.0)
    p.add_argument("--weight-other", type=float, default=1.0)

    p.add_argument("--save-validation-predictions", action="store_true")
    return p.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.history < 2:
        raise ValueError("--history must be >= 2.")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0.")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive.")
    if args.kernel_size < 1 or args.kernel_size % 2 == 0:
        raise ValueError("--kernel-size must be a positive odd integer.")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be in [0,1).")
    if args.lr <= 0.0 or args.weight_decay < 0.0:
        raise ValueError("Invalid optimizer settings.")
    if args.onset_end_ms <= 0.0 or args.recovery_end_ms <= args.onset_end_ms:
        raise ValueError("Require 0 < onset-end-ms < recovery-end-ms.")
    for name in (
        "weight_first5",
        "weight_onset",
        "weight_recovery",
        "weight_steady",
        "weight_other",
    ):
        value = float(getattr(args, name))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"--{name.replace('_','-')} must be finite and > 0.")


# ---------------------------------------------------------------------------
# Reproducibility / normalization
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, axis: tuple[int, ...] | int = 0) -> "Standardizer":
        values = np.asarray(values, dtype=np.float64)
        mean = np.mean(values, axis=axis)
        std = np.std(values, axis=axis)
        std = np.where(std < 1.0e-8, 1.0, std)
        return cls(mean=np.asarray(mean, dtype=np.float32), std=np.asarray(std, dtype=np.float32))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


# ---------------------------------------------------------------------------
# Data construction
# ---------------------------------------------------------------------------


@dataclass
class ResidualSamples:
    sequence: np.ndarray          # [N, C, T]
    context: np.ndarray           # [N, K]
    target: np.ndarray            # [N, D]
    linear_prediction: np.ndarray # [N, D]
    weight: np.ndarray            # [N]
    episode: np.ndarray           # object strings
    control_step: np.ndarray
    time_s: np.ndarray
    phase: np.ndarray             # object strings
    command_changed: np.ndarray
    delta_control: np.ndarray

    def __len__(self) -> int:
        return int(len(self.target))


def phase_name(command_phase: str, changed: bool) -> str:
    if changed:
        return "first_5_ms"
    if command_phase == "onset_0_50_ms":
        return "remaining_10_50_ms"
    if command_phase == "recovery_50_100_ms":
        return "recovery_50_100_ms"
    if command_phase == "steady_after_100_ms":
        return "steady_after_100_ms"
    return "other"


def phase_weight(name: str, args: argparse.Namespace) -> float:
    return {
        "first_5_ms": args.weight_first5,
        "remaining_10_50_ms": args.weight_onset,
        "recovery_50_100_ms": args.weight_recovery,
        "steady_after_100_ms": args.weight_steady,
        "other": args.weight_other,
    }.get(name, args.weight_other)


def target_control(group: pd.DataFrame, index: int, column: str, alignment: str) -> float:
    source = index if alignment == "end-row" else index - 1
    if source < 0 or source >= len(group):
        return float("nan")
    return float(group.iloc[source][column])


def load_data_and_split(args: argparse.Namespace) -> dict[str, Any]:
    report_path = args.identification_report.expanduser().resolve()
    report = held.load_report(report_path)

    if args.csv:
        csv_paths = [p.expanduser().resolve() for p in args.csv]
    else:
        raw_paths = report.get("input_csv")
        if not isinstance(raw_paths, list) or not raw_paths:
            raise ValueError("identification_report.json has no input_csv list; pass --csv.")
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

    train_df = all_df[all_df["episode"].isin(split["train"])].copy()
    val_df = all_df[all_df["episode"].isin(split["val"])].copy()
    if train_df.empty or val_df.empty:
        raise ValueError(f"Empty split: train={len(train_df)}, validation={len(val_df)}")

    identified = base.load_identified_model(args.model.expanduser().resolve())
    correction = load_correction_model(args.correction_model.expanduser().resolve())
    A4, B4, c4, _, _ = base.reorder_identified_model(identified)

    control_column = base.choose_control_column(
        all_df,
        model_control_name=identified.control_names[0],
        explicit=correction.control_column,
    )
    alignment = base.resolve_control_alignment(correction.control_alignment, control_column)

    command_columns = comma_list(args.command_columns)
    if not command_columns:
        command_columns = list(correction.command_columns)
    if not command_columns:
        raise ValueError("No command columns were specified or stored in the correction model.")

    return {
        "report": report,
        "report_path": report_path,
        "csv_paths": csv_paths,
        "split": split,
        "split_source": split_source,
        "all_df": all_df,
        "train_df": train_df,
        "val_df": val_df,
        "identified": identified,
        "correction": correction,
        "A4": A4,
        "B4": B4,
        "c4": c4,
        "control_column": control_column,
        "alignment": alignment,
        "command_columns": command_columns,
    }


def check_columns(
    df: pd.DataFrame,
    sequence_features: Sequence[str],
    control_column: str,
    command_columns: Sequence[str],
) -> None:
    required = {
        "episode",
        "time_s",
        control_column,
        *sequence_features,
        *command_columns,
        *base.TRUTH_COLUMNS,
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError("Dataset is missing required CNN columns:\n  - " + "\n  - ".join(missing))


def build_samples(
    df: pd.DataFrame,
    sequence_features: Sequence[str],
    target_names: Sequence[str],
    history: int,
    warmup_steps: int,
    A4: np.ndarray,
    B4: np.ndarray,
    c4: np.ndarray,
    slip_phi: float,
    correction: Any,
    control_column: str,
    alignment: str,
    command_columns: Sequence[str],
    args: argparse.Namespace,
) -> ResidualSamples:
    target_indices = [TARGET_TO_STATE_INDEX[name] for name in target_names]

    seq_rows: list[np.ndarray] = []
    ctx_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    linear_rows: list[np.ndarray] = []
    weights: list[float] = []
    episodes: list[str] = []
    steps: list[int] = []
    times: list[float] = []
    phases_out: list[str] = []
    changed_out: list[int] = []
    du_out: list[float] = []

    onset_end_s = args.onset_end_ms / 1000.0
    recovery_end_s = args.recovery_end_ms / 1000.0

    sort_cols = ["episode", "control_step"] if "control_step" in df.columns else ["episode", "time_s"]
    df = df.sort_values(sort_cols)

    for episode, group in df.groupby("episode", sort=False):
        group = group.reset_index(drop=True)
        if len(group) <= history:
            continue

        command_phase, _elapsed, changed = held.command_phase_labels(
            group,
            command_columns=command_columns,
            command_tolerance=args.command_change_tolerance,
            onset_end_s=onset_end_s,
            recovery_end_s=recovery_end_s,
        )

        sensor_array = group[list(sequence_features)].to_numpy(dtype=np.float32)
        if not np.isfinite(sensor_array).all():
            raise ValueError(f"NaN/Inf in sequence features for episode {episode}")

        first_usable = max(history, warmup_steps, 1)
        for i in range(first_usable, len(group)):
            prev = group.iloc[i - 1]
            cur = group.iloc[i]

            # Strict causal sensor history: [i-history, ..., i-1].
            seq = sensor_array[i - history : i].T  # [C,T]

            u = target_control(group, i, control_column, alignment)
            u_prev = target_control(group, i - 1, control_column, alignment)
            if not np.isfinite(u_prev):
                u_prev = u
            du = float(u - u_prev)

            speed_cmd = float(cur["speed_setpoint_m_s"]) if "speed_setpoint_m_s" in group.columns else 0.0
            prev_speed_cmd = float(prev["speed_setpoint_m_s"]) if "speed_setpoint_m_s" in group.columns else speed_cmd
            delta_speed = speed_cmd - prev_speed_cmd
            context = np.asarray([u, u_prev, du, speed_cmd, delta_speed], dtype=np.float32)

            x_prev = base.truth_from_row(prev)
            x_cur = base.truth_from_row(cur)

            pred4 = A4 @ x_prev[:4] + B4.reshape(4, -1) @ np.asarray([u]) + c4
            pred4 = np.asarray(pred4, dtype=float).reshape(4)
            pred4[2] = float(wrap_to_pi(pred4[2]))

            residual6 = np.zeros(6, dtype=float)
            residual6[:4] = x_cur[:4] - pred4
            residual6[2] = float(wrap_to_pi(residual6[2]))
            residual6[4] = float(x_cur[4] - x_prev[4])
            residual6[5] = float(x_cur[5] - slip_phi * x_prev[5])

            gate = bool(changed[i])
            linear6 = correction.correction_vector(du, gate)

            p_name = phase_name(str(command_phase[i]), gate)

            seq_rows.append(seq.astype(np.float32))
            ctx_rows.append(context)
            y_rows.append(residual6[target_indices].astype(np.float32))
            linear_rows.append(linear6[target_indices].astype(np.float32))
            weights.append(float(phase_weight(p_name, args)))
            episodes.append(str(episode))
            steps.append(int(cur["control_step"]) if "control_step" in group.columns else i)
            times.append(float(cur["time_s"]))
            phases_out.append(p_name)
            changed_out.append(int(gate))
            du_out.append(du)

    if not seq_rows:
        raise ValueError("No CNN samples were constructed. Check history/warmup/dataset.")

    return ResidualSamples(
        sequence=np.stack(seq_rows).astype(np.float32),
        context=np.stack(ctx_rows).astype(np.float32),
        target=np.stack(y_rows).astype(np.float32),
        linear_prediction=np.stack(linear_rows).astype(np.float32),
        weight=np.asarray(weights, dtype=np.float32),
        episode=np.asarray(episodes, dtype=object),
        control_step=np.asarray(steps, dtype=np.int64),
        time_s=np.asarray(times, dtype=np.float64),
        phase=np.asarray(phases_out, dtype=object),
        command_changed=np.asarray(changed_out, dtype=np.int8),
        delta_control=np.asarray(du_out, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Torch dataset / network
# ---------------------------------------------------------------------------


class ResidualDataset(Dataset):
    def __init__(
        self,
        samples: ResidualSamples,
        seq_scaler: Standardizer,
        ctx_scaler: Standardizer,
        y_scaler: Standardizer,
    ) -> None:
        # seq scaler is [C]; broadcast across T.
        seq = (
            samples.sequence
            - seq_scaler.mean[None, :, None]
        ) / seq_scaler.std[None, :, None]
        ctx = ctx_scaler.transform(samples.context)
        y = y_scaler.transform(samples.target)

        self.seq = torch.from_numpy(seq.astype(np.float32))
        self.ctx = torch.from_numpy(ctx.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))
        self.weight = torch.from_numpy(samples.weight.astype(np.float32))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return self.seq[index], self.ctx[index], self.y[index], self.weight[index]


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        groups = 8 if out_channels % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TemporalCNNResidual(nn.Module):
    def __init__(
        self,
        sequence_channels: int,
        context_dim: int,
        output_dim: int,
        channels: Sequence[int],
        kernel_size: int,
        dropout: float,
        head_hidden: int,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        prev = sequence_channels
        for i, ch in enumerate(channels):
            blocks.append(
                ConvBlock(
                    prev,
                    ch,
                    kernel_size=kernel_size,
                    dilation=2 ** min(i, 3),
                    dropout=dropout,
                )
            )
            prev = ch
        self.encoder = nn.Sequential(*blocks)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        encoded_dim = 2 * prev
        self.head = nn.Sequential(
            nn.Linear(encoded_dim + context_dim, head_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, output_dim),
        )

    def forward(self, sequence: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        h = self.encoder(sequence)
        avg = self.avg_pool(h).squeeze(-1)
        mx = self.max_pool(h).squeeze(-1)
        features = torch.cat([avg, mx, context], dim=1)
        return self.head(features)


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def weighted_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    sample_weight: torch.Tensor,
    loss_name: str,
    huber_beta: float,
) -> torch.Tensor:
    if loss_name == "mse":
        per_element = torch.square(prediction - target)
    else:
        per_element = torch.nn.functional.smooth_l1_loss(
            prediction,
            target,
            reduction="none",
            beta=huber_beta,
        )
    per_sample = per_element.mean(dim=1)
    # Normalize weights so loss scale does not depend on the CLI magnitudes.
    w = sample_weight / torch.clamp(sample_weight.mean(), min=1.0e-12)
    return torch.mean(per_sample * w)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    count = 0

    for seq, ctx, y, weight in loader:
        seq = seq.to(device)
        ctx = ctx.to(device)
        y = y.to(device)
        weight = weight.to(device)

        with torch.set_grad_enabled(training):
            pred = model(seq, ctx)
            loss = weighted_loss(pred, y, weight, args.loss, args.huber_beta)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

        bs = len(y)
        total += float(loss.item()) * bs
        count += bs

    return total / max(count, 1)


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    y_scaler: Standardizer,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    for seq, ctx, _y, _weight in loader:
        pred_norm = model(seq.to(device), ctx.to(device)).cpu().numpy()
        outputs.append(y_scaler.inverse(pred_norm).astype(np.float32))
    return np.concatenate(outputs, axis=0)


def phase_masks(samples: ResidualSamples) -> dict[str, np.ndarray]:
    return {
        "overall": np.ones(len(samples), dtype=bool),
        "first_5_ms": samples.phase == "first_5_ms",
        "remaining_10_50_ms": samples.phase == "remaining_10_50_ms",
        "recovery_50_100_ms": samples.phase == "recovery_50_100_ms",
        "steady_after_100_ms": samples.phase == "steady_after_100_ms",
    }


def metric_rows(
    samples: ResidualSamples,
    predictions: dict[str, np.ndarray],
    target_names: Sequence[str],
    target_scale: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    masks = phase_masks(samples)
    truth = samples.target.astype(np.float64)
    target_scale = np.asarray(target_scale, dtype=float)

    for model_name, pred in predictions.items():
        pred = np.asarray(pred, dtype=np.float64)
        for phase, mask in masks.items():
            if not np.any(mask):
                continue
            error = pred[mask] - truth[mask]
            rmse = np.sqrt(np.mean(np.square(error), axis=0))
            mae = np.mean(np.abs(error), axis=0)
            nrmse = rmse / np.maximum(target_scale, 1.0e-12)
            for j, target in enumerate(target_names):
                rows.append(
                    {
                        "model": model_name,
                        "phase": phase,
                        "target": target,
                        "n": int(np.sum(mask)),
                        "rmse": float(rmse[j]),
                        "mae": float(mae[j]),
                        "normalized_rmse_by_train_std": float(nrmse[j]),
                    }
                )
            rows.append(
                {
                    "model": model_name,
                    "phase": phase,
                    "target": "__mean_normalized__",
                    "n": int(np.sum(mask)),
                    "rmse": float("nan"),
                    "mae": float("nan"),
                    "normalized_rmse_by_train_std": float(np.mean(nrmse)),
                }
            )
    return pd.DataFrame(rows)


def print_validation_summary(metrics: pd.DataFrame) -> None:
    print("\nValidation residual prediction summary")
    print("(mean normalized RMSE across output states; lower is better)")
    pivot = metrics[metrics["target"].eq("__mean_normalized__")].pivot(
        index="phase", columns="model", values="normalized_rmse_by_train_std"
    )
    order = [
        "overall",
        "first_5_ms",
        "remaining_10_50_ms",
        "recovery_50_100_ms",
        "steady_after_100_ms",
    ]
    pivot = pivot.reindex([x for x in order if x in pivot.index])
    print(pivot.round(4).to_string())

    if "CNN" in pivot.columns and "LINEAR" in pivot.columns:
        for phase in ("overall", "first_5_ms", "steady_after_100_ms"):
            if phase in pivot.index:
                linear = float(pivot.loc[phase, "LINEAR"])
                cnn = float(pivot.loc[phase, "CNN"])
                ratio = cnn / linear if linear > 0.0 else float("nan")
                print(f"  CNN/LINEAR {phase:>20s}: {ratio:.4f}")


def save_prediction_csv(
    path: Path,
    samples: ResidualSamples,
    target_names: Sequence[str],
    predictions: dict[str, np.ndarray],
) -> None:
    frame = pd.DataFrame(
        {
            "episode": samples.episode,
            "control_step": samples.control_step,
            "time_s": samples.time_s,
            "phase": samples.phase,
            "command_changed": samples.command_changed,
            "delta_control_input": samples.delta_control,
        }
    )
    for j, target in enumerate(target_names):
        frame[f"target__{target}"] = samples.target[:, j]
        for model_name, pred in predictions.items():
            frame[f"pred_{model_name.lower()}__{target}"] = pred[:, j]
    frame.to_csv(path, index=False)


def save_training_plot(path: Path, history: list[dict[str, float]]) -> None:
    epochs = [row["epoch"] for row in history]
    train = [row["train_loss"] for row in history]
    val = [row["val_loss"] for row in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train, label="train")
    ax.plot(epochs, val, label="validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted normalized loss")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    validate_args(args)
    seed_everything(args.seed)

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sequence_features = comma_list(args.sequence_features)
    target_names = comma_list(args.targets)
    if not sequence_features:
        raise ValueError("--sequence-features is empty.")
    unknown_targets = sorted(set(target_names).difference(TARGET_TO_STATE_INDEX))
    if unknown_targets:
        raise ValueError(f"Unknown target names: {unknown_targets}")

    setup = load_data_and_split(args)
    check_columns(
        setup["all_df"],
        sequence_features,
        setup["control_column"],
        setup["command_columns"],
    )

    correction = setup["correction"]
    train_samples = build_samples(
        setup["train_df"],
        sequence_features,
        target_names,
        args.history,
        args.warmup_steps,
        setup["A4"],
        setup["B4"],
        setup["c4"],
        correction.slip_phi,
        correction,
        setup["control_column"],
        setup["alignment"],
        setup["command_columns"],
        args,
    )
    val_samples = build_samples(
        setup["val_df"],
        sequence_features,
        target_names,
        args.history,
        args.warmup_steps,
        setup["A4"],
        setup["B4"],
        setup["c4"],
        correction.slip_phi,
        correction,
        setup["control_column"],
        setup["alignment"],
        setup["command_columns"],
        args,
    )

    # Fit all normalization strictly on TRAIN.
    seq_scaler = Standardizer.fit(train_samples.sequence, axis=(0, 2))
    ctx_scaler = Standardizer.fit(train_samples.context, axis=0)
    y_scaler = Standardizer.fit(train_samples.target, axis=0)

    train_dataset = ResidualDataset(train_samples, seq_scaler, ctx_scaler, y_scaler)
    val_dataset = ResidualDataset(val_samples, seq_scaler, ctx_scaler, y_scaler)

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = choose_device(args.device)
    model = TemporalCNNResidual(
        sequence_channels=len(sequence_features),
        context_dim=len(DEFAULT_CONTEXT_NAMES),
        output_dim=len(target_names),
        channels=args.channels,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        head_hidden=args.head_hidden,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, args.patience // 3), min_lr=1.0e-6
    )

    print("=== Causal 1D CNN process-residual training ===")
    print(f"split source         : {setup['split_source']}")
    print(f"train episodes       : {len(setup['split']['train'])}")
    print(f"validation episodes  : {len(setup['split']['val'])}")
    print(f"test episodes        : {len(setup['split']['test'])} (UNTOUCHED)")
    print(f"train samples        : {len(train_samples):,}")
    print(f"validation samples   : {len(val_samples):,}")
    print(f"history              : {args.history} samples ({args.history * correction.dt * 1000.0:.1f} ms)")
    print(f"sequence features    : {sequence_features}")
    print(f"context              : {list(DEFAULT_CONTEXT_NAMES)}")
    print(f"targets              : {target_names}")
    print(f"device               : {device}")
    print("causality            : sensor window ends at k-1; current z[k] is not used")

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    train_history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, args, optimizer)
        val_loss = run_epoch(model, val_loader, device, args, optimizer=None)
        scheduler.step(val_loss)
        lr_now = float(optimizer.param_groups[0]["lr"])
        train_history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": lr_now,
            }
        )

        improved = val_loss < best_val - args.min_delta
        if improved:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        if epoch == 1 or epoch % 5 == 0 or improved:
            marker = " *" if improved else ""
            print(
                f"epoch {epoch:03d} | train={train_loss:.6g} | "
                f"val={val_loss:.6g} | lr={lr_now:.3g}{marker}"
            )

        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}.")
            break

    model.load_state_dict(best_state)

    # Deterministic validation prediction order.
    val_pred_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    cnn_prediction = predict(model, val_pred_loader, device, y_scaler)
    zero_prediction = np.zeros_like(val_samples.target)
    linear_prediction = val_samples.linear_prediction.copy()

    predictions = {
        "ZERO": zero_prediction,
        "LINEAR": linear_prediction,
        "CNN": cnn_prediction,
    }
    metrics = metric_rows(
        val_samples,
        predictions,
        target_names,
        target_scale=y_scaler.std,
    )
    metrics.to_csv(out_dir / "validation_residual_metrics.csv", index=False)
    print_validation_summary(metrics)

    history_df = pd.DataFrame(train_history)
    history_df.to_csv(out_dir / "training_history.csv", index=False)
    save_training_plot(out_dir / "training_curve.png", train_history)

    if args.save_validation_predictions:
        save_prediction_csv(
            out_dir / "validation_predictions.csv",
            val_samples,
            target_names,
            predictions,
        )

    phase_counts_train = pd.Series(train_samples.phase).value_counts().to_dict()
    phase_counts_val = pd.Series(val_samples.phase).value_counts().to_dict()

    checkpoint = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "architecture": {
            "type": "TemporalCNNResidual",
            "sequence_channels": len(sequence_features),
            "context_dim": len(DEFAULT_CONTEXT_NAMES),
            "output_dim": len(target_names),
            "channels": list(args.channels),
            "kernel_size": int(args.kernel_size),
            "dropout": float(args.dropout),
            "head_hidden": int(args.head_hidden),
        },
        "sequence_features": list(sequence_features),
        "context_names": list(DEFAULT_CONTEXT_NAMES),
        "target_names": list(target_names),
        "history": int(args.history),
        "dt": float(correction.dt),
        "slip_phi": float(correction.slip_phi),
        "control_column": setup["control_column"],
        "control_alignment": setup["alignment"],
        "command_columns": list(setup["command_columns"]),
        "sequence_mean": seq_scaler.mean,
        "sequence_std": seq_scaler.std,
        "context_mean": ctx_scaler.mean,
        "context_std": ctx_scaler.std,
        "target_mean": y_scaler.mean,
        "target_std": y_scaler.std,
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_val),
        "split_source": setup["split_source"],
        "train_episode_ids": list(setup["split"]["train"]),
        "validation_episode_ids": list(setup["split"]["val"]),
        "test_episode_ids": list(setup["split"]["test"]),
        "causality": "sensor history through k-1; current u[k]/delta-u context; no z[k]",
    }
    torch.save(checkpoint, out_dir / "cnn_process_residual.pt")

    report = {
        "purpose": "causal temporal CNN mean process-residual baseline",
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_val),
        "device": str(device),
        "n_train_samples": len(train_samples),
        "n_validation_samples": len(val_samples),
        "history_samples": int(args.history),
        "history_seconds": float(args.history * correction.dt),
        "sequence_features": list(sequence_features),
        "context_names": list(DEFAULT_CONTEXT_NAMES),
        "target_names": list(target_names),
        "train_phase_counts": {str(k): int(v) for k, v in phase_counts_train.items()},
        "validation_phase_counts": {str(k): int(v) for k, v in phase_counts_val.items()},
        "loss_phase_weights": {
            "first_5_ms": args.weight_first5,
            "remaining_10_50_ms": args.weight_onset,
            "recovery_50_100_ms": args.weight_recovery,
            "steady_after_100_ms": args.weight_steady,
            "other": args.weight_other,
        },
        "split_source": setup["split_source"],
        "train_episode_ids": list(setup["split"]["train"]),
        "validation_episode_ids": list(setup["split"]["val"]),
        "test_episode_ids": list(setup["split"]["test"]),
        "test_used": False,
        "notes": [
            "CNN predicts mean process residual, not P/S directly.",
            "Current measurement z[k] is excluded from the predictor input to preserve predict-step causality.",
            "Validation compares zero, existing gated delta-u linear correction, and CNN correction.",
        ],
    }
    with open(out_dir / "cnn_training_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Compact target-wise first-5-ms comparison for immediate diagnosis.
    compact = metrics[
        metrics["phase"].isin(["first_5_ms", "steady_after_100_ms"])
        & ~metrics["target"].eq("__mean_normalized__")
    ][["model", "phase", "target", "rmse", "normalized_rmse_by_train_std"]]
    compact.to_csv(out_dir / "validation_target_comparison_compact.csv", index=False)

    print("\nSaved:")
    for name in (
        "cnn_process_residual.pt",
        "cnn_training_report.json",
        "training_history.csv",
        "training_curve.png",
        "validation_residual_metrics.csv",
        "validation_target_comparison_compact.csv",
    ):
        print(f"  - {out_dir / name}")
    if args.save_validation_predictions:
        print(f"  - {out_dir / 'validation_predictions.csv'}")

    print("\nDecision rule for the next step:")
    print("  1) CNN must beat ZERO on validation onset residuals.")
    print("  2) More importantly, CNN should beat the existing LINEAR delta-u correction.")
    print("  3) If it does not beat LINEAR on nominal data, do not force complexity; move to randomized-data training.")
    print("  4) Only after mean residual prediction is validated should a second head learn uncertainty/Q scaling.")


if __name__ == "__main__":
    main()
