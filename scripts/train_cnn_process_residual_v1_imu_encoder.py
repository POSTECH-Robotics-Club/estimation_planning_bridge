#!/usr/bin/env python3
"""
CNN v1: IMU(BMI088) + wheel encoders(AS5047P) + controller commands
for causal process-residual prediction.

Research intent
---------------
Train a temporal CNN in simulation using only signals that can also exist on the
real robot before D435i is introduced.

Default temporal sensor inputs
------------------------------
BMI088-equivalent:
    gyro_x_meas_rad_s
    gyro_y_meas_rad_s
    gyro_z_meas_rad_s
    acc_x_meas_m_s2
    acc_y_meas_m_s2
    acc_z_meas_m_s2

AS5047P/ODrive-equivalent wheel feedback:
    enc_l_vel_meas_rad_s
    enc_r_vel_meas_rad_s

Default current controller/context inputs
-----------------------------------------
    speed_setpoint_m_s
    lqr_motor_vel_cmd_rad_s
    ctrl_l_rad_s
    ctrl_r_rad_s

Default targets
---------------
    target_process_residual_velocity_m_s
    target_process_residual_pitch_rate_rad_s

Important causality convention
------------------------------
For target residual r_k associated with transition (k-1 -> k):
    sensor history = rows [k-H, ..., k-1]
    current context = row k command/setpoint

Thus the CNN never uses measurement row k to predict r_k.  This keeps the model
usable as a process-model correction / process-uncertainty predictor before the
measurement update.

Leakage policy
--------------
The default predictor set contains NO:
    vision_*
    state_*_true*
    target_*
    nominal_pred_*
    domain_*
    disturbance_* labels

Episode split
-------------
Default 200 episodes -> 140 train / 30 validation / 30 untouched test.
The test split is saved but NOT evaluated by this trainer.

Example
-------
python3 scripts/train_cnn_process_residual_v1_imu_encoder.py \
  --csv datasets/cnn_randomized_train_v001_process_residual.csv \
  --out-dir models/cnn_process_residual_v1_imu_encoder \
  --history 32 \
  --epochs 100 \
  --batch-size 512 \
  --device auto \
  --save-validation-predictions
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


DEFAULT_SEQUENCE_FEATURES = (
    # BMI088-equivalent 6-axis IMU
    "gyro_x_meas_rad_s",
    "gyro_y_meas_rad_s",
    "gyro_z_meas_rad_s",
    "acc_x_meas_m_s2",
    "acc_y_meas_m_s2",
    "acc_z_meas_m_s2",
    # AS5047P / ODrive wheel-speed feedback
    "enc_l_vel_meas_rad_s",
    "enc_r_vel_meas_rad_s",
)

DEFAULT_CONTEXT_FEATURES = (
    # Signals available from the controller itself
    "speed_setpoint_m_s",
    "lqr_motor_vel_cmd_rad_s",
    "ctrl_l_rad_s",
    "ctrl_r_rad_s",
)

DEFAULT_TARGETS = (
    "target_process_residual_velocity_m_s",
    "target_process_residual_pitch_rate_rad_s",
)

FORBIDDEN_PREFIXES = (
    "vision_",
    "state_",
    "target_",
    "nominal_pred_",
    "domain_",
)

FORBIDDEN_EXACT = {
    "disturbance_active",
    "is_fallen",
}


def split_csv(text: str) -> List[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train CNN v1 using only IMU + wheel encoder + controller signals."
    )
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)

    p.add_argument(
        "--sequence-features",
        default=",".join(DEFAULT_SEQUENCE_FEATURES),
        help="Comma-separated causal temporal sensor features.",
    )
    p.add_argument(
        "--context-features",
        default=",".join(DEFAULT_CONTEXT_FEATURES),
        help="Comma-separated current command/context features.",
    )
    p.add_argument(
        "--targets",
        default=",".join(DEFAULT_TARGETS),
        help="Comma-separated residual targets.",
    )

    p.add_argument("--history", type=int, default=32)
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--split-seed", type=int, default=2026)

    p.add_argument("--channels", default="64,128,128")
    p.add_argument("--kernel-size", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--head-hidden", type=int, default=128)

    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--min-delta", type=float, default=1e-5)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument(
        "--tail-quantile",
        type=float,
        default=0.95,
        help="Training-only target-magnitude quantile for optional tail weighting.",
    )
    p.add_argument(
        "--tail-weight",
        type=float,
        default=1.0,
        help="Weight for samples above --tail-quantile. Default 1.0 = disabled.",
    )
    p.add_argument("--save-validation-predictions", action="store_true")
    return p.parse_args()


def validate_args(a: argparse.Namespace) -> None:
    if a.history < 2:
        raise ValueError("--history must be >= 2")
    if not (0.0 < a.train_ratio < 1.0 and 0.0 < a.val_ratio < 1.0):
        raise ValueError("train/validation ratios must be in (0,1)")
    if a.train_ratio + a.val_ratio >= 1.0:
        raise ValueError("train-ratio + val-ratio must be < 1")
    if a.kernel_size < 1 or a.kernel_size % 2 == 0:
        raise ValueError("--kernel-size must be a positive odd integer")
    if not 0.0 <= a.dropout < 1.0:
        raise ValueError("--dropout must be in [0,1)")
    if a.epochs < 1 or a.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    if not 0.5 <= a.tail_quantile < 1.0:
        raise ValueError("--tail-quantile must be in [0.5,1)")
    if a.tail_weight <= 0:
        raise ValueError("--tail-weight must be > 0")


def reject_leakage(features: Sequence[str]) -> None:
    bad = []
    for name in features:
        if name in FORBIDDEN_EXACT or any(name.startswith(p) for p in FORBIDDEN_PREFIXES):
            bad.append(name)
    if bad:
        raise ValueError(
            "Predictor leakage detected. These columns are forbidden for CNN v1:\n  - "
            + "\n  - ".join(bad)
        )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        x = np.asarray(x, dtype=np.float64)
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean.astype(np.float32), std.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean


def make_episode_split(
    episode_ids: Sequence[str],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[str]]:
    ids = np.asarray(list(episode_ids), dtype=object)
    if len(ids) < 3:
        raise ValueError("Need at least 3 episodes")

    rng = np.random.default_rng(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = max(1, min(int(round(n * train_ratio)), n - 2))
    n_val = max(1, min(int(round(n * val_ratio)), n - n_train - 1))

    return {
        "train": [str(x) for x in ids[:n_train]],
        "val": [str(x) for x in ids[n_train:n_train + n_val]],
        "test": [str(x) for x in ids[n_train + n_val:]],
    }


@dataclass
class EpisodeArray:
    control_step: np.ndarray
    time_s: np.ndarray
    seq: np.ndarray
    ctx: np.ndarray
    target: np.ndarray
    disturbance_active: np.ndarray


def build_episode_arrays(
    df: pd.DataFrame,
    sequence_features: Sequence[str],
    context_features: Sequence[str],
    targets: Sequence[str],
) -> Dict[str, EpisodeArray]:
    out: Dict[str, EpisodeArray] = {}

    for ep, g in df.groupby("_episode_id", sort=False):
        sort_col = "control_step" if "control_step" in g.columns else "time_s"
        g = g.sort_values(sort_col).reset_index(drop=True)

        steps = (
            g["control_step"].to_numpy(np.int64)
            if "control_step" in g.columns
            else np.arange(len(g), dtype=np.int64)
        )
        disturbance = (
            g["disturbance_active"].to_numpy(np.int64)
            if "disturbance_active" in g.columns
            else np.zeros(len(g), dtype=np.int64)
        )

        out[str(ep)] = EpisodeArray(
            control_step=steps,
            time_s=g["time_s"].to_numpy(np.float64),
            seq=g[list(sequence_features)].to_numpy(np.float32),
            ctx=g[list(context_features)].to_numpy(np.float32),
            target=g[list(targets)].to_numpy(np.float32),
            disturbance_active=disturbance,
        )

    return out


class CausalResidualDataset(Dataset):
    def __init__(
        self,
        episodes: Dict[str, EpisodeArray],
        episode_ids: Sequence[str],
        history: int,
        seq_scaler: Standardizer,
        ctx_scaler: Standardizer,
        target_scaler: Standardizer,
        tail_threshold: float | None,
        tail_weight: float,
    ) -> None:
        self.episodes = episodes
        self.history = int(history)
        self.seq_scaler = seq_scaler
        self.ctx_scaler = ctx_scaler
        self.target_scaler = target_scaler
        self.tail_threshold = tail_threshold
        self.tail_weight = float(tail_weight)

        self.index: List[Tuple[str, int]] = []
        self.skipped_noncontiguous = 0

        for ep in episode_ids:
            arr = episodes[str(ep)]
            for i in range(self.history, len(arr.target)):
                # [k-H, ..., k-1, k] must be contiguous.
                step_window = arr.control_step[i - self.history:i + 1]
                if len(step_window) > 1 and not np.all(np.diff(step_window) == 1):
                    self.skipped_noncontiguous += 1
                    continue
                self.index.append((str(ep), i))

        if not self.index:
            raise ValueError("No valid CNN windows were generated")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        ep, i = self.index[idx]
        arr = self.episodes[ep]

        # Strictly causal sensor window. Target is at row k=i.
        seq = arr.seq[i - self.history:i]
        seq = self.seq_scaler.transform(seq).T.astype(np.float32)

        # Command for the transition ending at row k.
        ctx = self.ctx_scaler.transform(arr.ctx[i]).astype(np.float32)

        y = self.target_scaler.transform(arr.target[i]).astype(np.float32)

        weight = 1.0
        if self.tail_threshold is not None:
            if float(np.linalg.norm(y)) >= self.tail_threshold:
                weight = self.tail_weight

        meta = np.asarray(
            [
                arr.control_step[i],
                arr.time_s[i],
                arr.disturbance_active[i],
            ],
            dtype=np.float64,
        )

        return (
            torch.from_numpy(seq),
            torch.from_numpy(ctx),
            torch.from_numpy(y),
            torch.tensor(weight, dtype=torch.float32),
            ep,
            torch.from_numpy(meta),
        )


class TemporalCNNV1(nn.Module):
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

        blocks: List[nn.Module] = []
        in_ch = sequence_channels
        for out_ch in channels:
            blocks.extend(
                [
                    nn.Conv1d(
                        in_ch,
                        out_ch,
                        kernel_size=kernel_size,
                        padding=kernel_size // 2,
                    ),
                    nn.ReLU(),
                    nn.BatchNorm1d(out_ch),
                    nn.Dropout(dropout),
                ]
            )
            in_ch = out_ch

        self.temporal = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.head = nn.Sequential(
            nn.Linear(in_ch + context_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, output_dim),
        )

    def forward(self, seq: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.temporal(seq)
        h = self.pool(h).squeeze(-1)
        return self.head(torch.cat([h, ctx], dim=1))


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Sequence[str],
) -> Dict[str, dict]:
    out: Dict[str, dict] = {}

    for j, name in enumerate(target_names):
        yt = y_true[:, j]
        yp = y_pred[:, j]
        err = yp - yt

        sse = float(np.sum(err ** 2))
        sst = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = float(1.0 - sse / sst) if sst > 1e-20 else float("nan")

        out[name] = {
            "n": int(len(yt)),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))),
            "r2": r2,
            "target_std": float(np.std(yt)),
            "target_p95_abs": float(np.quantile(np.abs(yt), 0.95)),
            "target_p99_abs": float(np.quantile(np.abs(yt), 0.99)),
        }

    return out


def make_subset_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta: np.ndarray,
    target_names: Sequence[str],
) -> Dict[str, dict]:
    report: Dict[str, dict] = {
        "overall": regression_metrics(y_true, y_pred, target_names)
    }

    disturbance = meta[:, 2].astype(np.int64)
    for flag, label in [(0, "disturbance_inactive"), (1, "disturbance_active")]:
        mask = disturbance == flag
        if np.any(mask):
            report[label] = regression_metrics(
                y_true[mask],
                y_pred[mask],
                target_names,
            )

    # Tail subsets are target-specific.
    for q in (0.90, 0.95, 0.99):
        key = f"top_{int(round((1.0 - q) * 100))}pct_abs_target"
        report[key] = {}
        for j, name in enumerate(target_names):
            threshold = float(np.quantile(np.abs(y_true[:, j]), q))
            mask = np.abs(y_true[:, j]) >= threshold

            one = regression_metrics(
                y_true[mask, j:j + 1],
                y_pred[mask, j:j + 1],
                [name],
            )[name]
            one["threshold_abs"] = threshold
            report[key][name] = one

    return report


def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_scaler: Standardizer,
):
    model.eval()

    ys, preds, metas = [], [], []
    episodes: List[str] = []

    with torch.no_grad():
        for seq, ctx, y, _weight, eps, meta in loader:
            pred = model(
                seq.to(device, non_blocking=True),
                ctx.to(device, non_blocking=True),
            )

            ys.append(y.numpy())
            preds.append(pred.cpu().numpy())
            metas.append(meta.numpy())
            episodes.extend(list(eps))

    y_std = np.concatenate(ys, axis=0)
    p_std = np.concatenate(preds, axis=0)

    return (
        target_scaler.inverse(y_std),
        target_scaler.inverse(p_std),
        np.concatenate(metas, axis=0),
        episodes,
    )


def estimate_dt(df: pd.DataFrame, train_ids: Sequence[str]) -> float:
    vals = []
    for ep in train_ids[: min(len(train_ids), 20)]:
        g = df[df["_episode_id"] == str(ep)].sort_values("time_s")
        t = g["time_s"].to_numpy(np.float64)
        if len(t) > 1:
            d = np.diff(t)
            d = d[np.isfinite(d) & (d > 0)]
            if len(d):
                vals.append(float(np.median(d)))
    return float(np.median(vals)) if vals else float("nan")


def main() -> None:
    a = parse_args()
    validate_args(a)
    seed_everything(a.seed)

    sequence_features = split_csv(a.sequence_features)
    context_features = split_csv(a.context_features)
    target_names = split_csv(a.targets)
    channels = [int(x) for x in split_csv(a.channels)]

    reject_leakage(sequence_features)
    reject_leakage(context_features)

    if not sequence_features:
        raise ValueError("No sequence features")
    if not context_features:
        raise ValueError("No context features")
    if not target_names:
        raise ValueError("No targets")
    if not channels or any(ch <= 0 for ch in channels):
        raise ValueError("--channels must contain positive integers")

    csv_path = a.csv.expanduser().resolve()
    out_dir = a.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    required = {
        "episode",
        "time_s",
        *sequence_features,
        *context_features,
        *target_names,
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError("Missing CSV columns:\n  - " + "\n  - ".join(missing))

    numeric_cols = list(
        dict.fromkeys(
            ["time_s", *sequence_features, *context_features, *target_names]
        )
    )
    numeric = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError("NaN/Inf in required columns: " + ", ".join(bad))

    df["_episode_id"] = df["episode"].astype(str)

    episode_ids = df["_episode_id"].drop_duplicates().tolist()
    split = make_episode_split(
        episode_ids,
        train_ratio=a.train_ratio,
        val_ratio=a.val_ratio,
        seed=a.split_seed,
    )

    train_df = df[df["_episode_id"].isin(split["train"])]
    if train_df.empty:
        raise ValueError("Training split is empty")

    # Fit all normalization statistics on training episodes only.
    seq_scaler = Standardizer.fit(
        train_df[sequence_features].to_numpy(np.float32)
    )
    ctx_scaler = Standardizer.fit(
        train_df[context_features].to_numpy(np.float32)
    )
    target_scaler = Standardizer.fit(
        train_df[target_names].to_numpy(np.float32)
    )

    episodes = build_episode_arrays(
        df,
        sequence_features,
        context_features,
        target_names,
    )

    train_target_z = target_scaler.transform(
        train_df[target_names].to_numpy(np.float32)
    )
    tail_threshold = float(
        np.quantile(
            np.linalg.norm(train_target_z, axis=1),
            a.tail_quantile,
        )
    )

    train_ds = CausalResidualDataset(
        episodes,
        split["train"],
        a.history,
        seq_scaler,
        ctx_scaler,
        target_scaler,
        tail_threshold=tail_threshold if a.tail_weight != 1.0 else None,
        tail_weight=a.tail_weight,
    )
    val_ds = CausalResidualDataset(
        episodes,
        split["val"],
        a.history,
        seq_scaler,
        ctx_scaler,
        target_scaler,
        tail_threshold=None,
        tail_weight=1.0,
    )

    device = choose_device(a.device)
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=a.batch_size,
        shuffle=True,
        num_workers=a.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=a.batch_size,
        shuffle=False,
        num_workers=a.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    model = TemporalCNNV1(
        sequence_channels=len(sequence_features),
        context_dim=len(context_features),
        output_dim=len(target_names),
        channels=channels,
        kernel_size=a.kernel_size,
        dropout=a.dropout,
        head_hidden=a.head_hidden,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=a.lr,
        weight_decay=a.weight_decay,
    )
    loss_fn = nn.SmoothL1Loss(reduction="none")

    dt = estimate_dt(df, split["train"])

    print("\n=== CNN V1 HARDWARE-ALIGNED SETUP ===")
    print(f"device                 : {device}")
    print(f"episodes total         : {len(episode_ids)}")
    print(
        "train / val / test     : "
        f"{len(split['train'])} / {len(split['val'])} / {len(split['test'])}"
    )
    print(f"train samples          : {len(train_ds):,}")
    print(f"validation samples     : {len(val_ds):,}")
    print(f"history                : {a.history} samples")
    if np.isfinite(dt):
        print(f"dataset dt             : {dt:.6f} s")
        print(f"history duration       : {a.history * dt * 1000.0:.1f} ms")
    print(f"BMI088 sensor features : {sequence_features[:6]}")
    print(f"encoder features       : {sequence_features[6:]}")
    print(f"context features       : {context_features}")
    print(f"targets                : {target_names}")
    print(f"tail weighting         : {a.tail_weight:g}")
    print("vision input           : NO")
    print("truth/domain input     : NO")
    print("held-out test used     : NO")

    best_val = float("inf")
    best_epoch = -1
    best_state = None
    patience_left = a.patience
    training_history = []

    for epoch in range(1, a.epochs + 1):
        model.train()
        train_sum = 0.0
        train_n = 0

        for seq, ctx, y, weight, _ep, _meta in train_loader:
            seq = seq.to(device, non_blocking=True)
            ctx = ctx.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            weight = weight.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            pred = model(seq, ctx)
            per_sample = loss_fn(pred, y).mean(dim=1)
            loss = (per_sample * weight).mean()

            loss.backward()

            if a.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)

            optimizer.step()

            n = len(y)
            train_sum += float(loss.item()) * n
            train_n += n

        train_loss = train_sum / max(train_n, 1)

        model.eval()
        val_sum = 0.0
        val_n = 0

        with torch.no_grad():
            for seq, ctx, y, _weight, _ep, _meta in val_loader:
                seq = seq.to(device, non_blocking=True)
                ctx = ctx.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                pred = model(seq, ctx)
                loss = loss_fn(pred, y).mean()

                n = len(y)
                val_sum += float(loss.item()) * n
                val_n += n

        val_loss = val_sum / max(val_n, 1)

        training_history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )

        print(
            f"[{epoch:03d}/{a.epochs:03d}] "
            f"train={train_loss:.6f} "
            f"val={val_loss:.6f}"
        )

        if val_loss < best_val - a.min_delta:
            best_val = val_loss
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            patience_left = a.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping at epoch {epoch}.")
                break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was produced")

    model.load_state_dict(best_state)
    model.to(device)

    y_val, p_val, meta_val, episodes_val = collect_predictions(
        model,
        val_loader,
        device,
        target_scaler,
    )

    cnn_report = make_subset_report(
        y_val,
        p_val,
        meta_val,
        target_names,
    )

    zero_report = make_subset_report(
        y_val,
        np.zeros_like(y_val),
        meta_val,
        target_names,
    )

    checkpoint = {
        "model_state_dict": {
            k: v.cpu()
            for k, v in model.state_dict().items()
        },
        "model_version": "cnn_v1_imu_encoder",
        "architecture": {
            "sequence_channels": len(sequence_features),
            "context_dim": len(context_features),
            "output_dim": len(target_names),
            "channels": channels,
            "kernel_size": a.kernel_size,
            "dropout": a.dropout,
            "head_hidden": a.head_hidden,
        },
        "hardware_mapping": {
            "imu": "Grove 6-Axis Accelerometer&Gyroscope (BMI088)",
            "wheel_encoder": "AS5047P",
            "motor_driver": "ODrive S1",
            "vision_used_by_v1": False,
        },
        "sequence_features": sequence_features,
        "context_features": context_features,
        "target_names": target_names,
        "history": a.history,
        "estimated_dt_s": dt,
        "sequence_mean": seq_scaler.mean,
        "sequence_std": seq_scaler.std,
        "context_mean": ctx_scaler.mean,
        "context_std": ctx_scaler.std,
        "target_mean": target_scaler.mean,
        "target_std": target_scaler.std,
        "train_episode_ids": split["train"],
        "validation_episode_ids": split["val"],
        "test_episode_ids": split["test"],
        "split_seed": a.split_seed,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "tail_quantile": a.tail_quantile,
        "tail_weight": a.tail_weight,
        "causality": (
            "sensor rows k-H..k-1; current controller context at row k; "
            "predict process residual r_k for transition k-1->k"
        ),
    }

    torch.save(
        checkpoint,
        out_dir / "cnn_process_residual_v1_imu_encoder.pt",
    )

    pd.DataFrame(training_history).to_csv(
        out_dir / "training_history.csv",
        index=False,
    )

    with open(
        out_dir / "split_manifest.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(split, f, indent=2, ensure_ascii=False)

    report = {
        "model_version": "cnn_v1_imu_encoder",
        "source_csv": str(csv_path),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "sequence_features": sequence_features,
        "context_features": context_features,
        "target_names": target_names,
        "history": a.history,
        "estimated_dt_s": dt,
        "cnn_validation_metrics": cnn_report,
        "zero_residual_baseline_metrics": zero_report,
        "test_used": False,
    }

    with open(
        out_dir / "training_report.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    hardware_manifest = {
        "cnn_v1_purpose": (
            "simulation training with only signals intended to exist before D435i integration"
        ),
        "real_hardware": {
            "imu": "Grove BMI088",
            "encoders": "AS5047P left/right",
            "motor_driver": "ODrive S1",
            "board": "STM32F Nucleo (exact model TBD)",
            "camera": "Intel RealSense D435i; intentionally not used by CNN v1",
        },
        "sim_to_real_feature_mapping": {
            "gyro_x/y/z_meas_rad_s": "BMI088 gyro x/y/z converted to rad/s",
            "acc_x/y/z_meas_m_s2": "BMI088 accelerometer x/y/z converted to m/s^2",
            "enc_l/r_vel_meas_rad_s": (
                "left/right AS5047P wheel angular velocity in rad/s "
                "(directly estimated/read through the real control stack)"
            ),
            "speed_setpoint_m_s": "STM32 controller speed setpoint",
            "lqr_motor_vel_cmd_rad_s": "STM32 LQR common wheel command",
            "ctrl_l/r_rad_s": "actual left/right wheel command sent toward ODrive",
        },
        "not_used_as_v1_input": [
            "D435i vision/depth/VIO",
            "MuJoCo truth states",
            "domain randomization parameters",
            "disturbance labels",
            "process-residual target itself",
            "ODrive torque/current telemetry (reserved for CNN v2 ablation)",
        ],
    }

    with open(
        out_dir / "hardware_feature_manifest.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(hardware_manifest, f, indent=2, ensure_ascii=False)

    if a.save_validation_predictions:
        pred_df = pd.DataFrame(
            {
                "episode": episodes_val,
                "control_step": meta_val[:, 0].astype(np.int64),
                "time_s": meta_val[:, 1],
                "disturbance_active": meta_val[:, 2].astype(np.int64),
            }
        )

        for j, name in enumerate(target_names):
            pred_df[f"true__{name}"] = y_val[:, j]
            pred_df[f"pred__{name}"] = p_val[:, j]
            pred_df[f"error__{name}"] = p_val[:, j] - y_val[:, j]

        pred_df.to_csv(
            out_dir / "validation_predictions.csv",
            index=False,
        )

    print("\n=== VALIDATION: CNN V1 vs ZERO-RESIDUAL BASELINE ===")
    for name in target_names:
        c = cnn_report["overall"][name]
        z = zero_report["overall"][name]

        print(name)
        print(
            f"  CNN  : RMSE={c['rmse']:.6g} "
            f"MAE={c['mae']:.6g} "
            f"R2={c['r2']:.4f}"
        )
        print(
            f"  ZERO : RMSE={z['rmse']:.6g} "
            f"MAE={z['mae']:.6g} "
            f"R2={z['r2']:.4f}"
        )

    if "disturbance_active" in cnn_report:
        print("\n=== VALIDATION: DISTURBANCE ACTIVE ===")
        for name in target_names:
            c = cnn_report["disturbance_active"][name]
            print(
                f"{name}: "
                f"RMSE={c['rmse']:.6g} "
                f"MAE={c['mae']:.6g} "
                f"R2={c['r2']:.4f}"
            )

    print("\nSaved:")
    print(
        "  "
        + str(out_dir / "cnn_process_residual_v1_imu_encoder.pt")
    )
    print("  " + str(out_dir / "training_history.csv"))
    print("  " + str(out_dir / "training_report.json"))
    print("  " + str(out_dir / "split_manifest.json"))
    print("  " + str(out_dir / "hardware_feature_manifest.json"))
    if a.save_validation_predictions:
        print("  " + str(out_dir / "validation_predictions.csv"))

    print("\nHeld-out TEST episodes were NOT evaluated.")
    print(
        "Recommended next step: if validation is promising, compare the same split "
        "against a history Ridge baseline before opening the held-out test set."
    )


if __name__ == "__main__":
    main()
