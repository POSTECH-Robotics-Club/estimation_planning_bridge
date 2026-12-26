#!/usr/bin/env python3
"""
Validation-only comparison:
  CNN v1 vs History Ridge vs zero-residual baseline.

IMPORTANT:
- Uses only TRAIN episodes to fit Ridge.
- Uses only VALIDATION episodes to select Ridge alpha and compare models.
- Does NOT build/evaluate the held-out TEST episodes.
- Reuses the exact CNN checkpoint split, history length, feature set, and
  train-only normalization statistics.

The Ridge baseline sees exactly the same information as CNN v1:
  [sensor history k-H ... k-1] flattened
  + [current controller context at row k]

Run this BEFORE opening the held-out test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge
from torch import nn


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--cnn-checkpoint", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument(
        "--alphas",
        default="0.001,0.01,0.1,1,10,100",
        help="Comma-separated Ridge alpha candidates; validation chooses one.",
    )
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--cnn-batch-size", type=int, default=4096)
    p.add_argument("--ridge-tol", type=float, default=1e-5)
    p.add_argument("--ridge-max-iter", type=int, default=2000)
    p.add_argument("--save-validation-predictions", action="store_true")
    return p.parse_args()


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    ):
        super().__init__()
        layers: List[nn.Module] = []
        c = sequence_channels
        for nxt in channels:
            layers += [
                nn.Conv1d(c, nxt, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
                nn.BatchNorm1d(nxt),
                nn.Dropout(dropout),
            ]
            c = nxt
        self.temporal = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(c + context_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, output_dim),
        )

    def forward(self, seq, ctx):
        h = self.pool(self.temporal(seq)).squeeze(-1)
        return self.head(torch.cat([h, ctx], dim=1))


def make_cnn(ckpt: dict) -> nn.Module:
    a = ckpt["architecture"]
    model = TemporalCNNV1(
        sequence_channels=int(a["sequence_channels"]),
        context_dim=int(a["context_dim"]),
        output_dim=int(a["output_dim"]),
        channels=[int(x) for x in a["channels"]],
        kernel_size=int(a["kernel_size"]),
        dropout=float(a["dropout"]),
        head_hidden=int(a["head_hidden"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, names: Sequence[str]):
    out = {}
    for j, name in enumerate(names):
        yt = y_true[:, j]
        yp = y_pred[:, j]
        e = yp - yt
        sse = float(np.sum(e ** 2))
        sst = float(np.sum((yt - yt.mean()) ** 2))
        out[name] = {
            "n": int(len(yt)),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mae": float(np.mean(np.abs(e))),
            "r2": float(1.0 - sse / sst) if sst > 1e-20 else float("nan"),
        }
    return out


def subset_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    names: Sequence[str],
    disturbance: np.ndarray,
):
    report = {"overall": regression_metrics(y_true, y_pred, names)}

    for flag, label in [(0, "disturbance_inactive"), (1, "disturbance_active")]:
        mask = disturbance == flag
        if np.any(mask):
            report[label] = regression_metrics(y_true[mask], y_pred[mask], names)

    for q in (0.90, 0.95, 0.99):
        key = f"top_{int(round((1-q)*100))}pct_abs_target"
        report[key] = {}
        for j, name in enumerate(names):
            thr = float(np.quantile(np.abs(y_true[:, j]), q))
            mask = np.abs(y_true[:, j]) >= thr
            m = regression_metrics(
                y_true[mask, j:j+1],
                y_pred[mask, j:j+1],
                [name],
            )[name]
            m["threshold_abs"] = thr
            report[key][name] = m
    return report


def build_matrix(
    df: pd.DataFrame,
    episode_ids: Sequence[str],
    history: int,
    seq_features: Sequence[str],
    ctx_features: Sequence[str],
    target_names: Sequence[str],
    seq_mean: np.ndarray,
    seq_std: np.ndarray,
    ctx_mean: np.ndarray,
    ctx_std: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
):
    """Build exact causal windows. Test episodes are never passed here in this script."""
    chunks_x, chunks_yz, chunks_y = [], [], []
    chunks_dist = []
    chunks_episode, chunks_step, chunks_time = [], [], []

    wanted = {str(x) for x in episode_ids}
    sub = df[df["_episode_id"].isin(wanted)]

    for ep, g in sub.groupby("_episode_id", sort=False):
        g = g.sort_values("control_step" if "control_step" in g.columns else "time_s").reset_index(drop=True)
        n = len(g)
        if n <= history:
            continue

        if "control_step" in g.columns:
            steps_all = g["control_step"].to_numpy(np.int64)
            if not np.all(np.diff(steps_all) == 1):
                raise ValueError(f"Episode {ep} is not contiguous; refusing to form Ridge/CNN windows.")
        else:
            steps_all = np.arange(n, dtype=np.int64)

        seq = g[list(seq_features)].to_numpy(np.float32)
        ctx = g[list(ctx_features)].to_numpy(np.float32)
        y = g[list(target_names)].to_numpy(np.float32)

        seq_z = (seq - seq_mean) / seq_std
        ctx_z = (ctx - ctx_mean) / ctx_std
        y_z = (y - target_mean) / target_std

        # Target rows are i = history ... n-1.
        # Histories are seq[i-history:i].
        # sliding_window_view on seq_z[:-1] gives exactly n-history windows.
        w = sliding_window_view(seq_z[:-1], window_shape=history, axis=0)
        w = w.transpose(0, 2, 1)  # [sample, history, feature]
        flat = w.reshape(len(w), history * len(seq_features))

        x = np.concatenate([flat, ctx_z[history:]], axis=1).astype(np.float32, copy=False)

        chunks_x.append(x)
        chunks_yz.append(y_z[history:].astype(np.float32, copy=False))
        chunks_y.append(y[history:].astype(np.float32, copy=False))

        if "disturbance_active" in g.columns:
            chunks_dist.append(g["disturbance_active"].to_numpy(np.int64)[history:])
        else:
            chunks_dist.append(np.zeros(n - history, dtype=np.int64))

        chunks_episode.extend([str(ep)] * (n - history))
        chunks_step.append(steps_all[history:])
        chunks_time.append(g["time_s"].to_numpy(np.float64)[history:])

    if not chunks_x:
        raise ValueError("No samples were built.")

    return (
        np.concatenate(chunks_x, axis=0),
        np.concatenate(chunks_yz, axis=0),
        np.concatenate(chunks_y, axis=0),
        np.concatenate(chunks_dist, axis=0),
        np.asarray(chunks_episode, dtype=object),
        np.concatenate(chunks_step, axis=0),
        np.concatenate(chunks_time, axis=0),
    )


def cnn_predict(
    model: nn.Module,
    x: np.ndarray,
    history: int,
    n_seq_features: int,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    device: torch.device,
    batch_size: int,
):
    model = model.to(device)
    model.eval()

    split = history * n_seq_features
    preds = []

    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = x[start:start+batch_size]
            seq = xb[:, :split].reshape(-1, history, n_seq_features).transpose(0, 2, 1)
            ctx = xb[:, split:]

            seq_t = torch.from_numpy(np.ascontiguousarray(seq)).to(device)
            ctx_t = torch.from_numpy(np.ascontiguousarray(ctx)).to(device)
            pz = model(seq_t, ctx_t).cpu().numpy()
            preds.append(pz)

    pred_z = np.concatenate(preds, axis=0)
    return pred_z * target_std + target_mean


def main():
    a = parse_args()
    out_dir = a.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = load_checkpoint(a.cnn_checkpoint.expanduser().resolve())

    if ckpt.get("model_version") != "cnn_v1_imu_encoder":
        print(f"WARNING: checkpoint model_version={ckpt.get('model_version')!r}")

    seq_features = list(ckpt["sequence_features"])
    ctx_features = list(ckpt["context_features"])
    target_names = list(ckpt["target_names"])
    history = int(ckpt["history"])

    train_ids = [str(x) for x in ckpt["train_episode_ids"]]
    val_ids = [str(x) for x in ckpt["validation_episode_ids"]]
    test_ids = [str(x) for x in ckpt["test_episode_ids"]]

    if set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids):
        raise ValueError("Checkpoint episode splits overlap.")

    seq_mean = np.asarray(ckpt["sequence_mean"], np.float32)
    seq_std = np.asarray(ckpt["sequence_std"], np.float32)
    ctx_mean = np.asarray(ckpt["context_mean"], np.float32)
    ctx_std = np.asarray(ckpt["context_std"], np.float32)
    target_mean = np.asarray(ckpt["target_mean"], np.float32)
    target_std = np.asarray(ckpt["target_std"], np.float32)

    print(f"Loading CSV: {a.csv}")
    df = pd.read_csv(a.csv)
    df["_episode_id"] = df["episode"].astype(str)

    present = set(df["_episode_id"].unique())
    missing_train = sorted(set(train_ids) - present)
    missing_val = sorted(set(val_ids) - present)
    if missing_train or missing_val:
        raise ValueError(f"Missing split episodes. train={missing_train}, val={missing_val}")

    print("\n=== LEAKAGE SAFEGUARD ===")
    print(f"train episodes      : {len(train_ids)}")
    print(f"validation episodes : {len(val_ids)}")
    print(f"held-out test       : {len(test_ids)} episodes -- NOT BUILT / NOT EVALUATED")
    print(f"history             : {history}")
    print(f"Ridge input dim     : {history * len(seq_features) + len(ctx_features)}")
    print("Ridge sees EXACTLY the same sensor history + current context as CNN.")

    print("\nBuilding TRAIN matrix...")
    Xtr, Ytr_z, Ytr, Dtr, Etr, Str, Ttr = build_matrix(
        df, train_ids, history, seq_features, ctx_features, target_names,
        seq_mean, seq_std, ctx_mean, ctx_std, target_mean, target_std,
    )
    print(f"  X_train: {Xtr.shape} (~{Xtr.nbytes / 1024**2:.1f} MiB)")

    print("Building VALIDATION matrix...")
    Xv, Yv_z, Yv, Dv, Ev, Sv, Tv = build_matrix(
        df, val_ids, history, seq_features, ctx_features, target_names,
        seq_mean, seq_std, ctx_mean, ctx_std, target_mean, target_std,
    )
    print(f"  X_val  : {Xv.shape} (~{Xv.nbytes / 1024**2:.1f} MiB)")

    alphas = [float(x.strip()) for x in a.alphas.split(",") if x.strip()]
    if not alphas:
        raise ValueError("No Ridge alphas supplied.")

    print("\n=== RIDGE ALPHA SEARCH: VALIDATION ONLY ===")
    rows = []
    best_model = None
    best_alpha = None
    best_score = float("inf")

    for alpha in alphas:
        ridge = Ridge(
            alpha=alpha,
            fit_intercept=True,
            solver="lsqr",
            tol=a.ridge_tol,
            max_iter=a.ridge_max_iter,
        )
        ridge.fit(Xtr, Ytr_z)
        pv_z = ridge.predict(Xv)
        score = float(np.mean((pv_z - Yv_z) ** 2))
        pv = pv_z * target_std + target_mean
        m = regression_metrics(Yv, pv, target_names)

        row = {"alpha": alpha, "normalized_val_mse": score}
        for name in target_names:
            row[f"{name}__rmse"] = m[name]["rmse"]
            row[f"{name}__r2"] = m[name]["r2"]
        rows.append(row)

        print(
            f"alpha={alpha:g} normalized_MSE={score:.6g} | "
            + " | ".join(
                f"{name}: R2={m[name]['r2']:.4f}"
                for name in target_names
            )
        )

        if score < best_score:
            best_score = score
            best_alpha = alpha
            best_model = ridge

    assert best_model is not None

    print(f"\nSelected Ridge alpha = {best_alpha:g} (validation only)")

    ridge_val_z = best_model.predict(Xv)
    ridge_val = ridge_val_z * target_std + target_mean

    device = choose_device(a.device)
    cnn = make_cnn(ckpt)
    cnn_val = cnn_predict(
        cnn, Xv, history, len(seq_features),
        target_mean, target_std, device, a.cnn_batch_size,
    )
    zero_val = np.zeros_like(Yv)

    cnn_report = subset_metrics(Yv, cnn_val, target_names, Dv)
    ridge_report = subset_metrics(Yv, ridge_val, target_names, Dv)
    zero_report = subset_metrics(Yv, zero_val, target_names, Dv)

    print("\n=== VALIDATION COMPARISON ===")
    for name in target_names:
        c = cnn_report["overall"][name]
        r = ridge_report["overall"][name]
        z = zero_report["overall"][name]
        print(name)
        print(f"  CNN   RMSE={c['rmse']:.6g} MAE={c['mae']:.6g} R2={c['r2']:.4f}")
        print(f"  RIDGE RMSE={r['rmse']:.6g} MAE={r['mae']:.6g} R2={r['r2']:.4f}")
        print(f"  ZERO  RMSE={z['rmse']:.6g} MAE={z['mae']:.6g} R2={z['r2']:.4f}")
        if r["rmse"] > 0:
            gain = 100.0 * (r["rmse"] - c["rmse"]) / r["rmse"]
            print(f"  CNN RMSE improvement vs Ridge: {gain:+.2f}%")

    pd.DataFrame(rows).to_csv(out_dir / "ridge_alpha_search.csv", index=False)

    ridge_artifact = {
        "model": best_model,
        "selected_alpha": best_alpha,
        "selection_metric": "mean normalized validation MSE across targets",
        "history": history,
        "sequence_features": seq_features,
        "context_features": ctx_features,
        "target_names": target_names,
        "train_episode_ids": train_ids,
        "validation_episode_ids": val_ids,
        "test_episode_ids": test_ids,
        "cnn_checkpoint": str(a.cnn_checkpoint.expanduser().resolve()),
        "test_used_for_selection": False,
    }
    joblib.dump(ridge_artifact, out_dir / "ridge_history_v1.joblib")

    report = {
        "methodology": {
            "ridge_fit": "train episodes only",
            "ridge_alpha_selection": "validation episodes only",
            "cnn_checkpoint": "already frozen from train/validation training",
            "heldout_test_used": False,
            "fair_input_comparison": True,
        },
        "selected_ridge_alpha": best_alpha,
        "cnn_validation": cnn_report,
        "ridge_validation": ridge_report,
        "zero_validation": zero_report,
    }
    with open(out_dir / "validation_comparison.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if a.save_validation_predictions:
        pred = pd.DataFrame({
            "episode": Ev,
            "control_step": Sv,
            "time_s": Tv,
            "disturbance_active": Dv,
        })
        for j, name in enumerate(target_names):
            pred[f"true__{name}"] = Yv[:, j]
            pred[f"cnn__{name}"] = cnn_val[:, j]
            pred[f"ridge__{name}"] = ridge_val[:, j]
            pred[f"zero__{name}"] = 0.0
        pred.to_csv(out_dir / "validation_predictions_cnn_vs_ridge.csv", index=False)

    print("\nSaved:")
    print(" ", out_dir / "ridge_history_v1.joblib")
    print(" ", out_dir / "ridge_alpha_search.csv")
    print(" ", out_dir / "validation_comparison.json")
    if a.save_validation_predictions:
        print(" ", out_dir / "validation_predictions_cnn_vs_ridge.csv")

    print("\nHELD-OUT TEST REMAINS UNOPENED.")
    print("If CNN is meaningfully better than Ridge on validation, then run the separate held-out evaluator once.")


if __name__ == "__main__":
    main()
