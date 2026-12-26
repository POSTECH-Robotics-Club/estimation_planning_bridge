#!/usr/bin/env python3
"""
ONE-TIME held-out test evaluation:
  CNN v1 vs the already-selected History Ridge vs zero-residual baseline.

Methodological guardrails:
- CNN weights are NOT changed.
- Ridge alpha/model must already have been selected using train/validation only.
- Only checkpoint TEST episodes are evaluated here.
- Requires --confirm-open-test.
- Refuses to overwrite an existing held-out report unless --overwrite is given.

Do not use these test results for further hyperparameter tuning. If you tune after
seeing this test, collect/reserve a new independent final test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--cnn-checkpoint", required=True, type=Path)
    p.add_argument("--ridge-artifact", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--cnn-batch-size", type=int, default=4096)
    p.add_argument(
        "--confirm-open-test",
        action="store_true",
        help="Required explicit confirmation that the untouched test set should now be evaluated.",
    )
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def choose_device(name: str):
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TemporalCNNV1(nn.Module):
    def __init__(self, sequence_channels, context_dim, output_dim, channels, kernel_size, dropout, head_hidden):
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


def make_cnn(ckpt):
    a = ckpt["architecture"]
    m = TemporalCNNV1(
        int(a["sequence_channels"]),
        int(a["context_dim"]),
        int(a["output_dim"]),
        [int(x) for x in a["channels"]],
        int(a["kernel_size"]),
        float(a["dropout"]),
        int(a["head_hidden"]),
    )
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m


def regression_metrics(y_true, y_pred, names):
    out = {}
    for j, name in enumerate(names):
        yt, yp = y_true[:, j], y_pred[:, j]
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


def subset_metrics(y_true, y_pred, names, disturbance):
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
            one = regression_metrics(
                y_true[mask, j:j+1],
                y_pred[mask, j:j+1],
                [name],
            )[name]
            one["threshold_abs"] = thr
            report[key][name] = one
    return report


def build_test_matrix(
    df,
    test_ids,
    history,
    seq_features,
    ctx_features,
    target_names,
    seq_mean,
    seq_std,
    ctx_mean,
    ctx_std,
    target_mean,
    target_std,
):
    xs, ys_z, ys, ds = [], [], [], []
    eps_all, steps_all_out, times_all = [], [], []

    sub = df[df["_episode_id"].isin(set(test_ids))]

    for ep, g in sub.groupby("_episode_id", sort=False):
        g = g.sort_values("control_step" if "control_step" in g.columns else "time_s").reset_index(drop=True)
        n = len(g)
        if n <= history:
            continue

        if "control_step" in g.columns:
            steps = g["control_step"].to_numpy(np.int64)
            if not np.all(np.diff(steps) == 1):
                raise ValueError(f"Test episode {ep} is not contiguous.")
        else:
            steps = np.arange(n, dtype=np.int64)

        seq = g[list(seq_features)].to_numpy(np.float32)
        ctx = g[list(ctx_features)].to_numpy(np.float32)
        y = g[list(target_names)].to_numpy(np.float32)

        seq_z = (seq - seq_mean) / seq_std
        ctx_z = (ctx - ctx_mean) / ctx_std
        y_z = (y - target_mean) / target_std

        w = sliding_window_view(seq_z[:-1], window_shape=history, axis=0)
        w = w.transpose(0, 2, 1)
        flat = w.reshape(len(w), history * len(seq_features))
        x = np.concatenate([flat, ctx_z[history:]], axis=1).astype(np.float32, copy=False)

        xs.append(x)
        ys_z.append(y_z[history:].astype(np.float32, copy=False))
        ys.append(y[history:].astype(np.float32, copy=False))

        if "disturbance_active" in g.columns:
            ds.append(g["disturbance_active"].to_numpy(np.int64)[history:])
        else:
            ds.append(np.zeros(n-history, np.int64))

        eps_all.extend([str(ep)] * (n-history))
        steps_all_out.append(steps[history:])
        times_all.append(g["time_s"].to_numpy(np.float64)[history:])

    if not xs:
        raise ValueError("No test samples built.")

    return (
        np.concatenate(xs),
        np.concatenate(ys_z),
        np.concatenate(ys),
        np.concatenate(ds),
        np.asarray(eps_all, dtype=object),
        np.concatenate(steps_all_out),
        np.concatenate(times_all),
    )


def cnn_predict(model, x, history, n_seq_features, target_mean, target_std, device, batch_size):
    model = model.to(device)
    model.eval()
    split = history * n_seq_features
    out = []

    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = x[start:start+batch_size]
            seq = xb[:, :split].reshape(-1, history, n_seq_features).transpose(0, 2, 1)
            ctx = xb[:, split:]
            pz = model(
                torch.from_numpy(np.ascontiguousarray(seq)).to(device),
                torch.from_numpy(np.ascontiguousarray(ctx)).to(device),
            ).cpu().numpy()
            out.append(pz)

    pz = np.concatenate(out)
    return pz * target_std + target_mean


def episode_level_table(episodes, y, pred_map: Dict[str, np.ndarray], target_names):
    rows = []
    unique_eps = pd.unique(episodes)

    for ep in unique_eps:
        mask = episodes == ep
        for j, target in enumerate(target_names):
            row = {"episode": ep, "target": target, "n": int(mask.sum())}
            yt = y[mask, j]
            for model_name, p in pred_map.items():
                err = p[mask, j] - yt
                row[f"{model_name}_rmse"] = float(np.sqrt(np.mean(err ** 2)))
                row[f"{model_name}_mae"] = float(np.mean(np.abs(err)))
            rows.append(row)

    return pd.DataFrame(rows)


def main():
    a = parse_args()
    if not a.confirm_open_test:
        raise SystemExit(
            "Refusing to open the untouched test set.\n"
            "Re-run with --confirm-open-test only after validation/Ridge comparison is complete."
        )

    out_dir = a.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "heldout_test_comparison.json"

    if report_path.exists() and not a.overwrite:
        raise SystemExit(
            f"{report_path} already exists.\n"
            "The held-out test has already been opened for this output directory. "
            "Use --overwrite only if you intentionally want to reproduce the same frozen evaluation."
        )

    ckpt = load_checkpoint(a.cnn_checkpoint.expanduser().resolve())
    ridge_art = joblib.load(a.ridge_artifact.expanduser().resolve())
    ridge = ridge_art["model"]

    seq_features = list(ckpt["sequence_features"])
    ctx_features = list(ckpt["context_features"])
    target_names = list(ckpt["target_names"])
    history = int(ckpt["history"])
    train_ids = [str(x) for x in ckpt["train_episode_ids"]]
    val_ids = [str(x) for x in ckpt["validation_episode_ids"]]
    test_ids = [str(x) for x in ckpt["test_episode_ids"]]

    # Verify Ridge was selected on the exact same experimental design.
    checks = {
        "history": ridge_art["history"] == history,
        "sequence_features": list(ridge_art["sequence_features"]) == seq_features,
        "context_features": list(ridge_art["context_features"]) == ctx_features,
        "target_names": list(ridge_art["target_names"]) == target_names,
        "train_ids": [str(x) for x in ridge_art["train_episode_ids"]] == train_ids,
        "validation_ids": [str(x) for x in ridge_art["validation_episode_ids"]] == val_ids,
        "test_ids": [str(x) for x in ridge_art["test_episode_ids"]] == test_ids,
        "test_not_used_for_ridge_selection": ridge_art.get("test_used_for_selection") is False,
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ValueError("Ridge/CNN experiment mismatch: " + ", ".join(failed))

    seq_mean = np.asarray(ckpt["sequence_mean"], np.float32)
    seq_std = np.asarray(ckpt["sequence_std"], np.float32)
    ctx_mean = np.asarray(ckpt["context_mean"], np.float32)
    ctx_std = np.asarray(ckpt["context_std"], np.float32)
    target_mean = np.asarray(ckpt["target_mean"], np.float32)
    target_std = np.asarray(ckpt["target_std"], np.float32)

    print("=== OPENING HELD-OUT TEST SET ONCE ===")
    print(f"test episodes        : {len(test_ids)}")
    print(f"frozen CNN checkpoint: {a.cnn_checkpoint}")
    print(f"frozen Ridge alpha   : {ridge_art['selected_alpha']}")
    print("NO fitting / alpha selection / threshold tuning will occur here.")

    df = pd.read_csv(a.csv)
    df["_episode_id"] = df["episode"].astype(str)

    present = set(df["_episode_id"].unique())
    missing = sorted(set(test_ids) - present)
    if missing:
        raise ValueError(f"Missing test episodes: {missing}")

    Xt, Yt_z, Yt, Dt, Et, St, Tt = build_test_matrix(
        df, test_ids, history, seq_features, ctx_features, target_names,
        seq_mean, seq_std, ctx_mean, ctx_std, target_mean, target_std,
    )
    print(f"test samples         : {len(Xt):,}")
    print(f"test X shape         : {Xt.shape}")

    ridge_z = ridge.predict(Xt)
    ridge_pred = ridge_z * target_std + target_mean

    device = choose_device(a.device)
    cnn = make_cnn(ckpt)
    cnn_pred = cnn_predict(
        cnn, Xt, history, len(seq_features),
        target_mean, target_std, device, a.cnn_batch_size,
    )
    zero_pred = np.zeros_like(Yt)

    reports = {
        "cnn": subset_metrics(Yt, cnn_pred, target_names, Dt),
        "ridge": subset_metrics(Yt, ridge_pred, target_names, Dt),
        "zero": subset_metrics(Yt, zero_pred, target_names, Dt),
    }

    print("\n=== HELD-OUT TEST COMPARISON ===")
    for name in target_names:
        c = reports["cnn"]["overall"][name]
        r = reports["ridge"]["overall"][name]
        z = reports["zero"]["overall"][name]
        print(name)
        print(f"  CNN   RMSE={c['rmse']:.6g} MAE={c['mae']:.6g} R2={c['r2']:.4f}")
        print(f"  RIDGE RMSE={r['rmse']:.6g} MAE={r['mae']:.6g} R2={r['r2']:.4f}")
        print(f"  ZERO  RMSE={z['rmse']:.6g} MAE={z['mae']:.6g} R2={z['r2']:.4f}")
        if r["rmse"] > 0:
            print(f"  CNN RMSE improvement vs Ridge: {100*(r['rmse']-c['rmse'])/r['rmse']:+.2f}%")
        if z["rmse"] > 0:
            print(f"  CNN RMSE improvement vs Zero : {100*(z['rmse']-c['rmse'])/z['rmse']:+.2f}%")

    ep_table = episode_level_table(
        Et,
        Yt,
        {"cnn": cnn_pred, "ridge": ridge_pred, "zero": zero_pred},
        target_names,
    )
    ep_table.to_csv(out_dir / "heldout_test_episode_metrics.csv", index=False)

    episode_summary = {}
    for name in target_names:
        g = ep_table[ep_table["target"] == name]
        episode_summary[name] = {
            "episodes": int(len(g)),
            "cnn_mean_episode_rmse": float(g["cnn_rmse"].mean()),
            "ridge_mean_episode_rmse": float(g["ridge_rmse"].mean()),
            "zero_mean_episode_rmse": float(g["zero_rmse"].mean()),
            "cnn_median_episode_rmse": float(g["cnn_rmse"].median()),
            "ridge_median_episode_rmse": float(g["ridge_rmse"].median()),
            "cnn_beats_ridge_episode_count": int((g["cnn_rmse"] < g["ridge_rmse"]).sum()),
            "cnn_beats_zero_episode_count": int((g["cnn_rmse"] < g["zero_rmse"]).sum()),
        }

    final_report = {
        "warning": (
            "This held-out test set is now OPENED. Do not tune the CNN/Ridge using "
            "these results; reserve a new independent test set if further tuning is done."
        ),
        "frozen_setup": {
            "cnn_checkpoint": str(a.cnn_checkpoint.expanduser().resolve()),
            "ridge_artifact": str(a.ridge_artifact.expanduser().resolve()),
            "ridge_alpha": ridge_art["selected_alpha"],
            "history": history,
            "sequence_features": seq_features,
            "context_features": ctx_features,
            "target_names": target_names,
            "test_episode_ids": test_ids,
        },
        "pooled_metrics": reports,
        "episode_level_summary": episode_summary,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    pred_df = pd.DataFrame({
        "episode": Et,
        "control_step": St,
        "time_s": Tt,
        "disturbance_active": Dt,
    })
    for j, name in enumerate(target_names):
        pred_df[f"true__{name}"] = Yt[:, j]
        pred_df[f"cnn__{name}"] = cnn_pred[:, j]
        pred_df[f"ridge__{name}"] = ridge_pred[:, j]
        pred_df[f"zero__{name}"] = 0.0
    pred_df.to_csv(out_dir / "heldout_test_predictions.csv", index=False)

    marker = out_dir / "TEST_SET_OPENED.txt"
    marker.write_text(
        "Held-out test set has been evaluated for this frozen CNN/Ridge experiment.\n"
        "Do not use these results for further hyperparameter tuning.\n",
        encoding="utf-8",
    )

    print("\n=== EPISODE-LEVEL GENERALIZATION ===")
    for name, s in episode_summary.items():
        print(name)
        print(
            f"  CNN mean/median episode RMSE: "
            f"{s['cnn_mean_episode_rmse']:.6g} / {s['cnn_median_episode_rmse']:.6g}"
        )
        print(
            f"  Ridge mean/median episode RMSE: "
            f"{s['ridge_mean_episode_rmse']:.6g} / {s['ridge_median_episode_rmse']:.6g}"
        )
        print(
            f"  CNN beats Ridge: {s['cnn_beats_ridge_episode_count']}/{s['episodes']} episodes"
        )

    print("\nSaved:")
    print(" ", report_path)
    print(" ", out_dir / "heldout_test_episode_metrics.csv")
    print(" ", out_dir / "heldout_test_predictions.csv")
    print(" ", marker)
    print("\nTEST SET IS NOW OPENED. Freeze this result; do not tune against it.")


if __name__ == "__main__":
    main()
