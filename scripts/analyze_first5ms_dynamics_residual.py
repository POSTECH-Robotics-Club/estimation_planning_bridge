#!/usr/bin/env python3
"""Analyze first-5-ms process-model residuals for the affine-KF baseline.

This script deliberately separates three quantities:

1) Truth-anchored process residual
       r_k = x_true[k] - f_affine(x_true[k-1], u_k)
   This isolates model mismatch from Kalman-filter state-estimation error.

2) Inherited prior-error contribution
       a_k = A (x_post[k-1] - x_true[k-1])

3) KF prior prediction error
       e_k^- = x_pred[k] - x_true[k] = a_k - r_k

The script evaluates the physical four-state affine model and the augmented
six-state process model, then compares first-5-ms command transitions against
later onset, recovery, and steady-state transitions.

Typical use
-----------
python3 scripts/analyze_first5ms_dynamics_residual.py \
  --replay runs/kf_affine_heldout_test_v002/heldout_test_replay.csv \
  --model models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \
  --metrics runs/kf_affine_heldout_test_v002/heldout_test_metrics.json \
  --out-dir runs/kf_affine_heldout_test_v002/first5_residual_analysis
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


PHYSICAL_STATES = (
    "position_m",
    "velocity_m_s",
    "pitch_rad",
    "pitch_rate_rad_s",
)
AUGMENTED_STATES = (
    *PHYSICAL_STATES,
    "gyro_bias_rad_s",
    "slip_error_m_s",
)

MODEL_STATE_ALIASES: dict[str, tuple[str, ...]] = {
    "position_m": (
        "state_position_true_m",
        "position_m",
        "forward_position_m",
        "x_m",
    ),
    "velocity_m_s": (
        "state_velocity_true_m_s",
        "body_forward_vel_true_m_s",
        "velocity_m_s",
        "forward_vel_true_m_s",
        "vx_body_m_s",
    ),
    "pitch_rad": (
        "state_pitch_true_rad",
        "pitch_rad",
        "theta_rad",
        "body_pitch_rad",
    ),
    "pitch_rate_rad_s": (
        "state_pitch_rate_true_rad_s",
        "pitch_rate_rad_s",
        "wy_rad_s",
        "theta_dot_rad_s",
    ),
}


def wrap_to_pi(value: float | np.ndarray) -> float | np.ndarray:
    wrapped = (np.asarray(value) + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped) if np.ndim(wrapped) == 0 else wrapped


def project_psd(matrix: np.ndarray, floor: float = 1.0e-15) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    matrix = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, floor)
    out = (vectors * values) @ vectors.T
    return 0.5 * (out + out.T)


def inverse_sqrt_psd(matrix: np.ndarray, floor: float = 1.0e-15) -> np.ndarray:
    matrix = project_psd(matrix, floor)
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * (1.0 / np.sqrt(np.maximum(values, floor)))) @ vectors.T


def semantic_index(names: Iterable[str], target: str) -> int:
    names = tuple(str(name) for name in names)
    aliases = MODEL_STATE_ALIASES[target]
    matches = [i for i, name in enumerate(names) if name in aliases]
    if len(matches) != 1:
        raise ValueError(
            f"Could not uniquely identify {target!r} in saved model states {names}. "
            f"Recognized aliases: {aliases}"
        )
    return matches[0]


def load_physical_model(path: Path, q_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float | None]:
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"A_d", "B_d", "c", "Q", "state_names"}
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"Model archive is missing arrays: {missing}")
        A_saved = np.asarray(archive["A_d"], dtype=float)
        B_saved = np.asarray(archive["B_d"], dtype=float)
        c_saved = np.asarray(archive["c"], dtype=float).reshape(-1)
        Q_saved = np.asarray(archive["Q"], dtype=float)
        state_names = tuple(str(x) for x in archive["state_names"].tolist())
        dt = None
        if "dt" in archive.files:
            raw = float(np.asarray(archive["dt"]).reshape(()))
            if np.isfinite(raw) and raw > 0.0:
                dt = raw

    if B_saved.ndim == 1:
        B_saved = B_saved.reshape(-1, 1)
    indices = tuple(semantic_index(state_names, name) for name in PHYSICAL_STATES)
    A = A_saved[np.ix_(indices, indices)]
    B = B_saved[np.asarray(indices), :]
    c = c_saved[np.asarray(indices)]
    Q = q_scale * Q_saved[np.ix_(indices, indices)]
    return A, B, c, project_psd(Q), dt


def load_baseline_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Metrics JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Metrics JSON must contain an object.")
    return payload


def get_nested(payload: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def chi2_quantile(probability: float, dof: int) -> float | None:
    try:
        from scipy.stats import chi2
    except ImportError:
        return None
    return float(chi2.ppf(probability, dof))


def phase_label(row: pd.Series) -> str:
    if int(row["command_changed"]) == 1:
        return "first_5_ms"
    phase = str(row["command_phase"])
    if phase == "onset_0_50_ms":
        return "remaining_10_50_ms"
    if phase == "recovery_50_100_ms":
        return "recovery_50_100_ms"
    if phase == "steady_after_100_ms":
        return "steady_after_100_ms"
    return phase


def finite_corr(x: pd.Series, y: pd.Series) -> float | None:
    a = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(mask)) < 3:
        return None
    a = a[mask]
    b = b[mask]
    if np.std(a) < 1.0e-15 or np.std(b) < 1.0e-15:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def summarize_state_residuals(df: pd.DataFrame, groups: list[str], q_diag: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_map = {"overall": df}
    group_map.update({name: df[df["analysis_phase"] == name] for name in groups})
    for group_name, group in group_map.items():
        for i, state in enumerate(AUGMENTED_STATES):
            values = group[f"process_residual_{state}"].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            q_std = float(np.sqrt(max(q_diag[i], 1.0e-30)))
            if len(values) == 0:
                continue
            rows.append(
                {
                    "group": group_name,
                    "state": state,
                    "n": int(len(values)),
                    "mean": float(np.mean(values)),
                    "rmse": float(np.sqrt(np.mean(values**2))),
                    "mae": float(np.mean(np.abs(values))),
                    "p95_abs": float(np.quantile(np.abs(values), 0.95)),
                    "q_std": q_std,
                    "mean_over_q_std": float(np.mean(values) / q_std),
                    "rmse_over_q_std": float(np.sqrt(np.mean(values**2)) / q_std),
                }
            )
    return pd.DataFrame(rows)


def summarize_joint(df: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_map = {"overall": df}
    group_map.update({name: df[df["analysis_phase"] == name] for name in groups})
    q95_4 = chi2_quantile(0.95, 4)
    q95_6 = chi2_quantile(0.95, 6)
    for name, group in group_map.items():
        if group.empty:
            continue
        md4 = group["process_md2_physical"].to_numpy(dtype=float)
        md6 = group["process_md2_augmented"].to_numpy(dtype=float)
        row: dict[str, Any] = {
            "group": name,
            "n": int(len(group)),
            "physical_md2_mean": float(np.mean(md4)),
            "physical_md2_median": float(np.median(md4)),
            "physical_md2_p95": float(np.quantile(md4, 0.95)),
            "augmented_md2_mean": float(np.mean(md6)),
            "augmented_md2_median": float(np.median(md6)),
            "augmented_md2_p95": float(np.quantile(md6, 0.95)),
        }
        row["physical_process_95_coverage"] = (
            None if q95_4 is None else float(np.mean(md4 <= q95_4))
        )
        row["augmented_process_95_coverage"] = (
            None if q95_6 is None else float(np.mean(md6 <= q95_6))
        )
        rows.append(row)
    return pd.DataFrame(rows)


def covariance_comparison(df: pd.DataFrame, group_name: str, Q6: np.ndarray) -> dict[str, Any]:
    group = df if group_name == "overall" else df[df["analysis_phase"] == group_name]
    columns = [f"process_residual_{state}" for state in AUGMENTED_STATES]
    residuals = group[columns].to_numpy(dtype=float)
    if len(residuals) < 2:
        return {"group": group_name, "n": int(len(residuals))}
    empirical = np.cov(residuals, rowvar=False, ddof=1)
    W = inverse_sqrt_psd(Q6)
    normalized_cov = project_psd(W @ empirical @ W.T)
    eigvals = np.linalg.eigvalsh(normalized_cov)
    return {
        "group": group_name,
        "n": int(len(residuals)),
        "empirical_covariance": empirical.tolist(),
        "Q6": Q6.tolist(),
        "normalized_covariance": normalized_cov.tolist(),
        "normalized_covariance_eigenvalues": eigvals.tolist(),
        "largest_variance_inflation": float(np.max(eigvals)),
        "smallest_variance_inflation": float(np.min(eigvals)),
        "trace_ratio": float(np.trace(empirical) / max(np.trace(Q6), 1.0e-30)),
    }


def build_event_trace(df: pd.DataFrame, dt: float) -> pd.DataFrame:
    near = df[
        np.isfinite(df["time_since_command_onset_s"])
        & (df["time_since_command_onset_s"] > 0.0)
        & (df["time_since_command_onset_s"] <= 0.1000001)
    ].copy()
    if near.empty:
        return pd.DataFrame()
    near["onset_step"] = np.rint(near["time_since_command_onset_s"] / dt).astype(int)
    rows: list[dict[str, Any]] = []
    for step, group in near.groupby("onset_step", sort=True):
        row: dict[str, Any] = {
            "onset_step": int(step),
            "time_since_onset_s": float(step * dt),
            "n": int(len(group)),
            "physical_md2_mean": float(group["process_md2_physical"].mean()),
            "augmented_md2_mean": float(group["process_md2_augmented"].mean()),
            "kf_pred_physical_error_norm_rms": float(
                np.sqrt(np.mean(group["kf_pred_physical_error_norm"] ** 2))
            ),
            "model_residual_physical_norm_rms": float(
                np.sqrt(np.mean(group["model_residual_physical_norm"] ** 2))
            ),
            "inherited_error_physical_norm_rms": float(
                np.sqrt(np.mean(group["inherited_error_physical_norm"] ** 2))
            ),
        }
        for state in AUGMENTED_STATES:
            vals = group[f"process_residual_{state}"].to_numpy(dtype=float)
            row[f"{state}__residual_mean"] = float(np.mean(vals))
            row[f"{state}__residual_rmse"] = float(np.sqrt(np.mean(vals**2)))
        rows.append(row)
    return pd.DataFrame(rows)


def maybe_make_plots(summary: pd.DataFrame, trace: pd.DataFrame, out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    selected_groups = [
        "first_5_ms",
        "remaining_10_50_ms",
        "recovery_50_100_ms",
        "steady_after_100_ms",
    ]
    pivot = summary[summary["group"].isin(selected_groups)].pivot(
        index="state", columns="group", values="rmse_over_q_std"
    )
    if not pivot.empty:
        ax = pivot.plot(kind="bar", figsize=(11, 5))
        ax.set_ylabel("Residual RMS / sqrt(Q_ii)")
        ax.set_xlabel("State")
        ax.set_title("Process residual inflation by phase")
        ax.grid(axis="y", alpha=0.3)
        fig = ax.get_figure()
        fig.tight_layout()
        fig.savefig(out_dir / "normalized_residual_rmse_by_phase.png", dpi=180)
        plt.close(fig)

    if not trace.empty:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.plot(trace["time_since_onset_s"] * 1000.0, trace["physical_md2_mean"], marker="o", label="4-state")
        ax.plot(trace["time_since_onset_s"] * 1000.0, trace["augmented_md2_mean"], marker="o", label="6-state")
        ax.axhline(4.0, linestyle="--", linewidth=1.0, label="Expected 4-state mean")
        ax.axhline(6.0, linestyle="--", linewidth=1.0, label="Expected 6-state mean")
        ax.set_xlabel("Time since command onset [ms]")
        ax.set_ylabel("Mean process Mahalanobis distance squared")
        ax.set_title("Process mismatch decay after command onset")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "process_md2_vs_onset_time.png", dpi=180)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze first-5-ms affine process residuals.")
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--q-scale", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = load_baseline_metadata(args.metrics)

    warmup_steps = args.warmup_steps
    if warmup_steps is None:
        warmup_steps = int(get_nested(metadata, ["baseline", "warmup_steps"], 50))
    q_scale = args.q_scale
    if q_scale is None:
        q_scale = float(get_nested(metadata, ["model", "process_parameters", "q_scale"], 1.0))

    slip_phi = float(get_nested(metadata, ["model", "process_parameters", "slip_phi"]))
    q_bg = float(get_nested(metadata, ["model", "process_parameters", "q_gyro_bias_discrete"]))
    q_slip = float(get_nested(metadata, ["model", "process_parameters", "q_slip_discrete"]))

    A4, B4, c4, Q4, model_dt = load_physical_model(args.model, q_scale=q_scale)
    replay = pd.read_csv(args.replay)

    required = {
        "episode",
        "episode_row",
        "command_phase",
        "command_changed",
        "time_since_command_onset_s",
        "control_input",
        *[f"true_{name}" for name in AUGMENTED_STATES],
        *[f"pred_error_{name}" for name in PHYSICAL_STATES],
        *[f"error_{name}" for name in PHYSICAL_STATES],
    }
    missing = sorted(required.difference(replay.columns))
    if missing:
        raise ValueError(f"Replay CSV is missing required columns: {missing}")

    sort_cols = ["episode", "episode_row"]
    replay = replay.sort_values(sort_cols).reset_index(drop=True)
    grouped = replay.groupby("episode", sort=False)

    for state in AUGMENTED_STATES:
        replay[f"prev_true_{state}"] = grouped[f"true_{state}"].shift(1)
    for state in PHYSICAL_STATES:
        replay[f"prev_error_{state}"] = grouped[f"error_{state}"].shift(1)
    replay["prev_control_input"] = grouped["control_input"].shift(1)
    replay["delta_control_input"] = replay["control_input"] - replay["prev_control_input"]

    command_cols = [c for c in replay.columns if c.startswith("command__")]
    for col in command_cols:
        replay[f"delta_{col}"] = replay[col] - grouped[col].shift(1)

    valid = replay[
        (replay["episode_row"] >= warmup_steps)
        & (replay["episode_row"] > 0)
        & np.isfinite(replay["control_input"])
    ].copy()
    if valid.empty:
        raise ValueError("No valid transitions remain after warmup.")

    Q6 = np.zeros((6, 6), dtype=float)
    Q6[:4, :4] = Q4
    Q6[4, 4] = q_bg
    Q6[5, 5] = q_slip
    Q6 = project_psd(Q6)
    inv_Q4 = np.linalg.pinv(Q4)
    inv_Q6 = np.linalg.pinv(Q6)
    q_diag = np.diag(Q6)

    detailed_rows: list[dict[str, Any]] = []
    for _, row in valid.iterrows():
        previous4 = np.array([row[f"prev_true_{name}"] for name in PHYSICAL_STATES], dtype=float)
        current4 = np.array([row[f"true_{name}"] for name in PHYSICAL_STATES], dtype=float)
        u = np.array([float(row["control_input"])], dtype=float)
        model_prediction4 = A4 @ previous4 + B4 @ u + c4
        residual4 = current4 - model_prediction4
        residual4[2] = float(wrap_to_pi(residual4[2]))

        previous_bg = float(row["prev_true_gyro_bias_rad_s"])
        current_bg = float(row["true_gyro_bias_rad_s"])
        previous_slip = float(row["prev_true_slip_error_m_s"])
        current_slip = float(row["true_slip_error_m_s"])
        residual6 = np.concatenate(
            [
                residual4,
                np.array(
                    [
                        current_bg - previous_bg,
                        current_slip - slip_phi * previous_slip,
                    ],
                    dtype=float,
                ),
            ]
        )

        previous_post_error4 = np.array(
            [row[f"prev_error_{name}"] for name in PHYSICAL_STATES], dtype=float
        )
        inherited4 = A4 @ previous_post_error4
        kf_pred_error4 = np.array(
            [row[f"pred_error_{name}"] for name in PHYSICAL_STATES], dtype=float
        )
        decomposition_error = kf_pred_error4 - (inherited4 - residual4)

        out = row.to_dict()
        out["analysis_phase"] = phase_label(row)
        out["process_md2_physical"] = float(residual4 @ inv_Q4 @ residual4)
        out["process_md2_augmented"] = float(residual6 @ inv_Q6 @ residual6)
        out["model_residual_physical_norm"] = float(np.linalg.norm(residual4))
        out["inherited_error_physical_norm"] = float(np.linalg.norm(inherited4))
        out["kf_pred_physical_error_norm"] = float(np.linalg.norm(kf_pred_error4))
        out["decomposition_identity_error_norm"] = float(np.linalg.norm(decomposition_error))
        for i, state in enumerate(PHYSICAL_STATES):
            out[f"model_prediction_{state}"] = float(model_prediction4[i])
            out[f"process_residual_{state}"] = float(residual4[i])
            out[f"inherited_error_{state}"] = float(inherited4[i])
            out[f"decomposition_error_{state}"] = float(decomposition_error[i])
        out["process_residual_gyro_bias_rad_s"] = float(residual6[4])
        out["process_residual_slip_error_m_s"] = float(residual6[5])
        for i, state in enumerate(AUGMENTED_STATES):
            out[f"process_residual_over_qstd_{state}"] = float(
                residual6[i] / math.sqrt(max(q_diag[i], 1.0e-30))
            )
        detailed_rows.append(out)

    detailed = pd.DataFrame(detailed_rows)
    groups = [
        "first_5_ms",
        "remaining_10_50_ms",
        "recovery_50_100_ms",
        "steady_after_100_ms",
    ]

    state_summary = summarize_state_residuals(detailed, groups, q_diag)
    joint_summary = summarize_joint(detailed, groups)

    dt = model_dt
    if dt is None:
        dt_candidates = detailed.groupby("episode", sort=False)["time_s"].diff().to_numpy(dtype=float)
        dt_candidates = dt_candidates[np.isfinite(dt_candidates) & (dt_candidates > 0.0)]
        if not len(dt_candidates):
            raise ValueError("Could not infer dt from model or replay CSV.")
        dt = float(np.median(dt_candidates))
    event_trace = build_event_trace(detailed, dt)

    covariance_groups = ["overall", *groups]
    covariance_report = {
        "model": str(args.model),
        "replay": str(args.replay),
        "warmup_steps": int(warmup_steps),
        "dt_s": float(dt),
        "q_scale": float(q_scale),
        "slip_phi": float(slip_phi),
        "q_gyro_bias": float(q_bg),
        "q_slip": float(q_slip),
        "groups": [covariance_comparison(detailed, name, Q6) for name in covariance_groups],
    }

    feature_columns = ["control_input", "delta_control_input", *[f"delta_{c}" for c in command_cols]]
    correlation_rows: list[dict[str, Any]] = []
    first5 = detailed[detailed["analysis_phase"] == "first_5_ms"]
    for subset_name, subset in (("first_5_ms", first5), ("all", detailed)):
        for feature in feature_columns:
            if feature not in subset.columns:
                continue
            for state in AUGMENTED_STATES:
                correlation_rows.append(
                    {
                        "subset": subset_name,
                        "feature": feature,
                        "target": f"process_residual_{state}",
                        "pearson_r": finite_corr(
                            subset[feature], subset[f"process_residual_{state}"]
                        ),
                        "n": int(len(subset)),
                    }
                )
            correlation_rows.append(
                {
                    "subset": subset_name,
                    "feature": feature,
                    "target": "process_md2_augmented",
                    "pearson_r": finite_corr(subset[feature], subset["process_md2_augmented"]),
                    "n": int(len(subset)),
                }
            )
    correlations = pd.DataFrame(correlation_rows)

    first5_columns = [
        "episode",
        "control_step",
        "time_s",
        "time_since_command_onset_s",
        "control_input",
        "prev_control_input",
        "delta_control_input",
        *command_cols,
        *[f"delta_{c}" for c in command_cols],
        "process_md2_physical",
        "process_md2_augmented",
        "model_residual_physical_norm",
        "inherited_error_physical_norm",
        "kf_pred_physical_error_norm",
        "decomposition_identity_error_norm",
        *[f"process_residual_{s}" for s in AUGMENTED_STATES],
        *[f"process_residual_over_qstd_{s}" for s in AUGMENTED_STATES],
        *[f"inherited_error_{s}" for s in PHYSICAL_STATES],
        *[f"pred_error_{s}" for s in PHYSICAL_STATES],
    ]
    first5_detail = first5[[c for c in first5_columns if c in first5.columns]].copy()
    first5_detail = first5_detail.sort_values("process_md2_augmented", ascending=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(args.out_dir / "process_residual_samples.csv", index=False)
    state_summary.to_csv(args.out_dir / "process_residual_state_summary.csv", index=False)
    joint_summary.to_csv(args.out_dir / "process_residual_joint_summary.csv", index=False)
    event_trace.to_csv(args.out_dir / "process_residual_event_trace.csv", index=False)
    correlations.to_csv(args.out_dir / "process_residual_input_correlations.csv", index=False)
    first5_detail.to_csv(args.out_dir / "first5_transition_details.csv", index=False)
    (args.out_dir / "process_residual_covariance_report.json").write_text(
        json.dumps(covariance_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    maybe_make_plots(state_summary, event_trace, args.out_dir)

    print("=== First-5-ms process residual analysis ===")
    print(f"transitions evaluated : {len(detailed):,}")
    print(f"first-5-ms events     : {len(first5):,}")
    print(f"dt                    : {dt:.9g} s")
    print(f"slip phi              : {slip_phi:.9g}")
    print("\nJoint residual consistency:")
    print(joint_summary.to_string(index=False))

    decomposition_max = float(detailed["decomposition_identity_error_norm"].max())
    print(f"\nDecomposition identity max error: {decomposition_max:.3e}")

    selected = state_summary[
        state_summary["group"].isin(["first_5_ms", "remaining_10_50_ms", "steady_after_100_ms"])
    ][["group", "state", "rmse", "q_std", "rmse_over_q_std", "mean_over_q_std"]]
    print("\nState residual summary:")
    print(selected.to_string(index=False))

    print("\nSaved:")
    for name in (
        "process_residual_samples.csv",
        "process_residual_state_summary.csv",
        "process_residual_joint_summary.csv",
        "process_residual_event_trace.csv",
        "process_residual_input_correlations.csv",
        "first5_transition_details.csv",
        "process_residual_covariance_report.json",
        "normalized_residual_rmse_by_phase.png",
        "process_md2_vs_onset_time.png",
    ):
        path = args.out_dir / name
        if path.exists():
            print(f"  - {path}")


if __name__ == "__main__":
    main()
