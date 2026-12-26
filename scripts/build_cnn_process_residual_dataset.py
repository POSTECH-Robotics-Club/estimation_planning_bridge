#!/usr/bin/env python3
"""Build a CNN process-residual dataset from randomized MuJoCo episodes.

This script converts an aligned randomized collector CSV into supervised labels
for learning nominal process-model error.

Nominal model
-------------
    x[k] = A_d x[k-1] + B_d u[k-1->k] + c + r[k]

For the current ``collect_ukf_slip_dataset.py`` / randomized-collector row
semantics, row k stores:

    * ground-truth state and measurements at the END of interval k,
    * average actuator torque applied DURING that interval.

Therefore the default ``--control-alignment end-row`` uses:

    previous truth : row k-1
    control        : row k
    target truth   : row k

and constructs

    r[k] = x_true[k] - (A_d x_true[k-1] + B_d u[row k] + c).

The first ``--warmup-steps`` control steps of every episode are excluded from
OUTPUT, but the immediately preceding row is still allowed as the source state
for the first retained transition. With the default 200 Hz collector and
``--warmup-steps 20``, this removes the first 100 ms while retaining the label
for control_step == 20 from control_step == 19 -> 20.

The identified model may save its four physical states in any order. State
names are mapped semantically and reordered to the canonical output order:

    [position, velocity, pitch, pitch_rate]

Pitch residuals are wrapped to [-pi, pi).

Typical use
-----------
python3 scripts/build_cnn_process_residual_dataset.py \\
  --csv datasets/cnn_randomized_train_v001.csv \\
  --model models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \\
  --out datasets/cnn_randomized_train_v001_process_residual.csv \\
  --warmup-steps 20 \\
  --control-column actuator_torque_sum_nm \\
  --control-alignment end-row

The output keeps every column from the CURRENT/target row and appends nominal
prediction and process-residual columns. Domain-randomization columns therefore
remain available for analysis, but should not automatically be used as CNN
inputs.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


CANONICAL_STATE_NAMES: tuple[str, ...] = (
    "position_m",
    "velocity_m_s",
    "pitch_rad",
    "pitch_rate_rad_s",
)

TRUTH_COLUMNS_CANONICAL: tuple[str, ...] = (
    "state_position_true_m",
    "state_velocity_true_m_s",
    "state_pitch_true_rad",
    "state_pitch_rate_true_rad_s",
)

MODEL_STATE_ALIASES: dict[str, tuple[str, ...]] = {
    "position": (
        "state_position_true_m",
        "position_m",
        "forward_position_m",
        "x_m",
    ),
    "velocity": (
        "state_velocity_true_m_s",
        "body_forward_vel_true_m_s",
        "velocity_m_s",
        "forward_vel_true_m_s",
        "vx_body_m_s",
    ),
    "pitch": (
        "state_pitch_true_rad",
        "pitch_rad",
        "theta_rad",
        "body_pitch_rad",
    ),
    "pitch_rate": (
        "state_pitch_rate_true_rad_s",
        "pitch_rate_rad_s",
        "wy_rad_s",
        "theta_dot_rad_s",
    ),
}

SEMANTIC_ORDER: tuple[str, ...] = (
    "position",
    "velocity",
    "pitch",
    "pitch_rate",
)

CONTROL_FALLBACKS: tuple[str, ...] = (
    "actuator_torque_sum_nm",
    "actuator_torque_for_next_transition_nm",
    "lqr_motor_vel_cmd_rad_s",
    "motor_cmd_for_next_transition_rad_s",
)

PREDICTION_COLUMNS: tuple[str, ...] = (
    "nominal_pred_position_m",
    "nominal_pred_velocity_m_s",
    "nominal_pred_pitch_rad",
    "nominal_pred_pitch_rate_rad_s",
)

RESIDUAL_COLUMNS: tuple[str, ...] = (
    "target_process_residual_position_m",
    "target_process_residual_velocity_m_s",
    "target_process_residual_pitch_rad",
    "target_process_residual_pitch_rate_rad_s",
)


@dataclass(frozen=True)
class IdentifiedModel:
    A: np.ndarray
    B: np.ndarray
    c: np.ndarray
    Q: np.ndarray
    state_names: tuple[str, ...]
    control_names: tuple[str, ...]
    dt: float | None


@dataclass(frozen=True)
class CanonicalModel:
    A: np.ndarray
    B: np.ndarray
    c: np.ndarray
    Q: np.ndarray
    source_state_names: tuple[str, ...]
    source_indices: tuple[int, ...]
    control_names: tuple[str, ...]
    dt: float | None


def wrap_to_pi(value: float | np.ndarray) -> float | np.ndarray:
    wrapped = (np.asarray(value) + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped) if np.ndim(wrapped) == 0 else wrapped


def project_psd(matrix: np.ndarray, eigenvalue_floor: float = 1.0e-15) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    matrix = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.maximum(eigvals, eigenvalue_floor)
    out = (eigvecs * eigvals) @ eigvecs.T
    return 0.5 * (out + out.T)


def load_identified_model(path: Path) -> IdentifiedModel:
    if not path.exists():
        raise FileNotFoundError(f"Identified model not found: {path}")

    with np.load(path, allow_pickle=False) as archive:
        required = {"A_d", "B_d", "c", "Q", "state_names", "control_names"}
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"Model archive is missing arrays: {missing}")

        A = np.asarray(archive["A_d"], dtype=float)
        B = np.asarray(archive["B_d"], dtype=float)
        c = np.asarray(archive["c"], dtype=float).reshape(-1)
        Q = np.asarray(archive["Q"], dtype=float)
        state_names = tuple(str(item) for item in archive["state_names"].tolist())
        control_names = tuple(str(item) for item in archive["control_names"].tolist())

        dt: float | None = None
        if "dt" in archive.files:
            raw_dt = float(np.asarray(archive["dt"]).reshape(()))
            if np.isfinite(raw_dt) and raw_dt > 0.0:
                dt = raw_dt

    if A.shape != (4, 4):
        raise ValueError(f"Expected A_d shape (4,4), got {A.shape}")
    if B.shape == (4,):
        B = B.reshape(4, 1)
    if B.shape[0] != 4:
        raise ValueError(f"Expected B_d first dimension 4, got {B.shape}")
    if c.shape != (4,):
        raise ValueError(f"Expected c shape (4,), got {c.shape}")
    if Q.shape != (4, 4):
        raise ValueError(f"Expected Q shape (4,4), got {Q.shape}")
    if len(state_names) != 4:
        raise ValueError(f"Expected four state names, got {state_names}")
    if len(control_names) != B.shape[1]:
        raise ValueError(
            "Number of saved control names does not match B_d: "
            f"{len(control_names)} names vs B shape {B.shape}"
        )

    for name, array in {"A_d": A, "B_d": B, "c": c, "Q": Q}.items():
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or Inf")

    return IdentifiedModel(
        A=A,
        B=B,
        c=c,
        Q=project_psd(Q),
        state_names=state_names,
        control_names=control_names,
        dt=dt,
    )


def semantic_state_index(state_names: Sequence[str], semantic: str) -> int:
    aliases = MODEL_STATE_ALIASES[semantic]
    matches = [i for i, name in enumerate(state_names) if name in aliases]
    if len(matches) != 1:
        raise ValueError(
            f"Could not uniquely identify semantic state {semantic!r} in "
            f"saved state names {list(state_names)}. Recognized aliases: {list(aliases)}"
        )
    return matches[0]


def canonicalize_model(model: IdentifiedModel) -> CanonicalModel:
    indices = tuple(semantic_state_index(model.state_names, s) for s in SEMANTIC_ORDER)
    idx = np.asarray(indices, dtype=int)
    return CanonicalModel(
        A=model.A[np.ix_(idx, idx)],
        B=model.B[idx, :],
        c=model.c[idx],
        Q=model.Q[np.ix_(idx, idx)],
        source_state_names=model.state_names,
        source_indices=indices,
        control_names=model.control_names,
        dt=model.dt,
    )


def infer_dataset_dt(df: pd.DataFrame) -> float:
    if "control_dt_s" in df.columns:
        values = pd.to_numeric(df["control_dt_s"], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values) & (values > 0.0)]
        if len(values):
            return float(np.median(values))

    if "time_s" not in df.columns:
        raise ValueError("Dataset has neither control_dt_s nor time_s; cannot infer dt.")

    diffs = (
        df.groupby("episode", sort=False)["time_s"]
        .diff()
        .to_numpy(dtype=float)
    )
    diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if not len(diffs):
        raise ValueError("Could not infer positive dataset sample time.")
    return float(np.median(diffs))


def choose_control_columns(
    df: pd.DataFrame,
    model: CanonicalModel,
    explicit: str,
) -> list[str]:
    if explicit:
        cols = [item.strip() for item in explicit.split(",") if item.strip()]
        if len(cols) != model.B.shape[1]:
            raise ValueError(
                f"--control-column specifies {len(cols)} column(s), but model B has "
                f"{model.B.shape[1]} input(s)."
            )
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Explicit control column(s) missing from CSV: {missing}")
        return cols

    # Exact model control names first.
    if all(name in df.columns for name in model.control_names):
        return list(model.control_names)

    # Current project uses one scalar torque input. Translate the aligned-fit
    # control name to the original collector's end-row torque column.
    if model.B.shape[1] == 1:
        saved = model.control_names[0]
        candidates: list[str] = [saved]
        if saved == "actuator_torque_for_next_transition_nm":
            candidates.append("actuator_torque_sum_nm")
        elif saved == "motor_cmd_for_next_transition_rad_s":
            candidates.append("lqr_motor_vel_cmd_rad_s")
        candidates.extend(CONTROL_FALLBACKS)
        for candidate in candidates:
            if candidate in df.columns:
                return [candidate]

    raise ValueError(
        "Could not infer dataset control column(s). "
        f"Model controls are {model.control_names}; pass --control-column explicitly."
    )


def validate_required_columns(df: pd.DataFrame) -> None:
    required = ["episode", *TRUTH_COLUMNS_CANONICAL]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if "control_step" not in df.columns and "time_s" not in df.columns:
        raise ValueError("Dataset needs control_step or time_s to verify transition order.")


def sort_dataset(df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = ["episode"]
    if "control_step" in df.columns:
        sort_cols.append("control_step")
    else:
        sort_cols.append("time_s")
    return df.sort_values(sort_cols, kind="stable").reset_index(drop=True)


def is_contiguous_transition(
    prev: pd.Series,
    curr: pd.Series,
    *,
    dataset_dt: float,
    max_dt_factor: float,
) -> bool:
    if "control_step" in prev.index and "control_step" in curr.index:
        a = float(prev["control_step"])
        b = float(curr["control_step"])
        if not (np.isfinite(a) and np.isfinite(b) and math.isclose(b - a, 1.0, abs_tol=1e-9)):
            return False

    if "time_s" in prev.index and "time_s" in curr.index:
        t0 = float(prev["time_s"])
        t1 = float(curr["time_s"])
        dt = t1 - t0
        if not np.isfinite(dt) or dt <= 0.0:
            return False
        if dataset_dt > 0.0 and dt > max_dt_factor * dataset_dt:
            return False

    return True


def row_state(row: pd.Series) -> np.ndarray:
    return row[list(TRUTH_COLUMNS_CANONICAL)].to_numpy(dtype=float)


def row_control(
    group: pd.DataFrame,
    target_index: int,
    control_columns: Sequence[str],
    alignment: str,
) -> np.ndarray:
    if target_index <= 0:
        raise ValueError("target_index must be >= 1")
    source_index = target_index if alignment == "end-row" else target_index - 1
    return group.iloc[source_index][list(control_columns)].to_numpy(dtype=float)


def warmup_keep(row: pd.Series, target_local_index: int, warmup_steps: int) -> bool:
    if warmup_steps <= 0:
        return True
    if "control_step" in row.index:
        value = float(row["control_step"])
        return np.isfinite(value) and value >= warmup_steps
    # Fallback when control_step is unavailable: interpret warmup_steps as
    # number of initial target rows to skip.
    return target_local_index >= warmup_steps


def build_residual_dataset(
    df: pd.DataFrame,
    model: CanonicalModel,
    control_columns: Sequence[str],
    *,
    alignment: str,
    warmup_steps: int,
    dataset_dt: float,
    max_dt_factor: float,
    skip_fallen: bool,
) -> tuple[pd.DataFrame, dict[str, int]]:
    output_rows: list[dict[str, object]] = []
    stats = {
        "episodes_seen": 0,
        "candidate_transitions": 0,
        "written_transitions": 0,
        "skipped_warmup": 0,
        "skipped_noncontiguous": 0,
        "skipped_nonfinite": 0,
        "skipped_fallen": 0,
    }

    for _, group in df.groupby("episode", sort=False):
        stats["episodes_seen"] += 1
        group = group.reset_index(drop=True)
        if len(group) < 2:
            continue

        for target_idx in range(1, len(group)):
            stats["candidate_transitions"] += 1
            prev = group.iloc[target_idx - 1]
            curr = group.iloc[target_idx]

            if not warmup_keep(curr, target_idx, warmup_steps):
                stats["skipped_warmup"] += 1
                continue

            if not is_contiguous_transition(
                prev,
                curr,
                dataset_dt=dataset_dt,
                max_dt_factor=max_dt_factor,
            ):
                stats["skipped_noncontiguous"] += 1
                continue

            if skip_fallen and "is_fallen" in group.columns:
                prev_fallen = float(prev["is_fallen"])
                curr_fallen = float(curr["is_fallen"])
                if (np.isfinite(prev_fallen) and prev_fallen != 0.0) or (
                    np.isfinite(curr_fallen) and curr_fallen != 0.0
                ):
                    stats["skipped_fallen"] += 1
                    continue

            try:
                x_prev = row_state(prev)
                x_true = row_state(curr)
                u = row_control(group, target_idx, control_columns, alignment)
            except (TypeError, ValueError):
                stats["skipped_nonfinite"] += 1
                continue

            if not (
                np.isfinite(x_prev).all()
                and np.isfinite(x_true).all()
                and np.isfinite(u).all()
            ):
                stats["skipped_nonfinite"] += 1
                continue

            x_pred = model.A @ x_prev + model.B @ u + model.c
            x_pred = np.asarray(x_pred, dtype=float).reshape(4)
            x_pred[2] = float(wrap_to_pi(x_pred[2]))

            residual = x_true - x_pred
            residual[2] = float(wrap_to_pi(residual[2]))

            out = curr.to_dict()
            out["transition_source_control_step"] = (
                float(prev["control_step"]) if "control_step" in group.columns else target_idx - 1
            )
            out["transition_target_control_step"] = (
                float(curr["control_step"]) if "control_step" in group.columns else target_idx
            )
            if "time_s" in group.columns:
                out["transition_source_time_s"] = float(prev["time_s"])
                out["transition_target_time_s"] = float(curr["time_s"])
                out["transition_dt_s"] = float(curr["time_s"] - prev["time_s"])
            else:
                out["transition_source_time_s"] = np.nan
                out["transition_target_time_s"] = np.nan
                out["transition_dt_s"] = dataset_dt

            for i, name in enumerate(PREDICTION_COLUMNS):
                out[name] = float(x_pred[i])
            for i, name in enumerate(RESIDUAL_COLUMNS):
                out[name] = float(residual[i])

            # Handy diagnostics. These are labels/analysis aids, not mandatory
            # CNN features.
            out["target_process_residual_abs_velocity_m_s"] = float(abs(residual[1]))
            out["target_process_residual_abs_pitch_rate_rad_s"] = float(abs(residual[3]))
            out["target_process_residual_l2"] = float(np.linalg.norm(residual))

            output_rows.append(out)
            stats["written_transitions"] += 1

    if not output_rows:
        raise ValueError("No residual rows were produced. Check warmup, continuity, and column names.")

    return pd.DataFrame(output_rows), stats


def residual_summary(df: pd.DataFrame) -> dict[str, object]:
    result: dict[str, object] = {}
    for column in RESIDUAL_COLUMNS:
        values = df[column].to_numpy(dtype=float)
        result[column] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "rmse": float(np.sqrt(np.mean(values**2))),
            "mae": float(np.mean(np.abs(values))),
            "p95_abs": float(np.quantile(np.abs(values), 0.95)),
            "p99_abs": float(np.quantile(np.abs(values), 0.99)),
            "max_abs": float(np.max(np.abs(values))),
        }
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build nominal process-residual labels for temporal CNN training."
    )
    p.add_argument("--csv", required=True, type=Path, help="Randomized collector CSV")
    p.add_argument("--model", required=True, type=Path, help="nominal_dynamics.npz")
    p.add_argument("--out", required=True, type=Path, help="Output residual CSV")
    p.add_argument(
        "--warmup-steps",
        type=int,
        default=20,
        help="Exclude target rows with control_step < this value (default: 20 = 100 ms at 200 Hz).",
    )
    p.add_argument(
        "--control-column",
        default="",
        help=(
            "Explicit control column. For multi-input models, comma-separate columns. "
            "Default: infer from model/current project aliases."
        ),
    )
    p.add_argument(
        "--control-alignment",
        choices=["end-row", "start-row"],
        default="end-row",
        help=(
            "end-row: target row k stores input applied during k-1->k (current collector); "
            "start-row: source row k-1 stores that transition input."
        ),
    )
    p.add_argument(
        "--dt-tolerance",
        type=float,
        default=1.0e-6,
        help="Relative tolerance when comparing saved discrete-model dt with dataset dt.",
    )
    p.add_argument(
        "--max-dt-factor",
        type=float,
        default=1.5,
        help="Skip a transition if its time gap exceeds factor * median dataset dt.",
    )
    p.add_argument(
        "--keep-fallen",
        action="store_true",
        help="Keep transitions touching is_fallen != 0. Default: skip them.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")
    if args.dt_tolerance < 0.0:
        raise ValueError("--dt-tolerance must be >= 0")
    if args.max_dt_factor <= 1.0:
        raise ValueError("--max-dt-factor must be > 1")
    if not args.csv.exists():
        raise FileNotFoundError(f"CSV not found: {args.csv}")

    print(f"Loading CSV: {args.csv}")
    df = pd.read_csv(args.csv)
    validate_required_columns(df)
    df = sort_dataset(df)
    dataset_dt = infer_dataset_dt(df)

    identified = load_identified_model(args.model)
    model = canonicalize_model(identified)
    control_columns = choose_control_columns(df, model, args.control_column)

    if model.dt is not None:
        diff = abs(model.dt - dataset_dt)
        tol = args.dt_tolerance * max(abs(model.dt), abs(dataset_dt), 1.0e-12)
        if diff > tol:
            raise ValueError(
                "Discrete model dt does not match dataset dt: "
                f"model={model.dt:.12g} s, dataset={dataset_dt:.12g} s, "
                f"difference={diff:.3e} > tolerance={tol:.3e}. "
                "Refit the discrete model at the dataset sample time rather than reusing A_d/B_d."
            )

    print("\n=== MODEL / DATASET ===")
    print(f"rows                    : {len(df):,}")
    print(f"episodes                : {df['episode'].nunique()}")
    print(f"dataset dt              : {dataset_dt:.9g} s")
    print(f"model dt                : {model.dt if model.dt is not None else 'not saved'}")
    print(f"saved state order       : {list(model.source_state_names)}")
    print(f"canonical reorder idx   : {list(model.source_indices)}")
    print(f"canonical state order   : {list(CANONICAL_STATE_NAMES)}")
    print(f"model control names     : {list(model.control_names)}")
    print(f"dataset control columns : {control_columns}")
    print(f"control alignment       : {args.control_alignment}")
    print(f"warmup                  : control_step >= {args.warmup_steps}")

    out_df, stats = build_residual_dataset(
        df,
        model,
        control_columns,
        alignment=args.control_alignment,
        warmup_steps=args.warmup_steps,
        dataset_dt=dataset_dt,
        max_dt_factor=args.max_dt_factor,
        skip_fallen=not args.keep_fallen,
    )

    summary = residual_summary(out_df)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    metadata = {
        "source_csv": str(args.csv),
        "nominal_model": str(args.model),
        "output_csv": str(args.out),
        "row_semantics": (
            "target/current row keeps end-of-interval truth/measurements; process residual uses "
            "previous-row truth and selected transition control according to control_alignment"
        ),
        "control_alignment": args.control_alignment,
        "control_columns": control_columns,
        "warmup_steps": int(args.warmup_steps),
        "dataset_dt_s": float(dataset_dt),
        "model_dt_s": None if model.dt is None else float(model.dt),
        "saved_model_state_names": list(model.source_state_names),
        "canonical_state_names": list(CANONICAL_STATE_NAMES),
        "canonical_truth_columns": list(TRUTH_COLUMNS_CANONICAL),
        "prediction_columns": list(PREDICTION_COLUMNS),
        "residual_columns": list(RESIDUAL_COLUMNS),
        "transition_stats": stats,
        "residual_summary": summary,
    }
    metadata_path = args.out.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== TRANSITION STATS ===")
    for key, value in stats.items():
        print(f"{key:24s}: {value:,}")

    print("\n=== PROCESS RESIDUAL SUMMARY ===")
    for name, values in summary.items():
        print(
            f"{name:44s} "
            f"RMSE={values['rmse']:.6g} | MAE={values['mae']:.6g} | "
            f"p95|r|={values['p95_abs']:.6g} | p99|r|={values['p99_abs']:.6g} | "
            f"max|r|={values['max_abs']:.6g}"
        )

    print(f"\nSaved residual dataset : {args.out}")
    print(f"Saved metadata         : {metadata_path}")
    print(f"Output rows            : {len(out_df):,}")
    print("\nNext: analyze domain-condition effects and held-out learnability of the residual targets.")


if __name__ == "__main__":
    main()
