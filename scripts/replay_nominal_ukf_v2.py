#!/usr/bin/env python3
"""Replay the six-state balancing-robot UKF on the aligned MuJoCo dataset.

This evaluator matches the row semantics of collect_ukf_slip_dataset.py:
row k stores the state/measurements at the end of interval k and the average
actuator torque applied during that interval. Therefore, after initializing
from the first row of each episode, transition row i-1 -> row i uses the torque
stored in row i.

The script intentionally does not use the MLP by default. It is the nominal
UKF baseline for validating dynamics, sign conventions, Q/R, and observability.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.estimation import (  # noqa: E402
    BalancingRobotUKF,
    ControlInput,
    ProcessNoise,
    RobotParams,
    SensorMeasurements,
    SensorNoise,
    UKFConfig,
)

STATE_NAMES = (
    "position_m",
    "velocity_m_s",
    "pitch_rad",
    "pitch_rate_rad_s",
    "gyro_bias_rad_s",
    "slip_error_m_s",
)

TRUTH_COLUMNS = (
    "state_position_true_m",
    "state_velocity_true_m_s",
    "state_pitch_true_rad",
    "state_pitch_rate_true_rad_s",
    "state_gyro_bias_true_rad_s",
    "state_slip_error_true_m_s",
)

REQUIRED_COLUMNS = (
    "episode",
    "time_s",
    "actuator_torque_sum_nm",
    "gyro_pitch_rate_meas_rad_s",
    "encoder_forward_vel_meas_m_s",
    "vision_forward_position_meas_m",
    "vision_forward_velocity_meas_m_s",
    *TRUTH_COLUMNS,
)


def wrap_to_pi(angle: float | np.ndarray) -> float | np.ndarray:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def finite_float(value: object) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def rmse_mae_max(error: np.ndarray) -> dict[str, float]:
    error = np.asarray(error, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "max_abs_error": float(np.max(np.abs(error))),
        "bias": float(np.mean(error)),
    }


def covariance_diag_dict(covariance: np.ndarray) -> dict[str, float]:
    diag = np.diag(np.asarray(covariance, dtype=float))
    return {f"ukf_var_{name}": float(diag[i]) for i, name in enumerate(STATE_NAMES)}


def get_dt(df: pd.DataFrame, explicit_dt: float | None) -> float:
    if explicit_dt is not None:
        if not np.isfinite(explicit_dt) or explicit_dt <= 0.0:
            raise ValueError("--dt must be finite and positive.")
        return float(explicit_dt)

    if "control_dt_s" in df.columns:
        values = df["control_dt_s"].to_numpy(dtype=float)
        values = values[np.isfinite(values) & (values > 0.0)]
        if len(values):
            return float(np.median(values))

    diffs = df.groupby("episode", sort=False)["time_s"].diff().to_numpy(dtype=float)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if not len(diffs):
        raise ValueError("Could not infer filter dt. Pass --dt explicitly.")
    return float(np.median(diffs))


def initial_state_from_row(row: pd.Series, pitch_source: str) -> np.ndarray:
    position = float(row["vision_forward_position_meas_m"])
    velocity = float(row["vision_forward_velocity_meas_m_s"])
    if pitch_source == "truth":
        pitch = float(row["state_pitch_true_rad"])
    elif pitch_source == "zero":
        pitch = 0.0
    else:
        raise ValueError(f"Unknown pitch source: {pitch_source}")

    gyro = float(row["gyro_pitch_rate_meas_rad_s"])
    encoder = float(row["encoder_forward_vel_meas_m_s"])
    slip = encoder - velocity
    return np.array([position, velocity, pitch, gyro, 0.0, slip], dtype=float)


def truth_state(row: pd.Series) -> np.ndarray:
    return row[list(TRUTH_COLUMNS)].to_numpy(dtype=float)


def state_error(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    error = np.asarray(estimate, dtype=float) - np.asarray(truth, dtype=float)
    error[2] = float(wrap_to_pi(error[2]))
    return error


def chi_square_interval(probability: float, dof: int) -> tuple[float, float] | None:
    try:
        from scipy.stats import chi2
    except ImportError:
        return None
    tail = 0.5 * (1.0 - probability)
    return float(chi2.ppf(tail, dof)), float(chi2.ppf(1.0 - tail, dof))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Replay the aligned six-state nominal UKF baseline.")
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/ukf_nominal_v2.csv"))
    p.add_argument("--dt", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--init-pitch-source", choices=["truth", "zero"], default="truth")

    # Physical model; defaults match the current CAD/URDF model.
    p.add_argument("--body-mass", type=float, default=1.0685)
    p.add_argument("--wheel-mass", type=float, default=0.040546)
    p.add_argument("--body-pitch-inertia", type=float, default=0.0048402)
    p.add_argument("--wheel-axle-inertia", type=float, default=3.2352e-5)
    p.add_argument("--com-height", type=float, default=0.0828)
    p.add_argument("--wheel-radius", type=float, default=0.037)
    p.add_argument("--linear-damping", type=float, default=0.02)
    p.add_argument("--pitch-damping", type=float, default=0.002)
    p.add_argument("--slip-time-constant", type=float, default=0.25)

    # Continuous process-noise spectral densities.
    p.add_argument("--q-linear-accel", type=float, default=0.30)
    p.add_argument("--q-angular-accel", type=float, default=1.50)
    p.add_argument("--q-gyro-bias", type=float, default=1.0e-6)
    p.add_argument("--q-slip", type=float, default=0.20)

    # Measurement standard deviations. Defaults match collector injection.
    p.add_argument("--gyro-std", type=float, default=0.010)
    p.add_argument("--encoder-velocity-std", type=float, default=0.000523259)
    p.add_argument("--vision-position-std", type=float, default=0.005)
    p.add_argument("--vision-velocity-std", type=float, default=0.030)

    p.add_argument("--ukf-alpha", type=float, default=0.2)
    p.add_argument("--oracle-slip", action="store_true", help="Debug only: fuse true slip as an MLP pseudo-measurement.")
    p.add_argument("--oracle-slip-std", type=float, default=0.01)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")

    df = pd.read_csv(args.csv)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    sort_columns = ["episode", "control_step"] if "control_step" in df.columns else ["episode", "time_s"]
    df = df.sort_values(sort_columns).reset_index(drop=True)
    required_numeric = list(REQUIRED_COLUMNS[1:])
    numeric = df[required_numeric].replace([np.inf, -np.inf], np.nan)
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError(f"Required columns contain NaN/Inf: {bad}")

    dt = get_dt(df, args.dt)
    params = RobotParams(
        body_mass=args.body_mass,
        wheel_mass=args.wheel_mass,
        body_pitch_inertia=args.body_pitch_inertia,
        wheel_axle_inertia=args.wheel_axle_inertia,
        com_height=args.com_height,
        wheel_radius=args.wheel_radius,
        linear_damping=args.linear_damping,
        pitch_damping=args.pitch_damping,
        slip_time_constant=args.slip_time_constant,
    )
    process_noise = ProcessNoise(
        q_linear_accel=args.q_linear_accel,
        q_angular_accel=args.q_angular_accel,
        q_gyro_bias=args.q_gyro_bias,
        q_slip=args.q_slip,
    )
    sensor_noise = SensorNoise(
        gyro_std=args.gyro_std,
        encoder_velocity_std=args.encoder_velocity_std,
        vision_position_std=args.vision_position_std,
        vision_velocity_std=args.vision_velocity_std,
    )

    output_rows: list[dict[str, float | int]] = []

    for episode, group in df.groupby("episode", sort=False):
        group = group.reset_index(drop=True)
        first = group.iloc[0]
        estimator = BalancingRobotUKF(
            dt=dt,
            robot_params=params,
            process_noise=process_noise,
            sensor_noise=sensor_noise,
            ukf_config=UKFConfig(alpha=args.ukf_alpha),
            initial_mean=initial_state_from_row(first, args.init_pitch_source),
        )

        # Row 0 is the first interval endpoint. Use it only to initialize the
        # filter because the state at the beginning of that interval is not in
        # the CSV. Row i >= 1 predicts from row i-1 using torque stored in row i.
        for local_index, (_, row) in enumerate(group.iterrows()):
            if local_index == 0:
                result = None
                estimate = estimator.mean
                covariance = estimator.covariance
                nis = np.nan
            else:
                mlp_slip = None
                mlp_variance = None
                if args.oracle_slip:
                    mlp_slip = float(row["target_slip_error_m_s"])
                    mlp_variance = float(args.oracle_slip_std**2)

                step_result = estimator.step(
                    ControlInput(torque_sum=float(row["actuator_torque_sum_nm"])),
                    SensorMeasurements(
                        gyro=finite_float(row["gyro_pitch_rate_meas_rad_s"]),
                        encoder_velocity=finite_float(row["encoder_forward_vel_meas_m_s"]),
                        vision_position=finite_float(row["vision_forward_position_meas_m"]),
                        vision_velocity=finite_float(row["vision_forward_velocity_meas_m_s"]),
                        mlp_slip=mlp_slip,
                        mlp_slip_variance=mlp_variance,
                    ),
                )
                result = step_result.update
                estimate = step_result.mean
                covariance = step_result.covariance
                nis = np.nan if result is None else float(result.nis)

            truth = truth_state(row)
            error = state_error(estimate, truth)
            try:
                nees = float(error @ np.linalg.solve(covariance, error))
            except np.linalg.LinAlgError:
                nees = np.nan

            out: dict[str, float | int] = {
                "episode": int(episode),
                "control_step": int(row["control_step"]) if "control_step" in row.index else int(local_index),
                "time_s": float(row["time_s"]),
                "episode_row": int(local_index),
                "is_initial_row": int(local_index == 0),
                "nis": nis,
                "nees": nees,
                "torque_sum_nm": float(row["actuator_torque_sum_nm"]),
            }
            for i, name in enumerate(STATE_NAMES):
                out[f"ukf_{name}"] = float(estimate[i])
                out[f"true_{name}"] = float(truth[i])
                out[f"error_{name}"] = float(error[i])
            out.update(covariance_diag_dict(covariance))
            output_rows.append(out)

    out_df = pd.DataFrame(output_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    eval_df = out_df[out_df["episode_row"] >= args.warmup_steps].copy()
    if eval_df.empty:
        raise ValueError("No evaluation rows remain after --warmup-steps.")

    metrics: dict[str, object] = {
        "dataset": str(args.csv),
        "dt_s": dt,
        "episodes": int(df["episode"].nunique()),
        "rows_total": int(len(out_df)),
        "rows_evaluated": int(len(eval_df)),
        "warmup_steps": int(args.warmup_steps),
        "oracle_slip": bool(args.oracle_slip),
        "state_metrics": {},
    }
    for name in STATE_NAMES:
        metrics["state_metrics"][name] = rmse_mae_max(eval_df[f"error_{name}"].to_numpy(dtype=float))

    nis_values = eval_df["nis"].to_numpy(dtype=float)
    nis_values = nis_values[np.isfinite(nis_values)]
    nees_values = eval_df["nees"].to_numpy(dtype=float)
    nees_values = nees_values[np.isfinite(nees_values)]

    nis_interval = chi_square_interval(0.95, 5 if args.oracle_slip else 4)
    nees_interval = chi_square_interval(0.95, 6)
    consistency: dict[str, object] = {
        "nis_mean": float(np.mean(nis_values)) if len(nis_values) else None,
        "nees_mean": float(np.mean(nees_values)) if len(nees_values) else None,
        "expected_nis_mean": 5 if args.oracle_slip else 4,
        "expected_nees_mean": 6,
    }
    if nis_interval and len(nis_values):
        consistency["nis_95_interval"] = list(nis_interval)
        consistency["nis_fraction_inside_95"] = float(
            np.mean((nis_values >= nis_interval[0]) & (nis_values <= nis_interval[1]))
        )
    if nees_interval and len(nees_values):
        consistency["nees_95_interval"] = list(nees_interval)
        consistency["nees_fraction_inside_95"] = float(
            np.mean((nees_values >= nees_interval[0]) & (nees_values <= nees_interval[1]))
        )
    metrics["consistency"] = consistency

    metrics_path = args.out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Nominal six-state UKF replay ===")
    print(f"dataset             : {args.csv}")
    print(f"output              : {args.out}")
    print(f"dt                  : {dt:.9g} s")
    print(f"episodes            : {metrics['episodes']}")
    print(f"evaluated rows      : {metrics['rows_evaluated']:,}")
    print(f"oracle slip         : {args.oracle_slip}")
    print("\nState metrics after warmup:")
    for name, values in metrics["state_metrics"].items():
        print(
            f"  {name:22s} RMSE={values['rmse']:.6g} | "
            f"MAE={values['mae']:.6g} | max={values['max_abs_error']:.6g} | "
            f"bias={values['bias']:.6g}"
        )
    print("\nConsistency:")
    for key, value in consistency.items():
        print(f"  {key:26s}: {value}")
    print(f"\nSaved replay : {args.out}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
