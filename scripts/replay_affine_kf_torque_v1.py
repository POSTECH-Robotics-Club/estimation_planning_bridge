#!/usr/bin/env python3
"""Replay a six-state affine Kalman filter using identified MuJoCo dynamics.

The identified four-state model is loaded from ``nominal_dynamics.npz``:

    x4[k+1] = A4 x4[k] + B4 u[k] + c4 + w4[k]

The state names saved by ``fit_nominal_dynamics.py`` may be in any order. This
script reorders them into the estimator convention

    x6 = [s, v, theta, omega, b_g, b_s]

where
    s      : forward position [m]
    v      : true body-forward velocity [m/s]
    theta  : pitch angle [rad]
    omega  : pitch rate [rad/s]
    b_g    : gyro bias [rad/s]
    b_s    : slip-induced encoder velocity error [m/s]

The augmented process model is

    [s,v,theta,omega] : identified affine dynamics
    b_g[k+1]          = b_g[k] + w_bg[k]
    b_s[k+1]          = phi_s b_s[k] + w_bs[k]

Measurements are

    z_g = omega + b_g + n_g
    z_e = v + b_s + n_e
    z_p = s + n_p
    z_v = v + n_v

Dataset row alignment
---------------------
The original collector stores at row k the state/measurement at the END of an
interval and the average torque applied DURING that interval. Consequently,
transition row k-1 -> row k uses the torque stored in row k (``end-row``).

The separately aligned CSV created for system identification stores a shifted
``*_for_next_transition_*`` control at row k. In that file transition row k ->
row k+1 uses the control stored in row k (``start-row``).

The default ``--control-alignment auto`` detects these two conventions from the
selected control-column name.

Typical use with the original dataset
-------------------------------------
python3 scripts/replay_affine_kf_torque_v1.py \
  --csv datasets/ukf_nominal_v002.csv \
  --model models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \
  --out runs/kf_affine_torque_v002/replay.csv \
  --control-column actuator_torque_sum_nm \
  --control-alignment end-row \
  --warmup-steps 20

Typical use with the aligned identification dataset
---------------------------------------------------
python3 scripts/replay_affine_kf_torque_v1.py \
  --csv datasets/ukf_nominal_v002_aligned.csv \
  --model models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \
  --out runs/kf_affine_torque_aligned_v002/replay.csv \
  --control-column actuator_torque_for_next_transition_nm \
  --control-alignment start-row \
  --warmup-steps 20
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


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

MEASUREMENT_COLUMNS = (
    "gyro_pitch_rate_meas_rad_s",
    "encoder_forward_vel_meas_m_s",
    "vision_forward_position_meas_m",
    "vision_forward_velocity_meas_m_s",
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

CONTROL_FALLBACKS = (
    "actuator_torque_sum_nm",
    "actuator_torque_for_next_transition_nm",
    "lqr_motor_vel_cmd_rad_s",
    "motor_cmd_for_next_transition_rad_s",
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
class AugmentedModel:
    A: np.ndarray
    B: np.ndarray
    c: np.ndarray
    Q: np.ndarray
    H: np.ndarray
    R: np.ndarray
    dt: float
    slip_phi: float
    q_gyro_bias: float
    q_slip: float
    physical_state_source_order: tuple[str, ...]
    physical_state_reorder_indices: tuple[int, ...]


@dataclass(frozen=True)
class FilterStep:
    predicted_mean: np.ndarray
    predicted_covariance: np.ndarray
    posterior_mean: np.ndarray
    posterior_covariance: np.ndarray
    innovation: np.ndarray
    innovation_covariance: np.ndarray
    kalman_gain: np.ndarray
    nis: float
    innovation_nll: float


class AffineKalmanFilter:
    """Numerically defensive affine Kalman filter with Joseph covariance update."""

    def __init__(
        self,
        model: AugmentedModel,
        initial_mean: np.ndarray,
        initial_covariance: np.ndarray,
        covariance_floor: float,
    ) -> None:
        self.model = model
        self.mean = np.asarray(initial_mean, dtype=float).reshape(6)
        self.covariance_floor = float(covariance_floor)
        self.covariance = project_psd(initial_covariance, self.covariance_floor)

    def step(self, control: float, measurement: np.ndarray) -> FilterStep:
        A = self.model.A
        B = self.model.B
        c = self.model.c
        Q = self.model.Q
        H = self.model.H
        R = self.model.R

        u = np.array([float(control)], dtype=float)
        z = np.asarray(measurement, dtype=float).reshape(H.shape[0])

        x_pred = A @ self.mean + B @ u + c
        P_pred = project_psd(A @ self.covariance @ A.T + Q, self.covariance_floor)

        innovation = z - H @ x_pred
        S = project_psd(H @ P_pred @ H.T + R, self.covariance_floor)
        PHt = P_pred @ H.T

        try:
            K = np.linalg.solve(S, PHt.T).T
            solved_innovation = np.linalg.solve(S, innovation)
        except np.linalg.LinAlgError:
            S_pinv = np.linalg.pinv(S)
            K = PHt @ S_pinv
            solved_innovation = S_pinv @ innovation

        x_post = x_pred + K @ innovation

        # Joseph form is more robust than P = P_pred - K S K^T.
        identity = np.eye(P_pred.shape[0])
        residual_map = identity - K @ H
        P_post = (
            residual_map @ P_pred @ residual_map.T
            + K @ R @ K.T
        )   #Joseph form covariance update

        P_post = project_psd(P_post, self.covariance_floor)

        nis = float(innovation @ solved_innovation)
        sign, logdet = np.linalg.slogdet(S)
        innovation_nll = (
            float(0.5 * (nis + logdet + len(innovation) * math.log(2.0 * math.pi)))  
            if sign > 0.0
            else float("nan")
        ) 

        self.mean = x_post
        self.covariance = P_post

        return FilterStep(
            predicted_mean=x_pred,
            predicted_covariance=P_pred,
            posterior_mean=x_post,
            posterior_covariance=P_post,
            innovation=innovation,
            innovation_covariance=S,
            kalman_gain=K,
            nis=nis,
            innovation_nll=innovation_nll,
        )


# ---------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------


def project_psd(matrix: np.ndarray, eigenvalue_floor: float) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues = np.maximum(eigenvalues, eigenvalue_floor)
    out = (eigenvectors * eigenvalues) @ eigenvectors.T
    return 0.5 * (out + out.T)


def wrap_to_pi(value: float | np.ndarray) -> float | np.ndarray:
    wrapped = (np.asarray(value) + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped) if np.ndim(wrapped) == 0 else wrapped


def state_error(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    error = np.asarray(estimate, dtype=float) - np.asarray(truth, dtype=float)
    error = error.copy()
    error[2] = float(wrap_to_pi(error[2]))
    return error


def rmse_mae_max(error: np.ndarray) -> dict[str, float]:
    error = np.asarray(error, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "max_abs_error": float(np.max(np.abs(error))),
        "bias": float(np.mean(error)),
    }


def chi_square_interval(probability: float, dof: int) -> tuple[float, float] | None:  #confidence interval을 정하는 코드
    try:
        from scipy.stats import chi2
    except ImportError:
        return None
    tail = 0.5 * (1.0 - probability)
    return float(chi2.ppf(tail, dof)), float(chi2.ppf(1.0 - tail, dof))


def matrix_condition_number(matrix: np.ndarray) -> float:   #행렬의 조건수를 구하는 코드로 조건수가 1에 가까울수록 안정적임. 
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if not len(singular_values) or singular_values[-1] <= 0.0:
        return float("inf")
    return float(singular_values[0] / singular_values[-1])


# ---------------------------------------------------------------------------
# Model and dataset loading
# ---------------------------------------------------------------------------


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
    if B.shape != (4, 1):
        raise ValueError(
            "This torque replay currently supports one scalar input. "
            f"Expected B_d shape (4,1), got {B.shape}"
        )
    if c.shape != (4,):
        raise ValueError(f"Expected c shape (4,), got {c.shape}")
    if Q.shape != (4, 4):
        raise ValueError(f"Expected Q shape (4,4), got {Q.shape}")
    if len(state_names) != 4:
        raise ValueError(f"Expected four saved state names, got {state_names}")
    if len(control_names) != 1:
        raise ValueError(f"Expected one saved control name, got {control_names}")

    for name, array in {"A_d": A, "B_d": B, "c": c, "Q": Q}.items():
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or Inf")

    return IdentifiedModel(
        A=A,
        B=B,
        c=c,
        Q=project_psd(Q, 1.0e-15),
        state_names=state_names,
        control_names=control_names,
        dt=dt,
    )


def semantic_state_index(state_names: Sequence[str], semantic: str) -> int:
    aliases = MODEL_STATE_ALIASES[semantic]
    matches = [i for i, name in enumerate(state_names) if name in aliases]
    if len(matches) != 1:
        raise ValueError(
            f"Could not uniquely identify {semantic!r} in saved state names "
            f"{list(state_names)}. Recognized aliases: {list(aliases)}"
        )
    return matches[0]


def reorder_identified_model(
    identified: IdentifiedModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    # Canonical four-state order used by x6[:4]: [s, v, theta, omega].
    indices = (
        semantic_state_index(identified.state_names, "position"),
        semantic_state_index(identified.state_names, "velocity"),
        semantic_state_index(identified.state_names, "pitch"),
        semantic_state_index(identified.state_names, "pitch_rate"),
    )
    A4 = identified.A[np.ix_(indices, indices)]
    B4 = identified.B[np.asarray(indices), :]
    c4 = identified.c[np.asarray(indices)]
    Q4 = identified.Q[np.ix_(indices, indices)]
    return A4, B4, c4, Q4, indices


def infer_dataset_dt(df: pd.DataFrame) -> float:
    if "control_dt_s" in df.columns:
        values = df["control_dt_s"].to_numpy(dtype=float)
        values = values[np.isfinite(values) & (values > 0.0)]
        if len(values):
            return float(np.median(values))

    if "time_s" not in df.columns:
        raise ValueError("Dataset has neither control_dt_s nor time_s.")
    diffs = df.groupby("episode", sort=False)["time_s"].diff().to_numpy(dtype=float)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if not len(diffs):
        raise ValueError("Could not infer dataset sample time.")
    return float(np.median(diffs))


def choose_control_column(
    df: pd.DataFrame,
    model_control_name: str,
    explicit: str,
) -> str:
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"Explicit control column is missing: {explicit}")  
        return explicit

    candidates: list[str] = [model_control_name]
    if model_control_name == "actuator_torque_for_next_transition_nm":
        candidates.append("actuator_torque_sum_nm")
    elif model_control_name == "motor_cmd_for_next_transition_rad_s":
        candidates.append("lqr_motor_vel_cmd_rad_s")
    candidates.extend(CONTROL_FALLBACKS)

    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise ValueError(
        "Could not infer the dataset control column. "
        f"Saved model control is {model_control_name!r}; pass --control-column."
    )


def resolve_control_alignment(requested: str, control_column: str) -> str:
    if requested != "auto":
        return requested
    return "start-row" if "for_next_transition" in control_column else "end-row"


# ---------------------------------------------------------------------------
# Augmented process parameter estimation and model construction
# ---------------------------------------------------------------------------


def select_process_fit_episodes(
    df: pd.DataFrame,
    ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, list[int | str]]:
    episodes = list(pd.unique(df["episode"]))
    if not episodes:
        raise ValueError("Dataset has no episodes.")
    n_fit = max(1, min(len(episodes), int(math.ceil(ratio * len(episodes)))))
    rng = np.random.default_rng(seed)
    selected_indices = np.sort(rng.choice(len(episodes), size=n_fit, replace=False))
    selected = [episodes[int(i)] for i in selected_indices]
    return df[df["episode"].isin(selected)].copy(), selected


def contiguous_pairs(df: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    previous: list[np.ndarray] = []
    following: list[np.ndarray] = []
    for _, group in df.groupby("episode", sort=False):
        values = group[column].to_numpy(dtype=float)
        if len(values) >= 2:
            previous.append(values[:-1])
            following.append(values[1:])
    if not previous:
        return np.empty(0), np.empty(0)
    return np.concatenate(previous), np.concatenate(following)


def estimate_ar1(
    df: pd.DataFrame,
    column: str,
    fixed_phi: float | None,
    phi_bounds: tuple[float, float],
    variance_floor: float,
) -> tuple[float, float, int]:
    current, following = contiguous_pairs(df, column)
    finite = np.isfinite(current) & np.isfinite(following)
    current = current[finite]
    following = following[finite]
    if len(current) < 2:
        raise ValueError(f"Not enough pairs to estimate process for {column}")

    if fixed_phi is None:
        denominator = float(current @ current)
        phi = float(current @ following / denominator) if denominator > 1.0e-20 else 0.0
        phi = float(np.clip(phi, phi_bounds[0], phi_bounds[1]))
    else:
        phi = float(fixed_phi)
        if not np.isfinite(phi) or not phi_bounds[0] <= phi <= phi_bounds[1]:
            raise ValueError(
                f"Fixed phi for {column} must be within {phi_bounds}, got {phi}"
            )

    residual = following - phi * current
    variance = float(np.var(residual, ddof=1)) if len(residual) >= 2 else float(residual[0] ** 2)
    variance = max(variance, variance_floor)
    return phi, variance, int(len(residual))


def build_augmented_model(
    identified: IdentifiedModel,
    dataset_dt: float,
    process_fit_df: pd.DataFrame,
    args: argparse.Namespace,
) -> AugmentedModel:
    if identified.dt is not None:
        difference = abs(identified.dt - dataset_dt)
        tolerance = args.dt_tolerance * max(1.0, abs(identified.dt), abs(dataset_dt))
        if difference > tolerance:
            raise ValueError(
                "Discrete model and dataset sample times do not match: "
                f"model dt={identified.dt:.12g}, dataset dt={dataset_dt:.12g}. "
                "A discrete A_d/B_d model cannot be reused at a different dt."
            )
        dt = identified.dt
    else:
        dt = dataset_dt

    A4, B4, c4, Q4, reorder_indices = reorder_identified_model(identified)
    Q4 = project_psd(args.q_scale * Q4, args.covariance_floor)

    if args.slip_phi is not None and args.slip_time_constant is not None:
        raise ValueError("Use only one of --slip-phi and --slip-time-constant.")

    fixed_slip_phi: float | None = args.slip_phi
    if args.slip_time_constant is not None:
        if args.slip_time_constant <= 0.0:
            raise ValueError("--slip-time-constant must be positive.")
        fixed_slip_phi = math.exp(-dt / args.slip_time_constant)

    slip_phi, estimated_q_slip, _ = estimate_ar1(
        process_fit_df,
        "state_slip_error_true_m_s",
        fixed_phi=fixed_slip_phi,
        phi_bounds=(args.slip_phi_min, args.slip_phi_max),
        variance_floor=args.covariance_floor,
    )
    q_slip = estimated_q_slip if args.q_slip is None else float(args.q_slip)
    if not np.isfinite(q_slip) or q_slip <= 0.0:
        raise ValueError("--q-slip must be finite and positive.")

    _, estimated_q_bg, _ = estimate_ar1(
        process_fit_df,
        "state_gyro_bias_true_rad_s",
        fixed_phi=1.0,
        phi_bounds=(1.0, 1.0),
        variance_floor=args.covariance_floor,
    )
    q_gyro_bias = estimated_q_bg if args.q_gyro_bias is None else float(args.q_gyro_bias)
    if not np.isfinite(q_gyro_bias) or q_gyro_bias <= 0.0:
        raise ValueError("--q-gyro-bias must be finite and positive.")

    A6 = np.zeros((6, 6), dtype=float)
    A6[:4, :4] = A4
    A6[4, 4] = 1.0
    A6[5, 5] = slip_phi

    B6 = np.zeros((6, 1), dtype=float)
    B6[:4, :] = B4

    c6 = np.zeros(6, dtype=float)
    c6[:4] = c4

    Q6 = np.zeros((6, 6), dtype=float)
    Q6[:4, :4] = Q4
    Q6[4, 4] = q_gyro_bias
    Q6[5, 5] = q_slip
    Q6 = project_psd(Q6, args.covariance_floor)

    H = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 1.0, 0.0],  # gyro = omega + b_g
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],  # encoder = v + b_s
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # vision position = s
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # vision velocity = v
        ],
        dtype=float,
    )
    R = np.diag(
        np.square(
            [
                args.gyro_std,
                args.encoder_velocity_std,
                args.vision_position_std,
                args.vision_velocity_std,
            ]
        )
    )
    R = project_psd(R, args.covariance_floor)

    return AugmentedModel(
        A=A6,
        B=B6,
        c=c6,
        Q=Q6,
        H=H,
        R=R,
        dt=dt,
        slip_phi=slip_phi,
        q_gyro_bias=q_gyro_bias,
        q_slip=q_slip,
        physical_state_source_order=identified.state_names,
        physical_state_reorder_indices=reorder_indices,
    )


def observability_diagnostics(A: np.ndarray, H: np.ndarray) -> dict[str, object]:
    n = A.shape[0]
    observability = np.vstack([H @ np.linalg.matrix_power(A, i) for i in range(n)])
    singular_values = np.linalg.svd(observability, compute_uv=False)
    rank = int(np.linalg.matrix_rank(observability))
    return {
        "rank": rank,
        "state_dimension": n,
        "singular_values": singular_values.tolist(),
        "condition_number": matrix_condition_number(observability),
    }


# ---------------------------------------------------------------------------
# Replay helpers
# ---------------------------------------------------------------------------


def measurement_from_row(row: pd.Series) -> np.ndarray:
    return row[list(MEASUREMENT_COLUMNS)].to_numpy(dtype=float)


def truth_from_row(row: pd.Series) -> np.ndarray:
    return row[list(TRUTH_COLUMNS)].to_numpy(dtype=float)


def initial_state_from_row(row: pd.Series, pitch_source: str) -> np.ndarray:
    position = float(row["vision_forward_position_meas_m"])
    velocity = float(row["vision_forward_velocity_meas_m_s"])
    if pitch_source == "truth":
        pitch = float(row["state_pitch_true_rad"])
    elif pitch_source == "zero":
        pitch = 0.0
    else:
        raise ValueError(f"Unknown pitch source: {pitch_source}")

    # The first gyro sample observes omega + b_g. Start with zero bias and put
    # the measurement in omega; P0 lets subsequent dynamics separate them.
    pitch_rate = float(row["gyro_pitch_rate_meas_rad_s"])
    gyro_bias = 0.0
    slip = float(row["encoder_forward_vel_meas_m_s"] - velocity)
    return np.array([position, velocity, pitch, pitch_rate, gyro_bias, slip], dtype=float)


def initial_covariance(args: argparse.Namespace) -> np.ndarray:
    standard_deviations = np.array(
        [
            args.init_position_std,
            args.init_velocity_std,
            args.init_pitch_std,
            args.init_pitch_rate_std,
            args.init_gyro_bias_std,
            args.init_slip_std,
        ],
        dtype=float,
    )
    if not np.isfinite(standard_deviations).all() or np.any(standard_deviations <= 0.0):
        raise ValueError("All initial-state standard deviations must be finite and positive.")
    return np.diag(standard_deviations**2)


def control_for_transition(
    group: pd.DataFrame,
    target_row_index: int,
    control_column: str,
    alignment: str,
) -> float:
    if target_row_index <= 0:
        raise ValueError("target_row_index must be >= 1")
    source_index = target_row_index if alignment == "end-row" else target_row_index - 1
    return float(group.iloc[source_index][control_column])


def covariance_row(prefix: str, covariance: np.ndarray) -> dict[str, float]:
    diagonal = np.diag(np.asarray(covariance, dtype=float))
    return {f"{prefix}_var_{name}": float(diagonal[i]) for i, name in enumerate(STATE_NAMES)}


def append_state_columns(
    output: dict[str, float | int],
    prefix: str,
    values: np.ndarray,
) -> None:
    for i, name in enumerate(STATE_NAMES):
        output[f"{prefix}_{name}"] = float(values[i])


def safe_nees(error: np.ndarray, covariance: np.ndarray) -> float:
    try:
        return float(error @ np.linalg.solve(covariance, error))
    except np.linalg.LinAlgError:
        return float(error @ np.linalg.pinv(covariance) @ error)


# ---------------------------------------------------------------------------
# CLI and main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay a six-state affine KF using identified torque dynamics."
    )
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path, help="Path to nominal_dynamics.npz")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--warmup-steps", type=int, default=20)

    parser.add_argument("--control-column", default="")
    parser.add_argument(
        "--control-alignment",
        choices=["auto", "end-row", "start-row"],
        default="auto",
        help=(
            "end-row: row i stores input for transition i-1->i; "
            "start-row: row i stores input for transition i->i+1."
        ),
    )
    parser.add_argument("--dt-tolerance", type=float, default=1.0e-9)

    parser.add_argument("--init-pitch-source", choices=["truth", "zero"], default="truth")
    parser.add_argument("--init-position-std", type=float, default=0.010)
    parser.add_argument("--init-velocity-std", type=float, default=0.050)
    parser.add_argument("--init-pitch-std", type=float, default=0.030)
    parser.add_argument("--init-pitch-rate-std", type=float, default=0.300)
    parser.add_argument("--init-gyro-bias-std", type=float, default=0.050)
    parser.add_argument("--init-slip-std", type=float, default=0.050)

    parser.add_argument("--q-scale", type=float, default=1.0, help="Scale the identified physical Q4 block.")
    parser.add_argument("--q-gyro-bias", type=float, default=None, help="Discrete per-step variance; default: estimate from truth.")
    parser.add_argument("--q-slip", type=float, default=None, help="Discrete per-step variance; default: estimate from truth.")
    parser.add_argument("--slip-phi", type=float, default=None)
    parser.add_argument("--slip-time-constant", type=float, default=None)
    parser.add_argument("--slip-phi-min", type=float, default=-0.999)
    parser.add_argument("--slip-phi-max", type=float, default=0.999999)
    parser.add_argument("--process-fit-ratio", type=float, default=0.70)
    parser.add_argument("--process-fit-seed", type=int, default=0)

    # Defaults match the collector's injected measurement noise.
    parser.add_argument("--gyro-std", type=float, default=0.010)
    parser.add_argument("--encoder-velocity-std", type=float, default=0.000523259)
    parser.add_argument("--vision-position-std", type=float, default=0.005)
    parser.add_argument("--vision-velocity-std", type=float, default=0.030)

    parser.add_argument("--covariance-floor", type=float, default=1.0e-12)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")
    if not 0.0 < args.process_fit_ratio <= 1.0:
        raise ValueError("--process-fit-ratio must be in (0,1]")
    if not np.isfinite(args.q_scale) or args.q_scale <= 0.0:
        raise ValueError("--q-scale must be finite and positive")
    if not np.isfinite(args.covariance_floor) or args.covariance_floor <= 0.0:
        raise ValueError("--covariance-floor must be finite and positive")
    if args.slip_phi_min > args.slip_phi_max:
        raise ValueError("--slip-phi-min must be <= --slip-phi-max")

    measurement_stds = (
        args.gyro_std,
        args.encoder_velocity_std,
        args.vision_position_std,
        args.vision_velocity_std,
    )
    if not np.isfinite(measurement_stds).all() or any(value <= 0.0 for value in measurement_stds):
        raise ValueError("Measurement standard deviations must be finite and positive")


def main() -> None:
    args = parse_args()
    validate_args(args)

    identified = load_identified_model(args.model)
    df = pd.read_csv(args.csv)

    required_columns = {
        "episode",
        "time_s",
        *TRUTH_COLUMNS,
        *MEASUREMENT_COLUMNS,
    }
    missing = sorted(required_columns.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    sort_columns = ["episode", "control_step"] if "control_step" in df.columns else ["episode", "time_s"]
    df = df.sort_values(sort_columns).reset_index(drop=True)

    control_column = choose_control_column(
        df,
        model_control_name=identified.control_names[0],
        explicit=args.control_column,
    )
    alignment = resolve_control_alignment(args.control_alignment, control_column)

    numeric_columns = [
        "time_s",
        control_column,
        *TRUTH_COLUMNS,
        *MEASUREMENT_COLUMNS,
    ]
    numeric = df[numeric_columns].replace([np.inf, -np.inf], np.nan)
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError(f"Required numeric columns contain NaN/Inf: {bad}")

    dataset_dt = infer_dataset_dt(df)
    process_fit_df, process_fit_episodes = select_process_fit_episodes(
        df,
        ratio=args.process_fit_ratio,
        seed=args.process_fit_seed,
    )
    augmented = build_augmented_model(
        identified=identified,
        dataset_dt=dataset_dt,
        process_fit_df=process_fit_df,
        args=args,
    )
    observability = observability_diagnostics(augmented.A, augmented.H)

    P0 = initial_covariance(args)
    output_rows: list[dict[str, float | int]] = []

    for episode, group in df.groupby("episode", sort=False):
        group = group.reset_index(drop=True)
        if group.empty:
            continue

        first = group.iloc[0]
        estimator = AffineKalmanFilter(
            model=augmented,
            initial_mean=initial_state_from_row(first, args.init_pitch_source),
            initial_covariance=P0,
            covariance_floor=args.covariance_floor,
        )

        for local_index in range(len(group)):
            row = group.iloc[local_index]
            truth = truth_from_row(row)

            if local_index == 0:
                control = float("nan")
                predicted = estimator.mean.copy()
                predicted_covariance = estimator.covariance.copy()
                posterior = estimator.mean.copy()
                posterior_covariance = estimator.covariance.copy()
                innovation = np.full(4, np.nan)
                nis = float("nan")
                innovation_nll = float("nan")
            else:
                control = control_for_transition(
                    group,
                    target_row_index=local_index,
                    control_column=control_column,
                    alignment=alignment,
                )
                step = estimator.step(control, measurement_from_row(row))
                predicted = step.predicted_mean
                predicted_covariance = step.predicted_covariance
                posterior = step.posterior_mean
                posterior_covariance = step.posterior_covariance
                innovation = step.innovation
                nis = step.nis
                innovation_nll = step.innovation_nll

            prediction_error = state_error(predicted, truth)
            posterior_error = state_error(posterior, truth)
            nees = safe_nees(posterior_error, posterior_covariance)

            output: dict[str, float | int] = {
                "episode": int(episode) if isinstance(episode, (int, np.integer)) else str(episode),
                "control_step": int(row["control_step"]) if "control_step" in row.index else int(local_index),
                "time_s": float(row["time_s"]),
                "episode_row": int(local_index),
                "is_initial_row": int(local_index == 0),
                "control_input": control,
                "nis": nis,
                "nees": nees,
                "innovation_nll": innovation_nll,
                "innovation_gyro": float(innovation[0]),
                "innovation_encoder_velocity": float(innovation[1]),
                "innovation_vision_position": float(innovation[2]),
                "innovation_vision_velocity": float(innovation[3]),
            }
            append_state_columns(output, "pred", predicted)
            append_state_columns(output, "kf", posterior)
            append_state_columns(output, "true", truth)
            append_state_columns(output, "pred_error", prediction_error)
            append_state_columns(output, "error", posterior_error)
            output.update(covariance_row("pred", predicted_covariance))
            output.update(covariance_row("kf", posterior_covariance))
            output_rows.append(output)

    out_df = pd.DataFrame(output_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    eval_df = out_df[out_df["episode_row"] >= args.warmup_steps].copy()
    eval_df = eval_df[eval_df["is_initial_row"] == 0]
    if eval_df.empty:
        raise ValueError("No evaluation rows remain after warmup.")

    metrics: dict[str, object] = {
        "dataset": str(args.csv),
        "identified_model": str(args.model),
        "output": str(args.out),
        "model_saved_state_order": list(identified.state_names),
        "model_saved_control_names": list(identified.control_names),
        "canonical_state_order": list(STATE_NAMES),
        "physical_state_reorder_indices": list(augmented.physical_state_reorder_indices),
        "control_column": control_column,
        "control_alignment": alignment,
        "dt_s": augmented.dt,
        "episodes": int(df["episode"].nunique()),
        "rows_total": int(len(out_df)),
        "rows_evaluated": int(len(eval_df)),
        "warmup_steps": int(args.warmup_steps),
        "process_fit_ratio": float(args.process_fit_ratio),
        "process_fit_episode_count": int(len(process_fit_episodes)),
        "process_fit_episodes": [
            int(value) if isinstance(value, (int, np.integer)) else str(value)
            for value in process_fit_episodes
        ],
        "process_parameters": {
            "q_scale": float(args.q_scale),
            "slip_phi": float(augmented.slip_phi),
            "slip_time_constant_s": (
                None
                if augmented.slip_phi <= 0.0 or abs(augmented.slip_phi - 1.0) < 1.0e-15
                else float(-augmented.dt / math.log(augmented.slip_phi))
            ),
            "q_gyro_bias_discrete": float(augmented.q_gyro_bias),
            "q_slip_discrete": float(augmented.q_slip),
            "Q6_diagonal": np.diag(augmented.Q).tolist(),
        },
        "measurement_noise": {
            "gyro_std": float(args.gyro_std),
            "encoder_velocity_std": float(args.encoder_velocity_std),
            "vision_position_std": float(args.vision_position_std),
            "vision_velocity_std": float(args.vision_velocity_std),
            "R_diagonal": np.diag(augmented.R).tolist(),
        },
        "observability": observability,
        "state_metrics": {},
        "prediction_metrics": {},
        "marginal_95_coverage": {},
    }

    for name in STATE_NAMES:
        metrics["state_metrics"][name] = rmse_mae_max(
            eval_df[f"error_{name}"].to_numpy(dtype=float)
        )
        metrics["prediction_metrics"][name] = rmse_mae_max(
            eval_df[f"pred_error_{name}"].to_numpy(dtype=float)
        )
        error = eval_df[f"error_{name}"].to_numpy(dtype=float)
        variance = eval_df[f"kf_var_{name}"].to_numpy(dtype=float)
        sigma = np.sqrt(np.maximum(variance, 0.0))
        metrics["marginal_95_coverage"][name] = float(
            np.mean(np.abs(error) <= 1.959963984540054 * sigma)
        )

    nis_values = eval_df["nis"].to_numpy(dtype=float)
    nis_values = nis_values[np.isfinite(nis_values)]
    nees_values = eval_df["nees"].to_numpy(dtype=float)
    nees_values = nees_values[np.isfinite(nees_values)]
    nll_values = eval_df["innovation_nll"].to_numpy(dtype=float)
    nll_values = nll_values[np.isfinite(nll_values)]

    nis_interval = chi_square_interval(0.95, 4)
    nees_interval = chi_square_interval(0.95, 6)
    consistency: dict[str, object] = {
        "nis_mean": float(np.mean(nis_values)) if len(nis_values) else None,
        "nees_mean": float(np.mean(nees_values)) if len(nees_values) else None,
        "innovation_nll_mean": float(np.mean(nll_values)) if len(nll_values) else None,
        "expected_nis_mean": 4,
        "expected_nees_mean": 6,
    }
    if nis_interval is not None and len(nis_values):
        consistency["nis_95_interval"] = list(nis_interval)
        consistency["nis_fraction_inside_95"] = float(
            np.mean((nis_values >= nis_interval[0]) & (nis_values <= nis_interval[1]))
        )
    if nees_interval is not None and len(nees_values):
        consistency["nees_95_interval"] = list(nees_interval)
        consistency["nees_fraction_inside_95"] = float(
            np.mean((nees_values >= nees_interval[0]) & (nees_values <= nees_interval[1]))
        )
    metrics["consistency"] = consistency

    metrics_path = args.out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Six-state affine Kalman filter replay ===")
    print(f"dataset                    : {args.csv}")
    print(f"identified model           : {args.model}")
    print(f"output                     : {args.out}")
    print(f"model state order          : {list(identified.state_names)}")
    print(f"canonical state order      : {list(STATE_NAMES)}")
    print(f"control model name         : {identified.control_names[0]}")
    print(f"control dataset column     : {control_column}")
    print(f"control alignment          : {alignment}")
    print(f"dt                         : {augmented.dt:.9g} s")
    print(f"episodes                   : {metrics['episodes']}")
    print(f"evaluated rows             : {metrics['rows_evaluated']:,}")
    print(f"Q4 scale                   : {args.q_scale:.6g}")
    print(f"slip phi                   : {augmented.slip_phi:.9g}")
    print(f"q gyro bias                : {augmented.q_gyro_bias:.9g}")
    print(f"q slip                     : {augmented.q_slip:.9g}")
    print(
        "observability              : "
        f"rank {observability['rank']}/{observability['state_dimension']}, "
        f"condition={observability['condition_number']:.6g}"
    )
    print("observability singular vals:")
    print(np.array2string(np.asarray(observability["singular_values"]), precision=8))

    print("\nPosterior state metrics after warmup:")
    for name, values in metrics["state_metrics"].items():
        coverage = metrics["marginal_95_coverage"][name]
        print(
            f"  {name:22s} RMSE={values['rmse']:.6g} | "
            f"MAE={values['mae']:.6g} | max={values['max_abs_error']:.6g} | "
            f"bias={values['bias']:.6g} | coverage95={coverage:.4f}"
        )

    print("\nOne-step prior prediction metrics:")
    for name, values in metrics["prediction_metrics"].items():
        print(
            f"  {name:22s} RMSE={values['rmse']:.6g} | "
            f"MAE={values['mae']:.6g} | max={values['max_abs_error']:.6g}"
        )

    print("\nConsistency:")
    for key, value in consistency.items():
        print(f"  {key:28s}: {value}")

    print(f"\nSaved replay : {args.out}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
