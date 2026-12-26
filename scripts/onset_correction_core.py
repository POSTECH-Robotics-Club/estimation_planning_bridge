#!/usr/bin/env python3
"""Core utilities for command-onset residual correction of the affine KF.

The correction is deliberately small and interpretable:

    x4[k] = A4 x4[k-1] + B4 u[k] + c4
            + g[k] * (D4 * delta_u[k] + d4)

    b_s[k] = phi_s b_s[k-1]
             + g[k] * (d_s * delta_u[k] + c_s)

where g[k] is one only for the first transition after a command change.
The module stores four process-covariance choices:

    baseline       : original six-state Q for every transition
    onset-baseline : Q_onset for g=1 and original Q_baseline otherwise
    single         : one Q estimated from all corrected TRAIN residuals
    two-mode       : Q_onset for g=1 and re-estimated Q_normal otherwise

The recommended validation candidates are correction + baseline and correction
+ onset-baseline.  The re-estimated single/two-mode options are retained only
for diagnostics because an overly small re-estimated normal Q can make the KF
overconfident in steady state.

This file contains no dataset-split logic.  The fit/evaluation scripts are
responsible for ensuring that correction coefficients and Q are estimated from
TRAIN episodes only and that TEST episodes remain untouched until final use.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


CANONICAL_STATE_NAMES = (
    "position_m",
    "velocity_m_s",
    "pitch_rad",
    "pitch_rate_rad_s",
    "gyro_bias_rad_s",
    "slip_error_m_s",
)
PHYSICAL_STATE_NAMES = CANONICAL_STATE_NAMES[:4]


def wrap_to_pi(value: float | np.ndarray) -> float | np.ndarray:
    wrapped = (np.asarray(value) + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped) if np.ndim(wrapped) == 0 else wrapped


def project_psd(matrix: np.ndarray, eigenvalue_floor: float) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    matrix = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, float(eigenvalue_floor))
    out = (vectors * values) @ vectors.T
    return 0.5 * (out + out.T)


def safe_quadratic_form(error: np.ndarray, covariance: np.ndarray) -> float:
    error = np.asarray(error, dtype=float).reshape(-1)
    covariance = np.asarray(covariance, dtype=float)
    try:
        solved = np.linalg.solve(covariance, error)
    except np.linalg.LinAlgError:
        solved = np.linalg.pinv(covariance) @ error
    return float(error @ solved)


def covariance_from_residuals(
    residuals: np.ndarray,
    target: np.ndarray,
    shrinkage: float,
    diagonal_floor_ratio: float,
    eigenvalue_floor: float,
) -> np.ndarray:
    """Estimate a stable covariance and shrink it toward a trusted target.

    Parameters
    ----------
    residuals:
        Array with shape (n_samples, n_states).
    target:
        Baseline/normal covariance used as a shrinkage target.
    shrinkage:
        0 uses the empirical covariance; 1 returns the target covariance.
    diagonal_floor_ratio:
        Each output diagonal is kept above this fraction of target diagonal.
    """
    residuals = np.asarray(residuals, dtype=float)
    target = np.asarray(target, dtype=float)
    if residuals.ndim != 2 or residuals.shape[1] != target.shape[0]:
        raise ValueError(
            "Residual/covariance dimension mismatch: "
            f"residuals={residuals.shape}, target={target.shape}"
        )
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0,1].")
    if diagonal_floor_ratio < 0.0:
        raise ValueError("diagonal_floor_ratio must be non-negative.")

    finite = np.isfinite(residuals).all(axis=1)
    residuals = residuals[finite]
    if len(residuals) >= 2:
        empirical = np.cov(residuals, rowvar=False, ddof=1)
        empirical = np.atleast_2d(empirical).astype(float)
    elif len(residuals) == 1:
        empirical = np.diag(np.square(residuals[0]))
    else:
        empirical = target.copy()

    covariance = (1.0 - shrinkage) * empirical + shrinkage * target
    covariance = 0.5 * (covariance + covariance.T)

    minimum_diagonal = diagonal_floor_ratio * np.diag(target)
    current_diagonal = np.diag(covariance)
    add = np.maximum(minimum_diagonal - current_diagonal, 0.0)
    covariance = covariance + np.diag(add)
    return project_psd(covariance, eigenvalue_floor)


def fit_scalar_feature_ridge(
    delta_control: np.ndarray,
    targets: np.ndarray,
    ridge: float,
    fit_intercept: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Fit y = slope * delta_control + intercept by normalized ridge.

    A single scalar feature is intentionally used to keep the onset correction
    interpretable and low-dimensional.  Ridge acts on the normalized slope; an
    optional intercept is not regularized.
    """
    x = np.asarray(delta_control, dtype=float).reshape(-1)
    y = np.asarray(targets, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if len(x) != len(y):
        raise ValueError("delta_control and targets must have the same row count.")
    finite = np.isfinite(x) & np.isfinite(y).all(axis=1)
    x = x[finite]
    y = y[finite]
    if len(x) < 2:
        raise ValueError("At least two finite onset samples are required.")
    if ridge < 0.0 or not np.isfinite(ridge):
        raise ValueError("ridge must be finite and non-negative.")

    scale = float(np.sqrt(np.mean(np.square(x))))
    if not np.isfinite(scale) or scale < 1.0e-12:
        raise ValueError("delta_control has nearly zero RMS; correction cannot be fit.")
    xs = x / scale

    if fit_intercept:
        design = np.column_stack([xs, np.ones(len(xs))])
        penalty = np.diag([ridge, 0.0])
    else:
        design = xs[:, None]
        penalty = np.array([[ridge]], dtype=float)

    lhs = design.T @ design + penalty
    rhs = design.T @ y
    try:
        coefficient = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        coefficient = np.linalg.pinv(lhs) @ rhs

    slopes = coefficient[0] / scale
    intercepts = coefficient[1] if fit_intercept else np.zeros(y.shape[1], dtype=float)
    prediction = x[:, None] * slopes[None, :] + intercepts[None, :]
    residual = y - prediction

    ss_res = np.sum(np.square(residual), axis=0)
    centered = y - np.mean(y, axis=0, keepdims=True)
    ss_tot = np.sum(np.square(centered), axis=0)
    r2 = np.where(ss_tot > 1.0e-20, 1.0 - ss_res / ss_tot, np.nan)
    diagnostics = {
        "n_samples": float(len(x)),
        "delta_control_rms": scale,
        "delta_control_min": float(np.min(x)),
        "delta_control_max": float(np.max(x)),
        "mean_r2": float(np.nanmean(r2)),
    }
    return slopes.reshape(-1), intercepts.reshape(-1), diagnostics


@dataclass(frozen=True)
class OnsetCorrectionModel:
    physical_slope: np.ndarray
    physical_intercept: np.ndarray
    slip_slope: float
    slip_intercept: float
    Q_baseline: np.ndarray
    Q_single: np.ndarray
    Q_normal: np.ndarray
    Q_onset: np.ndarray
    selected_q_mode: str
    dt: float
    slip_phi: float
    control_column: str
    control_alignment: str
    command_columns: tuple[str, ...]
    fit_intercept: bool
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "physical_slope", np.asarray(self.physical_slope, dtype=float).reshape(4))
        object.__setattr__(self, "physical_intercept", np.asarray(self.physical_intercept, dtype=float).reshape(4))
        for name in ("Q_baseline", "Q_single", "Q_normal", "Q_onset"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (6, 6):
                raise ValueError(f"{name} must have shape (6,6), got {value.shape}")
            object.__setattr__(self, name, value)
        if self.selected_q_mode not in {
            "baseline",
            "onset-baseline",
            "single",
            "two-mode",
        }:
            raise ValueError(f"Invalid selected_q_mode: {self.selected_q_mode}")
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and positive.")

    def correction_vector(self, delta_control: float, gate: bool) -> np.ndarray:
        correction = np.zeros(6, dtype=float)
        if not gate:
            return correction
        du = float(delta_control)
        correction[:4] = self.physical_slope * du + self.physical_intercept
        correction[5] = self.slip_slope * du + self.slip_intercept
        return correction

    def process_covariance(self, gate: bool, q_mode: str = "auto") -> np.ndarray:
        mode = self.selected_q_mode if q_mode == "auto" else q_mode
        if mode == "baseline":
            return self.Q_baseline
        if mode == "onset-baseline":
            return self.Q_onset if gate else self.Q_baseline
        if mode == "single":
            return self.Q_single
        if mode == "two-mode":
            return self.Q_onset if gate else self.Q_normal
        raise ValueError(f"Unknown q_mode: {q_mode}")


def save_correction_model(path: Path, model: OnsetCorrectionModel) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_json = json.dumps(model.metadata, ensure_ascii=False)
    np.savez(
        path,
        physical_slope=model.physical_slope,
        physical_intercept=model.physical_intercept,
        slip_slope=np.asarray(model.slip_slope),
        slip_intercept=np.asarray(model.slip_intercept),
        Q_baseline=model.Q_baseline,
        Q_single=model.Q_single,
        Q_normal=model.Q_normal,
        Q_onset=model.Q_onset,
        selected_q_mode=np.asarray(model.selected_q_mode),
        dt=np.asarray(model.dt),
        slip_phi=np.asarray(model.slip_phi),
        control_column=np.asarray(model.control_column),
        control_alignment=np.asarray(model.control_alignment),
        command_columns=np.asarray(model.command_columns, dtype=str),
        fit_intercept=np.asarray(int(model.fit_intercept)),
        canonical_state_names=np.asarray(CANONICAL_STATE_NAMES, dtype=str),
        metadata_json=np.asarray(metadata_json),
    )


def _archive_scalar(archive: Any, name: str) -> Any:
    return np.asarray(archive[name]).reshape(()).item()


def load_correction_model(path: Path) -> OnsetCorrectionModel:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Correction model not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "physical_slope",
            "physical_intercept",
            "slip_slope",
            "slip_intercept",
            "Q_baseline",
            "Q_single",
            "Q_normal",
            "Q_onset",
            "selected_q_mode",
            "dt",
            "slip_phi",
            "control_column",
            "control_alignment",
            "command_columns",
            "fit_intercept",
        }
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"Correction archive is missing arrays: {missing}")
        metadata: dict[str, Any] = {}
        if "metadata_json" in archive.files:
            raw = str(_archive_scalar(archive, "metadata_json"))
            metadata = json.loads(raw) if raw else {}
        return OnsetCorrectionModel(
            physical_slope=np.asarray(archive["physical_slope"], dtype=float),
            physical_intercept=np.asarray(archive["physical_intercept"], dtype=float),
            slip_slope=float(_archive_scalar(archive, "slip_slope")),
            slip_intercept=float(_archive_scalar(archive, "slip_intercept")),
            Q_baseline=np.asarray(archive["Q_baseline"], dtype=float),
            Q_single=np.asarray(archive["Q_single"], dtype=float),
            Q_normal=np.asarray(archive["Q_normal"], dtype=float),
            Q_onset=np.asarray(archive["Q_onset"], dtype=float),
            selected_q_mode=str(_archive_scalar(archive, "selected_q_mode")),
            dt=float(_archive_scalar(archive, "dt")),
            slip_phi=float(_archive_scalar(archive, "slip_phi")),
            control_column=str(_archive_scalar(archive, "control_column")),
            control_alignment=str(_archive_scalar(archive, "control_alignment")),
            command_columns=tuple(str(x) for x in archive["command_columns"].tolist()),
            fit_intercept=bool(int(_archive_scalar(archive, "fit_intercept"))),
            metadata=metadata,
        )


@dataclass(frozen=True)
class CorrectedFilterStep:
    predicted_mean: np.ndarray
    predicted_covariance: np.ndarray
    posterior_mean: np.ndarray
    posterior_covariance: np.ndarray
    innovation: np.ndarray
    innovation_covariance: np.ndarray
    kalman_gain: np.ndarray
    nis: float
    innovation_nll: float
    applied_correction: np.ndarray
    applied_process_covariance: np.ndarray


class CorrectedAffineKalmanFilter:
    """Affine KF with a gated delta-u mean correction and selectable Q."""

    def __init__(
        self,
        augmented_model: Any,
        correction_model: OnsetCorrectionModel,
        initial_mean: np.ndarray,
        initial_covariance: np.ndarray,
        covariance_floor: float,
        q_mode: str = "auto",
        enable_mean_correction: bool = True,
    ) -> None:
        self.model = augmented_model
        self.correction_model = correction_model
        self.mean = np.asarray(initial_mean, dtype=float).reshape(6)
        self.covariance_floor = float(covariance_floor)
        self.covariance = project_psd(initial_covariance, self.covariance_floor)
        self.q_mode = q_mode
        self.enable_mean_correction = bool(enable_mean_correction)

    def step(
        self,
        control: float,
        previous_control: float,
        gate: bool,
        measurement: np.ndarray,
    ) -> CorrectedFilterStep:
        A = np.asarray(self.model.A, dtype=float)
        B = np.asarray(self.model.B, dtype=float)
        c = np.asarray(self.model.c, dtype=float)
        H = np.asarray(self.model.H, dtype=float)
        R = np.asarray(self.model.R, dtype=float)

        u = float(control)
        previous = float(previous_control)
        delta_control = u - previous
        correction = (
            self.correction_model.correction_vector(delta_control, gate)
            if self.enable_mean_correction
            else np.zeros(6, dtype=float)
        )
        Q = self.correction_model.process_covariance(gate, self.q_mode)

        x_pred = A @ self.mean + B.reshape(6, -1) @ np.array([u]) + c + correction
        x_pred = np.asarray(x_pred, dtype=float).reshape(6)
        x_pred[2] = float(wrap_to_pi(x_pred[2]))
        P_pred = project_psd(A @ self.covariance @ A.T + Q, self.covariance_floor)

        z = np.asarray(measurement, dtype=float).reshape(H.shape[0])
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
        x_post[2] = float(wrap_to_pi(x_post[2]))
        identity = np.eye(6)
        residual_map = identity - K @ H
        P_post = residual_map @ P_pred @ residual_map.T + K @ R @ K.T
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
        return CorrectedFilterStep(
            predicted_mean=x_pred,
            predicted_covariance=P_pred,
            posterior_mean=x_post,
            posterior_covariance=P_post,
            innovation=innovation,
            innovation_covariance=S,
            kalman_gain=K,
            nis=nis,
            innovation_nll=innovation_nll,
            applied_correction=correction,
            applied_process_covariance=Q,
        )
