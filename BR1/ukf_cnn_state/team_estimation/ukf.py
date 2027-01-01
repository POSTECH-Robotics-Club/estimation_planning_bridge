#!/usr/bin/env python3
"""Numerically robust scaled Unscented Kalman Filter implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .robot_dynamics import THETA, wrap_to_pi

Array = np.ndarray
ProcessFunction = Callable[[Array], Array]
MeasurementFunction = Callable[[Array], Array]


@dataclass(frozen=True)
class UKFConfig:
    alpha: float = 0.2
    beta: float = 2.0
    kappa: float = 0.0
    covariance_jitter: float = 1.0e-10
    max_cholesky_tries: int = 8

    def __post_init__(self) -> None:
        if self.alpha <= 0.0:
            raise ValueError("UKF alpha must be positive.")
        if self.max_cholesky_tries < 1:
            raise ValueError("max_cholesky_tries must be >= 1.")
        if self.covariance_jitter <= 0.0:
            raise ValueError("covariance_jitter must be positive.")


@dataclass(frozen=True)
class UKFUpdateResult:
    innovation: Array
    innovation_covariance: Array
    predicted_measurement: Array
    kalman_gain: Array
    nis: float


class ScaledUnscentedKalmanFilter:
    """Scaled UKF with one circular state component for pitch angle."""

    def __init__(
        self,
        mean: Array,
        covariance: Array,
        config: UKFConfig | None = None,
        angle_state_indices: Sequence[int] = (THETA,),
    ) -> None:
        self.config = config or UKFConfig()
        self.x = np.asarray(mean, dtype=float).reshape(-1).copy()
        self.P = np.asarray(covariance, dtype=float).copy()
        self.n = self.x.size
        if self.P.shape != (self.n, self.n):
            raise ValueError(f"Expected covariance shape {(self.n, self.n)}, got {self.P.shape}")
        self.angle_state_indices = tuple(int(i) for i in angle_state_indices)
        if any(i < 0 or i >= self.n for i in self.angle_state_indices):
            raise ValueError("Invalid angle_state_indices.")

        self.lambda_ = self.config.alpha**2 * (self.n + self.config.kappa) - self.n
        scale = self.n + self.lambda_
        if scale <= 0.0:
            raise ValueError(
                "UKF sigma-point scale n + lambda must be positive. "
                "Adjust alpha/kappa."
            )

        self.Wm = np.full(2 * self.n + 1, 1.0 / (2.0 * scale), dtype=float)
        self.Wc = self.Wm.copy()
        self.Wm[0] = self.lambda_ / scale
        self.Wc[0] = self.lambda_ / scale + (1.0 - self.config.alpha**2 + self.config.beta)
        self._sigma_pred: Array | None = None
        self._stabilize_covariance()

    @staticmethod
    def _symmetrize(matrix: Array) -> Array:
        return 0.5 * (matrix + matrix.T)

    def _stabilize_covariance(self) -> None:
        self.P = self._symmetrize(self.P)
        eig_min = float(np.min(np.linalg.eigvalsh(self.P)))
        if not np.isfinite(eig_min):
            raise FloatingPointError("Covariance contains non-finite values.")
        if eig_min < self.config.covariance_jitter:
            self.P += (self.config.covariance_jitter - eig_min) * np.eye(self.n)

    def _cholesky(self, matrix: Array) -> Array:
        matrix = self._symmetrize(np.asarray(matrix, dtype=float))
        jitter = self.config.covariance_jitter
        eye = np.eye(matrix.shape[0])
        for _ in range(self.config.max_cholesky_tries):
            try:
                return np.linalg.cholesky(matrix + jitter * eye)
            except np.linalg.LinAlgError:
                jitter *= 10.0
        eig_min = float(np.min(np.linalg.eigvalsh(matrix)))
        raise np.linalg.LinAlgError(
            f"Cholesky failed after {self.config.max_cholesky_tries} tries; "
            f"minimum eigenvalue={eig_min:.3e}."
        )

    def sigma_points(self) -> Array:
        """Return sigma points with shape (2n+1, n)."""
        scale = self.n + self.lambda_
        root = self._cholesky(scale * self.P)
        sigma = np.empty((2 * self.n + 1, self.n), dtype=float)
        sigma[0] = self.x
        for i in range(self.n):
            sigma[1 + i] = self.x + root[:, i]
            sigma[1 + self.n + i] = self.x - root[:, i]
        for idx in self.angle_state_indices:
            sigma[:, idx] = wrap_to_pi(sigma[:, idx])
        return sigma

    def _state_mean(self, sigma: Array) -> Array:
        mean = np.tensordot(self.Wm, sigma, axes=(0, 0))
        for idx in self.angle_state_indices:
            sin_sum = float(np.dot(self.Wm, np.sin(sigma[:, idx])))
            cos_sum = float(np.dot(self.Wm, np.cos(sigma[:, idx])))
            mean[idx] = np.arctan2(sin_sum, cos_sum)
        return mean

    def _state_residual(self, a: Array, b: Array) -> Array:
        residual = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
        for idx in self.angle_state_indices:
            residual[idx] = wrap_to_pi(residual[idx])
        return residual

    def predict(self, process_function: ProcessFunction, process_covariance: Array) -> None:
        """Perform the UKF time update."""
        q = np.asarray(process_covariance, dtype=float)
        if q.shape != (self.n, self.n):
            raise ValueError(f"Q must have shape {(self.n, self.n)}, got {q.shape}")

        sigma = self.sigma_points()
        sigma_pred = np.vstack([np.asarray(process_function(point), dtype=float) for point in sigma])
        if sigma_pred.shape != sigma.shape:
            raise ValueError(
                f"process_function must return shape {(self.n,)}, got {sigma_pred.shape[1:]}"
            )

        mean_pred = self._state_mean(sigma_pred)
        covariance_pred = q.copy()
        for i in range(sigma_pred.shape[0]):
            dx = self._state_residual(sigma_pred[i], mean_pred)
            covariance_pred += self.Wc[i] * np.outer(dx, dx)

        self.x = mean_pred
        self.P = self._symmetrize(covariance_pred)
        self._stabilize_covariance()
        self._sigma_pred = sigma_pred

    def update(
        self,
        measurement: Array,
        measurement_function: MeasurementFunction,
        measurement_covariance: Array,
    ) -> UKFUpdateResult:
        """Perform a variable-dimension measurement update."""
        z = np.asarray(measurement, dtype=float).reshape(-1)
        if z.size == 0:
            raise ValueError("At least one measurement is required for update().")
        r = np.asarray(measurement_covariance, dtype=float)
        if r.shape != (z.size, z.size):
            raise ValueError(f"R must have shape {(z.size, z.size)}, got {r.shape}")

        sigma = self._sigma_pred if self._sigma_pred is not None else self.sigma_points()
        z_sigma = np.vstack([np.asarray(measurement_function(point), dtype=float) for point in sigma])
        if z_sigma.shape != (2 * self.n + 1, z.size):
            raise ValueError(
                "measurement_function output dimension does not match measurement: "
                f"expected {z.size}, got {z_sigma.shape[1]}"
            )

        z_pred = np.tensordot(self.Wm, z_sigma, axes=(0, 0))
        s_cov = r.copy()
        pxz = np.zeros((self.n, z.size), dtype=float)
        for i in range(z_sigma.shape[0]):
            dz = z_sigma[i] - z_pred
            dx = self._state_residual(sigma[i], self.x)
            s_cov += self.Wc[i] * np.outer(dz, dz)
            pxz += self.Wc[i] * np.outer(dx, dz)

        s_cov = self._symmetrize(s_cov)
        # Solve K S = P_xz rather than explicitly forming S^{-1}.
        try:
            kalman_gain = np.linalg.solve(s_cov, pxz.T).T
        except np.linalg.LinAlgError:
            s_cov += self.config.covariance_jitter * np.eye(z.size)
            kalman_gain = np.linalg.solve(s_cov, pxz.T).T

        innovation = z - z_pred
        self.x = self.x + kalman_gain @ innovation
        for idx in self.angle_state_indices:
            self.x[idx] = wrap_to_pi(self.x[idx])
        self.P = self.P - kalman_gain @ s_cov @ kalman_gain.T
        self._stabilize_covariance()
        self._sigma_pred = None

        nis = float(innovation @ np.linalg.solve(s_cov, innovation))
        return UKFUpdateResult(
            innovation=innovation,
            innovation_covariance=s_cov,
            predicted_measurement=z_pred,
            kalman_gain=kalman_gain,
            nis=nis,
        )
