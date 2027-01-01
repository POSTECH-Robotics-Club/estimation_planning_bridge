#!/usr/bin/env python3
"""High-level UKF API for the balancing-robot MuJoCo project."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from .robot_dynamics import (
    GYRO_BIAS,
    OMEGA,
    S,
    SLIP_ERROR,
    STATE_DIM,
    THETA,
    V,
    BalancingRobotDynamics,
    ControlInput,
    ProcessNoise,
    RobotParams,
)
from .ukf import ScaledUnscentedKalmanFilter, UKFConfig, UKFUpdateResult


MEAS_GYRO: Final[str] = "gyro"
MEAS_ENCODER: Final[str] = "encoder_velocity"
MEAS_VISION_POS: Final[str] = "vision_position"
MEAS_VISION_VEL: Final[str] = "vision_velocity"
MEAS_MLP_SLIP: Final[str] = "mlp_slip"


@dataclass(frozen=True)
class SensorNoise:
    gyro_std: float = 0.01
    encoder_velocity_std: float = 0.03
    vision_position_std: float = 0.02
    vision_velocity_std: float = 0.05
    mlp_variance_floor: float = 1.0e-5
    mlp_variance_ceiling: float = 4.0

    def __post_init__(self) -> None:
        stds = {
            "gyro_std": self.gyro_std,
            "encoder_velocity_std": self.encoder_velocity_std,
            "vision_position_std": self.vision_position_std,
            "vision_velocity_std": self.vision_velocity_std,
        }
        bad = [name for name, value in stds.items() if not np.isfinite(value) or value <= 0.0]
        if bad:
            raise ValueError(f"Sensor standard deviations must be finite and positive: {bad}")
        if self.mlp_variance_floor <= 0.0:
            raise ValueError("mlp_variance_floor must be positive.")
        if self.mlp_variance_ceiling < self.mlp_variance_floor:
            raise ValueError("mlp_variance_ceiling must be >= floor.")


@dataclass(frozen=True)
class SensorMeasurements:
    """Measurements available at one filter timestamp.

    Set unavailable or invalid sensors to None. The MLP pseudo-measurement is
    enabled only when both mlp_slip and mlp_slip_variance are provided.
    """

    gyro: float | None = None
    encoder_velocity: float | None = None
    vision_position: float | None = None
    vision_velocity: float | None = None
    mlp_slip: float | None = None
    mlp_slip_variance: float | None = None


@dataclass(frozen=True)
class FilterStepResult:
    mean: np.ndarray
    covariance: np.ndarray
    update: UKFUpdateResult | None
    measurement_keys: tuple[str, ...]


class BalancingRobotUKF:
    """Six-state UKF with optional MLP slip pseudo-measurement."""

    def __init__(
        self,
        dt: float,
        robot_params: RobotParams,
        process_noise: ProcessNoise | None = None,
        sensor_noise: SensorNoise | None = None,
        ukf_config: UKFConfig | None = None,
        initial_mean: np.ndarray | None = None,
        initial_covariance: np.ndarray | None = None,
    ) -> None:
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")
        self.dt = float(dt)
        self.dynamics = BalancingRobotDynamics(robot_params)
        self.process_noise = process_noise or ProcessNoise()
        self.sensor_noise = sensor_noise or SensorNoise()

        x0 = (
            np.zeros(STATE_DIM, dtype=float)
            if initial_mean is None
            else np.asarray(initial_mean, dtype=float).reshape(STATE_DIM)
        )
        p0 = (
            np.diag([0.05**2, 0.20**2, np.deg2rad(3.0) ** 2, 0.30**2, 0.03**2, 0.20**2])
            if initial_covariance is None
            else np.asarray(initial_covariance, dtype=float)
        )
        self.filter = ScaledUnscentedKalmanFilter(x0, p0, ukf_config)

    @property
    def mean(self) -> np.ndarray:
        return self.filter.x.copy()

    @property
    def covariance(self) -> np.ndarray:
        return self.filter.P.copy()

    def reset(self, mean: np.ndarray, covariance: np.ndarray) -> None:
        self.filter = ScaledUnscentedKalmanFilter(
            np.asarray(mean, dtype=float).reshape(STATE_DIM),
            np.asarray(covariance, dtype=float),
            self.filter.config,
        )

    def predict(self, control: ControlInput) -> None:
        q = self.dynamics.process_covariance(self.process_noise, self.dt)
        self.filter.predict(lambda x: self.dynamics.step(x, control, self.dt), q)

    @staticmethod
    def _finite(value: float | None) -> bool:
        return value is not None and np.isfinite(value)

    def _assemble_measurement(
        self, measurements: SensorMeasurements
    ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
        values: list[float] = []
        variances: list[float] = []
        keys: list[str] = []
        n = self.sensor_noise

        def add(key: str, value: float | None, variance: float) -> None:
            if self._finite(value):
                keys.append(key)
                values.append(float(value))
                variances.append(float(variance))

        add(MEAS_GYRO, measurements.gyro, n.gyro_std**2)
        add(MEAS_ENCODER, measurements.encoder_velocity, n.encoder_velocity_std**2)
        add(MEAS_VISION_POS, measurements.vision_position, n.vision_position_std**2)
        add(MEAS_VISION_VEL, measurements.vision_velocity, n.vision_velocity_std**2)

        if self._finite(measurements.mlp_slip):
            if not self._finite(measurements.mlp_slip_variance):
                raise ValueError("mlp_slip_variance is required when mlp_slip is provided.")
            mlp_variance = float(
                np.clip(
                    measurements.mlp_slip_variance,
                    n.mlp_variance_floor,
                    n.mlp_variance_ceiling,
                )
            )
            add(MEAS_MLP_SLIP, measurements.mlp_slip, mlp_variance)

        if not keys:
            return np.empty(0), np.empty((0, 0)), tuple()
        return np.asarray(values), np.diag(variances), tuple(keys)

    @staticmethod
    def _measurement_function(x: np.ndarray, keys: tuple[str, ...]) -> np.ndarray:
        outputs: list[float] = []
        for key in keys:
            if key == MEAS_GYRO:
                outputs.append(float(x[OMEGA] + x[GYRO_BIAS]))
            elif key == MEAS_ENCODER:
                outputs.append(float(x[V] + x[SLIP_ERROR]))
            elif key == MEAS_VISION_POS:
                outputs.append(float(x[S]))
            elif key == MEAS_VISION_VEL:
                outputs.append(float(x[V]))
            elif key == MEAS_MLP_SLIP:
                outputs.append(float(x[SLIP_ERROR]))
            else:  # defensive programming for future extensions
                raise KeyError(f"Unknown measurement key: {key}")
        return np.asarray(outputs, dtype=float)

    def update(self, measurements: SensorMeasurements) -> tuple[UKFUpdateResult | None, tuple[str, ...]]:
        z, r, keys = self._assemble_measurement(measurements)
        if z.size == 0:
            return None, keys
        result = self.filter.update(z, lambda x: self._measurement_function(x, keys), r)
        return result, keys

    def step(self, control: ControlInput, measurements: SensorMeasurements) -> FilterStepResult:
        self.predict(control)
        update_result, keys = self.update(measurements)
        return FilterStepResult(
            mean=self.mean,
            covariance=self.covariance,
            update=update_result,
            measurement_keys=keys,
        )

    @staticmethod
    def state_dict(mean: np.ndarray) -> dict[str, float]:
        x = np.asarray(mean, dtype=float).reshape(STATE_DIM)
        return {
            "position_m": float(x[S]),
            "velocity_m_s": float(x[V]),
            "pitch_rad": float(x[THETA]),
            "pitch_rate_rad_s": float(x[OMEGA]),
            "gyro_bias_rad_s": float(x[GYRO_BIAS]),
            "slip_error_m_s": float(x[SLIP_ERROR]),
        }
