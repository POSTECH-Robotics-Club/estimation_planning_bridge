#!/usr/bin/env python3
"""Nonlinear longitudinal-pitch model for a two-wheel balancing robot.

State order (fixed throughout the package):
    x = [s, v, theta, omega, b_g, b_s]

where
    s      : forward axle position [m]
    v      : true body forward velocity [m/s]
    theta  : body pitch angle [rad]
    omega  : pitch angular velocity [rad/s]
    b_g    : gyroscope bias [rad/s]
    b_s    : slip-induced encoder velocity error [m/s]

The encoder measurement model is z_enc = v + b_s + noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np


STATE_DIM: Final[int] = 6
S: Final[int] = 0
V: Final[int] = 1
THETA: Final[int] = 2
OMEGA: Final[int] = 3
GYRO_BIAS: Final[int] = 4
SLIP_ERROR: Final[int] = 5


def wrap_to_pi(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap an angle or array of angles to [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class RobotParams:
    """Nominal physical parameters used inside the UKF process model."""

    body_mass: float = 1.0685
    wheel_mass: float = 0.040546
    body_pitch_inertia: float = 0.0048402
    wheel_axle_inertia: float = 3.2352e-5
    com_height: float = 0.0828
    wheel_radius: float = 0.04
    gravity: float = 9.81
    linear_damping: float = 0.02
    pitch_damping: float = 0.002
    slip_time_constant: float = 0.25

    def __post_init__(self) -> None:
        positive = {
            "body_mass": self.body_mass,
            "wheel_mass": self.wheel_mass,
            "body_pitch_inertia": self.body_pitch_inertia,
            "wheel_axle_inertia": self.wheel_axle_inertia,
            "com_height": self.com_height,
            "wheel_radius": self.wheel_radius,
            "gravity": self.gravity,
            "slip_time_constant": self.slip_time_constant,
        }
        bad = [name for name, value in positive.items() if not np.isfinite(value) or value <= 0.0]
        if bad:
            raise ValueError(f"RobotParams must be finite and positive for: {bad}")
        if self.linear_damping < 0.0 or self.pitch_damping < 0.0:
            raise ValueError("Damping coefficients must be non-negative.")

    @property
    def total_mass(self) -> float:
        return self.body_mass + 2.0 * self.wheel_mass

    @property
    def effective_translation_mass(self) -> float:
        return self.total_mass + 2.0 * self.wheel_axle_inertia / self.wheel_radius**2

    @property
    def axle_pitch_inertia(self) -> float:
        return self.body_pitch_inertia + self.body_mass * self.com_height**2


@dataclass(frozen=True)
class ControlInput:
    """Input and known/commanded disturbances over one filter interval."""

    torque_sum: float
    slope: float = 0.0
    external_force: float = 0.0
    external_pitch_moment: float = 0.0


@dataclass(frozen=True)
class ProcessNoise:
    """Continuous-time process-noise spectral densities.

    q_linear_accel and q_angular_accel have units corresponding to white
    acceleration spectral density. q_gyro_bias is gyro-bias random-walk
    spectral density. q_slip drives the first-order Gauss-Markov slip state.
    """

    q_linear_accel: float = 0.30
    q_angular_accel: float = 1.50
    q_gyro_bias: float = 1.0e-6
    q_slip: float = 0.20

    def __post_init__(self) -> None:
        values = vars(self)
        bad = [name for name, value in values.items() if not np.isfinite(value) or value < 0.0]
        if bad:
            raise ValueError(f"Process-noise values must be finite and non-negative: {bad}")


class BalancingRobotDynamics:
    """Nominal nonlinear process model used by the UKF."""

    def __init__(self, params: RobotParams) -> None:
        self.p = params

    def accelerations(self, x: np.ndarray, u: ControlInput) -> tuple[float, float]:
        """Return (linear acceleration, pitch angular acceleration).

        The sign convention follows the design document:
            positive torque produces +forward generalized force tau/r and
            a -tau reaction moment on the body.

        Confirm this sign convention with a positive torque-pulse test in the
        actual MuJoCo model and adjust torque_sum before passing it here.
        """
        x = np.asarray(x, dtype=float).reshape(STATE_DIM)
        v = float(x[V])
        theta = float(x[THETA])
        omega = float(x[OMEGA])
        gamma = float(u.slope)
        tau = float(u.torque_sum)

        p = self.p
        c = np.cos(theta + gamma)
        s = np.sin(theta + gamma)

        coupling = p.body_mass * p.com_height * c
        mass_matrix = np.array(
            [
                [p.effective_translation_mass, coupling],
                [coupling, p.axle_pitch_inertia],
            ],
            dtype=float,
        )

        rhs = np.array(
            [
                tau / p.wheel_radius
                - p.linear_damping * v
                - p.total_mass * p.gravity * np.sin(gamma)
                + p.body_mass * p.com_height * s * omega**2
                + float(u.external_force),
                -tau
                - p.pitch_damping * omega
                + p.body_mass * p.gravity * p.com_height * np.sin(theta)
                + float(u.external_pitch_moment),
            ],
            dtype=float,
        )

        try:
            accel = np.linalg.solve(mass_matrix, rhs)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                "The 2x2 balancing-robot mass matrix is singular. Check mass, "
                "inertia, COM height, and wheel radius."
            ) from exc

        if not np.all(np.isfinite(accel)):
            raise FloatingPointError(f"Non-finite acceleration computed: {accel}")
        return float(accel[0]), float(accel[1])

    def step(self, x: np.ndarray, u: ControlInput, dt: float) -> np.ndarray:
        """Deterministic discrete process function f_d(x, u).

        A constant-acceleration second-order update is used for position and
        pitch angle. The slip state uses the exact decay of a first-order
        Gauss-Markov process. Process noise is represented separately by Q.
        """
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be finite and positive, got {dt}")

        x = np.asarray(x, dtype=float).reshape(STATE_DIM)
        a, alpha = self.accelerations(x, u)

        out = x.copy()
        out[S] = x[S] + dt * x[V] + 0.5 * dt**2 * a
        out[V] = x[V] + dt * a
        out[THETA] = float(wrap_to_pi(x[THETA] + dt * x[OMEGA] + 0.5 * dt**2 * alpha))
        out[OMEGA] = x[OMEGA] + dt * alpha
        out[GYRO_BIAS] = x[GYRO_BIAS]
        out[SLIP_ERROR] = np.exp(-dt / self.p.slip_time_constant) * x[SLIP_ERROR]
        return out

    def process_covariance(self, noise: ProcessNoise, dt: float) -> np.ndarray:
        """Discretize the process-noise model into a 6x6 covariance Q_d."""
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be finite and positive, got {dt}")

        q = np.zeros((STATE_DIM, STATE_DIM), dtype=float)
        integrated_white_noise = np.array(
            [[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]], dtype=float
        )
        q[np.ix_([S, V], [S, V])] = noise.q_linear_accel * integrated_white_noise
        q[np.ix_([THETA, OMEGA], [THETA, OMEGA])] = (
            noise.q_angular_accel * integrated_white_noise
        )
        q[GYRO_BIAS, GYRO_BIAS] = noise.q_gyro_bias * dt

        tau_s = self.p.slip_time_constant
        q[SLIP_ERROR, SLIP_ERROR] = (
            noise.q_slip * tau_s / 2.0 * (1.0 - np.exp(-2.0 * dt / tau_s))
        )
        return q
