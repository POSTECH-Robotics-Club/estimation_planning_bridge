#!/usr/bin/env python3
"""Small, configurable helpers for connecting MuJoCo data to BalancingRobotUKF.

This module imports MuJoCo lazily, so the estimator core remains testable on a
machine without the MuJoCo Python package.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MujocoNames:
    left_wheel_joint: str
    right_wheel_joint: str
    left_actuator: str
    right_actuator: str
    gyro_sensor: str | None = None


class MujocoUKFBridge:
    def __init__(
        self,
        model,
        names: MujocoNames,
        wheel_radius: float,
        left_wheel_sign: float = 1.0,
        right_wheel_sign: float = 1.0,
        left_torque_sign: float = 1.0,
        right_torque_sign: float = 1.0,
    ) -> None:
        try:
            import mujoco
        except ImportError as exc:  # pragma: no cover - depends on runtime
            raise ImportError("Install MuJoCo with: pip install mujoco") from exc

        self.mujoco = mujoco
        self.model = model
        self.names = names
        self.wheel_radius = float(wheel_radius)
        if self.wheel_radius <= 0.0:
            raise ValueError("wheel_radius must be positive.")
        self.left_wheel_sign = float(left_wheel_sign)
        self.right_wheel_sign = float(right_wheel_sign)
        self.left_torque_sign = float(left_torque_sign)
        self.right_torque_sign = float(right_torque_sign)

        self.left_joint_id = self._name2id(mujoco.mjtObj.mjOBJ_JOINT, names.left_wheel_joint)
        self.right_joint_id = self._name2id(mujoco.mjtObj.mjOBJ_JOINT, names.right_wheel_joint)
        self.left_actuator_id = self._name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, names.left_actuator)
        self.right_actuator_id = self._name2id(mujoco.mjtObj.mjOBJ_ACTUATOR, names.right_actuator)
        self.gyro_sensor_id = (
            None
            if names.gyro_sensor is None
            else self._name2id(mujoco.mjtObj.mjOBJ_SENSOR, names.gyro_sensor)
        )

    def _name2id(self, obj_type, name: str) -> int:
        idx = int(self.mujoco.mj_name2id(self.model, obj_type, name))
        if idx < 0:
            raise ValueError(f"MuJoCo object not found: {name}")
        return idx

    def joint_velocity(self, data, joint_id: int) -> float:
        dof_adr = int(self.model.jnt_dofadr[joint_id])
        return float(data.qvel[dof_adr])

    def encoder_forward_velocity(self, data) -> float:
        left = self.left_wheel_sign * self.joint_velocity(data, self.left_joint_id)
        right = self.right_wheel_sign * self.joint_velocity(data, self.right_joint_id)
        return self.wheel_radius * 0.5 * (left + right)

    def total_actuator_torque(self, data) -> float:
        """Return signed sum of actuator forces.

        For hinge transmissions driven by MuJoCo motor/velocity actuators,
        data.actuator_force is the scalar generalized actuator force. Verify
        units and signs once with a positive pulse in your exact XML model.
        """
        left = self.left_torque_sign * float(data.actuator_force[self.left_actuator_id])
        right = self.right_torque_sign * float(data.actuator_force[self.right_actuator_id])
        return left + right

    def gyro_axis(self, data, axis: int = 1) -> float:
        if self.gyro_sensor_id is None:
            raise RuntimeError("gyro_sensor was not configured.")
        adr = int(self.model.sensor_adr[self.gyro_sensor_id])
        dim = int(self.model.sensor_dim[self.gyro_sensor_id])
        if axis < 0 or axis >= dim:
            raise IndexError(f"Gyro axis {axis} is invalid for sensor dimension {dim}.")
        return float(data.sensordata[adr + axis])
