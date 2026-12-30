#!/usr/bin/env python3
"""Collect an aligned MuJoCo dataset for the hybrid UKF-MLP estimator.

This collector is derived from the existing CAD-aware LQR collector, but its
row semantics and labels are changed to match the new estimator design.

State convention
----------------
    x = [s, v, theta, omega, b_g, b_s]

where
    s      : forward wheel-axle position [m]
    v      : true body-forward velocity [m/s]
    theta  : body pitch angle (Euler-Y) [rad]
    omega  : pitch angular velocity (Y axis) [rad/s]
    b_g    : pitch gyro bias [rad/s]
    b_s    : slip-induced encoder velocity error [m/s]

The slip label is defined as

    b_s = wheel_forward_velocity_true - body_forward_velocity_true.

Default row alignment
---------------------
For row k, the collector stores:

    - measurements and ground-truth state at the END of an interval,
    - the average signed actuator torque applied DURING that interval.

Therefore each row directly represents the UKF operation

    predict with u[k-1]  ->  update with z[k].

The old collector logged before stepping MuJoCo. That convention was usable for
transition fitting, but required an explicit one-row shift for UKF replay.

Typical nominal collection
--------------------------
    python scripts/collect_ukf_slip_dataset.py \
        --model src/simulation/scene.xml \
        --out datasets/ukf_nominal_v001.csv \
        --episodes 30 \
        --duration 10 \
        --control-hz 200 \
        --cmd-mode random_step \
        --max-speed 0.08 \
        --max-yaw 0 \
        --init-yaw-deg 0 \
        --seed 0

Important
---------
The wheel and actuator signs must be verified once with a positive-pulse test in
this exact XML model. The defaults follow the current CAD convention:

    wheel forward velocity = radius * (-left_joint_rate + right_joint_rate)/2
    forward torque sum     = -left_actuator_force + right_actuator_force
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import sys
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


COLLECTOR_BUILD = "fast-control-boundary-v2"


# ---------------------------------------------------------------------------
# Import robot_lqr.py robustly whether this script lives in scripts/ or
# src/simulation/.
# ---------------------------------------------------------------------------

_THIS_FILE = pathlib.Path(__file__).resolve()
_CANDIDATE_IMPORT_DIRS = [
    _THIS_FILE.parent,
    _THIS_FILE.parent.parent,
    _THIS_FILE.parent.parent / "src" / "simulation",
    pathlib.Path.cwd(),
    pathlib.Path.cwd() / "src" / "simulation",
]
for _p in _CANDIDATE_IMPORT_DIRS:
    if _p.exists():
        sys.path.insert(0, str(_p))

try:
    from robot_lqr import LQR_K, MAX_MOTOR_VEL, WHEEL_RADIUS, RobotLqr, clamp
except Exception as exc:  # pragma: no cover - depends on repository layout
    raise RuntimeError(
        "Could not import robot_lqr.py. Run from the repository root or place "
        "this file where robot_lqr.py is importable."
    ) from exc


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensorNoiseConfig:
    """Pseudo-sensor noise used to construct supervised simulation data."""

    gyro_bias_std: float = 0.015          # rad/s, episode-wise bias
    gyro_noise_std: float = 0.010         # rad/s, per sample
    encoder_pos_noise_std: float = 0.001  # rad
    encoder_vel_noise_std: float = 0.020  # rad/s per wheel
    accel_noise_std: float = 0.10         # m/s^2
    vision_pos_noise_std: float = 0.005   # m
    vision_vel_noise_std: float = 0.030   # m/s
    vision_yaw_noise_std: float = 0.010   # rad


@dataclass(frozen=True)
class EpisodeRandomizationConfig:
    """Initial-state randomization around the balancing pose."""

    init_pitch_max_rad: float = math.radians(8.0)
    init_roll_max_rad: float = 0.0
    init_yaw_max_rad: float = 0.0
    init_forward_vel_max_m_s: float = 0.20
    init_pitch_rate_max_rad_s: float = 0.50


@dataclass(frozen=True)
class ModelGeometry:
    floor_z: float
    wheel_radius: float
    wheel_body_z: float
    initial_body_z: float


@dataclass(frozen=True)
class ModelHandles:
    robot_body_id: int
    free_joint_id: int
    left_wheel_joint_id: int
    right_wheel_joint_id: int
    left_actuator_id: int
    right_actuator_id: int


@dataclass(frozen=True)
class SignConvention:
    left_wheel_sign: float = -1.0
    right_wheel_sign: float = 1.0
    left_torque_sign: float = -1.0
    right_torque_sign: float = 1.0


# ---------------------------------------------------------------------------
# Path/model helpers
# ---------------------------------------------------------------------------


def resolve_model_path(model_arg: str | None) -> pathlib.Path:
    if model_arg:
        path = pathlib.Path(model_arg).expanduser()
        if not path.is_absolute():
            path = pathlib.Path.cwd() / path
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        return path

    candidates = [
        pathlib.Path.cwd() / "src" / "simulation" / "scene.xml",
        pathlib.Path.cwd() / "scene.xml",
        _THIS_FILE.parent / "scene.xml",
        _THIS_FILE.parent.parent / "scene.xml",
        _THIS_FILE.parent.parent / "src" / "simulation" / "scene.xml",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()

    raise FileNotFoundError(
        "Could not find scene.xml automatically. Pass --model path/to/scene.xml"
    )


def name2id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    idx = int(mujoco.mj_name2id(model, obj_type, name))
    if idx < 0:
        raise ValueError(f"MuJoCo object not found: {name}")
    return idx


def make_model_handles(
    model: mujoco.MjModel,
    robot_body: str,
    free_joint: str,
    left_wheel_joint: str,
    right_wheel_joint: str,
    left_actuator: str,
    right_actuator: str,
) -> ModelHandles:
    return ModelHandles(
        robot_body_id=name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot_body),
        free_joint_id=name2id(model, mujoco.mjtObj.mjOBJ_JOINT, free_joint),
        left_wheel_joint_id=name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, left_wheel_joint
        ),
        right_wheel_joint_id=name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, right_wheel_joint
        ),
        left_actuator_id=name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, left_actuator
        ),
        right_actuator_id=name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, right_actuator
        ),
    )


def infer_model_geometry(
    model: mujoco.MjModel,
    floor_geom: str,
    left_wheel_geom: str,
    right_wheel_geom: str,
    left_wheel_body: str,
    right_wheel_body: str,
) -> ModelGeometry:
    """Infer floor height, wheel radius, and a wheel-on-floor initial body z."""
    floor_id = name2id(model, mujoco.mjtObj.mjOBJ_GEOM, floor_geom)
    floor_z = float(model.geom_pos[floor_id, 2])

    lgid = name2id(model, mujoco.mjtObj.mjOBJ_GEOM, left_wheel_geom)
    rgid = name2id(model, mujoco.mjtObj.mjOBJ_GEOM, right_wheel_geom)
    wheel_radius = float(
        0.5 * (model.geom_size[lgid, 0] + model.geom_size[rgid, 0])
    )

    lbid = name2id(model, mujoco.mjtObj.mjOBJ_BODY, left_wheel_body)
    rbid = name2id(model, mujoco.mjtObj.mjOBJ_BODY, right_wheel_body)
    wheel_body_z = float(
        0.5 * (model.body_pos[lbid, 2] + model.body_pos[rbid, 2])
    )

    initial_body_z = floor_z + wheel_radius - wheel_body_z
    return ModelGeometry(
        floor_z=floor_z,
        wheel_radius=wheel_radius,
        wheel_body_z=wheel_body_z,
        initial_body_z=initial_body_z,
    )


# ---------------------------------------------------------------------------
# Rotation and state helpers
# ---------------------------------------------------------------------------


def quat_wxyz_to_euler_xyz(quat_wxyz: np.ndarray) -> Tuple[float, float, float]:
    """MuJoCo quaternion [w,x,y,z] -> scipy Euler xyz [roll,pitch,yaw]."""
    q = np.asarray(quat_wxyz, dtype=float)
    rot = Rotation.from_quat([q[1], q[2], q[3], q[0]])
    roll, pitch, yaw = rot.as_euler("xyz", degrees=False)
    return float(roll), float(pitch), float(yaw)


def euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """scipy Euler xyz -> MuJoCo quaternion [w,x,y,z]."""
    q_xyzw = Rotation.from_euler(
        "xyz", [roll, pitch, yaw], degrees=False
    ).as_quat()
    return np.array(
        [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float
    )


def reset_lqr_internal_state(robot: RobotLqr) -> None:
    robot.velocity_angular = 0.0
    robot.velocity_linear_set_point = 0.0
    robot.yaw = 0.0
    robot.pitch_dot_filtered = 0.0
    robot.velocity_angular_filtered = 0.0


def reset_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot: RobotLqr,
    handles: ModelHandles,
    rng: np.random.Generator,
    geom: ModelGeometry,
    randomize: EpisodeRandomizationConfig,
) -> None:
    """Reset MuJoCo using joint addresses rather than hard-coded array indices."""
    mujoco.mj_resetData(model, data)
    reset_lqr_internal_state(robot)

    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0

    free_qpos_adr = int(model.jnt_qposadr[handles.free_joint_id])
    free_dof_adr = int(model.jnt_dofadr[handles.free_joint_id])

    init_roll = rng.uniform(
        -randomize.init_roll_max_rad, randomize.init_roll_max_rad
    )
    init_pitch = rng.uniform(
        -randomize.init_pitch_max_rad, randomize.init_pitch_max_rad
    )
    init_yaw = rng.uniform(
        -randomize.init_yaw_max_rad, randomize.init_yaw_max_rad
    )

    data.qpos[free_qpos_adr : free_qpos_adr + 3] = [
        0.0,
        0.0,
        geom.initial_body_z,
    ]
    data.qpos[free_qpos_adr + 3 : free_qpos_adr + 7] = (
        euler_xyz_to_quat_wxyz(init_roll, init_pitch, init_yaw)
    )

    for joint_id in (
        handles.left_wheel_joint_id,
        handles.right_wheel_joint_id,
    ):
        qpos_adr = int(model.jnt_qposadr[joint_id])
        data.qpos[qpos_adr] = 0.0

    v_forward_body = rng.uniform(
        -randomize.init_forward_vel_max_m_s,
        randomize.init_forward_vel_max_m_s,
    )
    rot = Rotation.from_euler(
        "xyz", [init_roll, init_pitch, init_yaw], degrees=False
    )
    v_world = rot.apply([v_forward_body, 0.0, 0.0])
    data.qvel[free_dof_adr : free_dof_adr + 3] = v_world
    data.qvel[free_dof_adr + 4] = rng.uniform(
        -randomize.init_pitch_rate_max_rad_s,
        randomize.init_pitch_rate_max_rad_s,
    )

    mujoco.mj_forward(model, data)


def joint_position(
    model: mujoco.MjModel, data: mujoco.MjData, joint_id: int
) -> float:
    return float(data.qpos[int(model.jnt_qposadr[joint_id])])


def joint_velocity(
    model: mujoco.MjModel, data: mujoco.MjData, joint_id: int
) -> float:
    return float(data.qvel[int(model.jnt_dofadr[joint_id])])


def get_kinematics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: ModelHandles,
    wheel_radius: float,
    signs: SignConvention,
) -> Dict[str, float | np.ndarray]:
    """Read true MuJoCo kinematics and construct the physical slip label."""
    quat = np.asarray(data.xquat[handles.robot_body_id], dtype=float).copy()
    roll, pitch, yaw = quat_wxyz_to_euler_xyz(quat)

    body_pos = np.asarray(data.xpos[handles.robot_body_id], dtype=float).copy()
    axle_pos = 0.5 * (
        np.asarray(data.xanchor[handles.left_wheel_joint_id], dtype=float)
        + np.asarray(data.xanchor[handles.right_wheel_joint_id], dtype=float)
    )

    free_dof_adr = int(model.jnt_dofadr[handles.free_joint_id])
    free_qvel = np.asarray(
        data.qvel[free_dof_adr : free_dof_adr + 6], dtype=float
    ).copy()
    linear_vel_world = free_qvel[:3].copy()
    angular_vel = free_qvel[3:6].copy()

    rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
    linear_vel_body = rot.inv().apply(linear_vel_world)

    wheel_pos_l = joint_position(
        model, data, handles.left_wheel_joint_id
    )
    wheel_pos_r = joint_position(
        model, data, handles.right_wheel_joint_id
    )
    wheel_vel_l = joint_velocity(
        model, data, handles.left_wheel_joint_id
    )
    wheel_vel_r = joint_velocity(
        model, data, handles.right_wheel_joint_id
    )

    wheel_vel_avg_signed = 0.5 * (
        signs.left_wheel_sign * wheel_vel_l
        + signs.right_wheel_sign * wheel_vel_r
    )
    wheel_forward_vel_true = wheel_radius * wheel_vel_avg_signed
    body_forward_vel_true = float(linear_vel_body[0])
    slip_error_true = wheel_forward_vel_true - body_forward_vel_true

    return {
        "body_pos": body_pos,
        "axle_pos": axle_pos,
        "quat_wxyz": quat,
        "roll_rad": float(roll),
        "pitch_rad": float(pitch),
        "yaw_rad": float(yaw),
        "linear_vel_world": linear_vel_world,
        "linear_vel_body": linear_vel_body,
        "angular_vel": angular_vel,
        "wheel_pos_l_rad": wheel_pos_l,
        "wheel_pos_r_rad": wheel_pos_r,
        "wheel_vel_l_rad_s": wheel_vel_l,
        "wheel_vel_r_rad_s": wheel_vel_r,
        "wheel_vel_avg_signed_rad_s": float(wheel_vel_avg_signed),
        "body_forward_vel_true_m_s": body_forward_vel_true,
        "wheel_forward_vel_true_m_s": float(wheel_forward_vel_true),
        "slip_error_true_m_s": float(slip_error_true),
        "state_position_true_m": float(axle_pos[0]),
    }


# ---------------------------------------------------------------------------
# LQR command generation
# ---------------------------------------------------------------------------


def compute_and_apply_lqr(
    robot: RobotLqr,
    speed_setpoint: float,
    yaw_setpoint: float,
) -> Dict[str, float | int]:
    """Run one LQR command update and expose its internal diagnostic terms."""
    robot.set_velocity_linear_set_point(speed_setpoint)
    robot.set_yaw(yaw_setpoint)

    pitch_for_lqr = -robot.get_pitch()
    pitch_dot = robot.get_pitch_dot()

    robot.pitch_dot_filtered = (
        robot.pitch_dot_filtered * 0.975 + pitch_dot * 0.025
    )
    wheel_vel_avg = robot.get_wheel_velocity()
    robot.velocity_angular_filtered = (
        robot.velocity_angular_filtered * 0.975 + wheel_vel_avg * 0.025
    )

    velocity_linear_error = robot.velocity_linear_set_point - (
        robot.velocity_angular_filtered * WHEEL_RADIUS
    )
    lqr_v = (
        LQR_K[0] * (0.0 - pitch_for_lqr)
        + LQR_K[1] * robot.pitch_dot_filtered
        + LQR_K[2] * 0.0
        + LQR_K[3] * velocity_linear_error
    )

    motor_velocity_raw = -lqr_v / WHEEL_RADIUS
    motor_velocity_cmd = clamp(
        motor_velocity_raw, -MAX_MOTOR_VEL, MAX_MOTOR_VEL
    )

    ctrl_l = -motor_velocity_cmd + robot.yaw
    ctrl_r = motor_velocity_cmd + robot.yaw
    robot.data.actuator("motor_l_wheel").ctrl = [ctrl_l]
    robot.data.actuator("motor_r_wheel").ctrl = [ctrl_r]

    return {
        "lqr_pitch_rad": float(robot.get_pitch()),
        "pitch_for_lqr_rad": float(pitch_for_lqr),
        "pitch_dot_raw_rad_s": float(pitch_dot),
        "pitch_dot_filtered_rad_s": float(robot.pitch_dot_filtered),
        "wheel_vel_avg_raw_rad_s": float(wheel_vel_avg),
        "wheel_vel_avg_filtered_rad_s": float(
            robot.velocity_angular_filtered
        ),
        "velocity_linear_error_m_s": float(velocity_linear_error),
        "lqr_motor_vel_raw_rad_s": float(motor_velocity_raw),
        "lqr_motor_vel_cmd_rad_s": float(motor_velocity_cmd),
        "lqr_saturated": int(abs(motor_velocity_raw) > MAX_MOTOR_VEL),
        "ctrl_l_rad_s": float(ctrl_l),
        "ctrl_r_rad_s": float(ctrl_r),
    }


def sample_commands(
    mode: str,
    t: float,
    rng: np.random.Generator,
    current_speed: float,
    current_yaw: float,
    next_change_t: float,
    max_speed: float,
    max_yaw: float,
    change_interval: float,
) -> Tuple[float, float, float]:
    if mode == "zero":
        return 0.0, 0.0, math.inf

    if mode == "sine":
        speed = 0.5 * max_speed * math.sin(2.0 * math.pi * 0.20 * t)
        yaw = 0.5 * max_yaw * math.sin(2.0 * math.pi * 0.10 * t)
        return speed, yaw, math.inf

    if mode == "random_step":
        if t >= next_change_t:
            current_speed = float(rng.uniform(-max_speed, max_speed))
            current_yaw = float(rng.uniform(-max_yaw, max_yaw))
            next_change_t = t + change_interval
        return current_speed, current_yaw, next_change_t

    raise ValueError(f"Unknown cmd mode: {mode}")


# ---------------------------------------------------------------------------
# Applied torque logging
# ---------------------------------------------------------------------------


@dataclass
class TorqueAccumulator:
    """Allocation-free running statistics for one control interval.

    The old implementation created a dictionary at every physics step, appended
    it to a Python list, and then converted the list to NumPy arrays.  At a
    40-kHz physics rate that overhead dominates MuJoCo itself.  This class keeps
    only scalar running sums.
    """

    count: int = 0
    left_raw_sum: float = 0.0
    right_raw_sum: float = 0.0
    left_signed_sum: float = 0.0
    right_signed_sum: float = 0.0
    total_sum: float = 0.0
    total_sq_sum: float = 0.0
    total_min: float = math.inf
    total_max: float = -math.inf

    def add(
        self,
        data: mujoco.MjData,
        handles: ModelHandles,
        signs: SignConvention,
    ) -> None:
        left_raw = float(data.actuator_force[handles.left_actuator_id])
        right_raw = float(data.actuator_force[handles.right_actuator_id])
        left_signed = signs.left_torque_sign * left_raw
        right_signed = signs.right_torque_sign * right_raw
        total = left_signed + right_signed

        self.count += 1
        self.left_raw_sum += left_raw
        self.right_raw_sum += right_raw
        self.left_signed_sum += left_signed
        self.right_signed_sum += right_signed
        self.total_sum += total
        self.total_sq_sum += total * total
        self.total_min = min(self.total_min, total)
        self.total_max = max(self.total_max, total)

    def summary(self) -> Dict[str, float | int]:
        if self.count <= 0:
            raise ValueError("At least one actuator torque sample is required.")

        inv_n = 1.0 / self.count
        mean = self.total_sum * inv_n
        variance = max(self.total_sq_sum * inv_n - mean * mean, 0.0)
        return {
            "actuator_force_l_raw_mean": self.left_raw_sum * inv_n,
            "actuator_force_r_raw_mean": self.right_raw_sum * inv_n,
            "actuator_torque_l_nm": self.left_signed_sum * inv_n,
            "actuator_torque_r_nm": self.right_signed_sum * inv_n,
            "actuator_torque_sum_nm": mean,
            "actuator_torque_sum_std_nm": math.sqrt(variance),
            "actuator_torque_sum_min_nm": self.total_min,
            "actuator_torque_sum_max_nm": self.total_max,
            "actuator_torque_sample_count": self.count,
        }


# ---------------------------------------------------------------------------
# Sensor model and supervised labels
# ---------------------------------------------------------------------------


def make_sensor_measurements(
    kin: Dict[str, float | np.ndarray],
    prev_linear_vel_world: np.ndarray,
    dt: float,
    gyro_bias: np.ndarray,
    wheel_radius: float,
    signs: SignConvention,
    noise: SensorNoiseConfig,
    rng: np.random.Generator,
) -> Dict[str, float]:
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"Sensor interval dt must be positive, got {dt}")

    quat = np.asarray(kin["quat_wxyz"], dtype=float)
    rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])

    linear_vel_world = np.asarray(kin["linear_vel_world"], dtype=float)
    angular_vel = np.asarray(kin["angular_vel"], dtype=float)

    # Specific force measured by an ideal accelerometer at the body origin.
    acc_world = (linear_vel_world - prev_linear_vel_world) / dt
    gravity_world = np.array([0.0, 0.0, -9.81])
    specific_force_body = rot.inv().apply(acc_world - gravity_world)
    accel_meas = specific_force_body + rng.normal(
        0.0, noise.accel_noise_std, size=3
    )

    gyro_meas = angular_vel + gyro_bias + rng.normal(
        0.0, noise.gyro_noise_std, size=3
    )

    wheel_pos_l_meas = float(kin["wheel_pos_l_rad"]) + rng.normal(
        0.0, noise.encoder_pos_noise_std
    )
    wheel_pos_r_meas = float(kin["wheel_pos_r_rad"]) + rng.normal(
        0.0, noise.encoder_pos_noise_std
    )
    wheel_vel_l_meas = float(kin["wheel_vel_l_rad_s"]) + rng.normal(
        0.0, noise.encoder_vel_noise_std
    )
    wheel_vel_r_meas = float(kin["wheel_vel_r_rad_s"]) + rng.normal(
        0.0, noise.encoder_vel_noise_std
    )
    encoder_forward_vel_meas = wheel_radius * 0.5 * (
        signs.left_wheel_sign * wheel_vel_l_meas
        + signs.right_wheel_sign * wheel_vel_r_meas
    )

    body_pos = np.asarray(kin["body_pos"], dtype=float)
    vision_body_pos = body_pos + rng.normal(
        0.0, noise.vision_pos_noise_std, size=3
    )
    vision_yaw = float(kin["yaw_rad"]) + rng.normal(
        0.0, noise.vision_yaw_noise_std
    )

    state_position_true = float(kin["state_position_true_m"])
    body_forward_vel_true = float(kin["body_forward_vel_true_m_s"])
    wheel_forward_vel_true = float(kin["wheel_forward_vel_true_m_s"])
    slip_error_true = float(kin["slip_error_true_m_s"])

    vision_forward_position_meas = state_position_true + rng.normal(
        0.0, noise.vision_pos_noise_std
    )
    vision_forward_velocity_meas = body_forward_vel_true + rng.normal(
        0.0, noise.vision_vel_noise_std
    )

    # Sensor noise is separated from the physical slip label.
    encoder_measurement_noise = (
        encoder_forward_vel_meas - wheel_forward_vel_true
    )

    return {
        "gyro_x_meas_rad_s": float(gyro_meas[0]),
        "gyro_y_meas_rad_s": float(gyro_meas[1]),
        "gyro_z_meas_rad_s": float(gyro_meas[2]),
        "gyro_pitch_rate_meas_rad_s": float(gyro_meas[1]),
        "gyro_bias_x_rad_s": float(gyro_bias[0]),
        "gyro_bias_y_rad_s": float(gyro_bias[1]),
        "gyro_bias_z_rad_s": float(gyro_bias[2]),
        "acc_x_meas_m_s2": float(accel_meas[0]),
        "acc_y_meas_m_s2": float(accel_meas[1]),
        "acc_z_meas_m_s2": float(accel_meas[2]),
        "enc_l_pos_meas_rad": float(wheel_pos_l_meas),
        "enc_r_pos_meas_rad": float(wheel_pos_r_meas),
        "enc_l_vel_meas_rad_s": float(wheel_vel_l_meas),
        "enc_r_vel_meas_rad_s": float(wheel_vel_r_meas),
        "enc_forward_vel_meas_m_s": float(encoder_forward_vel_meas),
        "encoder_forward_vel_meas_m_s": float(encoder_forward_vel_meas),
        "encoder_measurement_noise_m_s": float(
            encoder_measurement_noise
        ),
        "vision_x_meas_m": float(vision_body_pos[0]),
        "vision_y_meas_m": float(vision_body_pos[1]),
        "vision_z_meas_m": float(vision_body_pos[2]),
        "vision_yaw_meas_rad": float(vision_yaw),
        "vision_forward_position_meas_m": float(
            vision_forward_position_meas
        ),
        "vision_forward_velocity_meas_m_s": float(
            vision_forward_velocity_meas
        ),
        # New physical label used by the slip MLP.
        "target_slip_error_m_s": slip_error_true,
        # Legacy residual kept only for backward compatibility. It is NOT the
        # new physical slip label and also contains encoder measurement noise.
        "target_encoder_forward_vel_error_m_s": float(
            body_forward_vel_true - encoder_forward_vel_meas
        ),
        "target_gyro_x_error_rad_s": float(
            angular_vel[0] - gyro_meas[0]
        ),
        "target_gyro_y_error_rad_s": float(
            angular_vel[1] - gyro_meas[1]
        ),
        "target_gyro_z_error_rad_s": float(
            angular_vel[2] - gyro_meas[2]
        ),
        "target_vision_x_error_m": float(
            body_pos[0] - vision_body_pos[0]
        ),
        "target_vision_y_error_m": float(
            body_pos[1] - vision_body_pos[1]
        ),
        "target_vision_z_error_m": float(
            body_pos[2] - vision_body_pos[2]
        ),
        "target_vision_yaw_error_rad": float(
            float(kin["yaw_rad"]) - vision_yaw
        ),
        "target_vision_forward_position_error_m": float(
            state_position_true - vision_forward_position_meas
        ),
        "target_vision_forward_velocity_error_m_s": float(
            body_forward_vel_true - vision_forward_velocity_meas
        ),
    }


# ---------------------------------------------------------------------------
# Row construction
# ---------------------------------------------------------------------------


def build_row(
    episode: int,
    control_step: int,
    physics_step: int,
    data: mujoco.MjData,
    interval_start_time_s: float,
    interval_end_time_s: float,
    requested_control_dt_s: float,
    speed_setpoint: float,
    yaw_setpoint: float,
    lqr_info: Dict[str, float | int],
    torque_info: Dict[str, float | int],
    kin: Dict[str, float | np.ndarray],
    sensor: Dict[str, float],
    gyro_bias: np.ndarray,
    is_fallen: int,
) -> Dict[str, float | int]:
    body_pos = np.asarray(kin["body_pos"], dtype=float)
    axle_pos = np.asarray(kin["axle_pos"], dtype=float)
    quat = np.asarray(kin["quat_wxyz"], dtype=float)
    v_world = np.asarray(kin["linear_vel_world"], dtype=float)
    v_body = np.asarray(kin["linear_vel_body"], dtype=float)
    w = np.asarray(kin["angular_vel"], dtype=float)

    actual_dt = interval_end_time_s - interval_start_time_s
    if actual_dt <= 0.0:
        raise ValueError(f"Non-positive row interval: {actual_dt}")

    row: Dict[str, float | int] = {
        "episode": int(episode),
        "control_step": int(control_step),
        "physics_step": int(physics_step),
        "time_s": float(data.time),
        "interval_start_time_s": float(interval_start_time_s),
        "interval_end_time_s": float(interval_end_time_s),
        "control_dt_s": float(actual_dt),
        "requested_control_dt_s": float(requested_control_dt_s),
        "speed_setpoint_m_s": float(speed_setpoint),
        "yaw_setpoint_rad_s": float(yaw_setpoint),
        "is_fallen": int(is_fallen),
        # Explicit UKF state ground truth.
        "state_position_true_m": float(kin["state_position_true_m"]),
        "state_velocity_true_m_s": float(
            kin["body_forward_vel_true_m_s"]
        ),
        "state_pitch_true_rad": float(kin["pitch_rad"]),
        "state_pitch_rate_true_rad_s": float(w[1]),
        "state_gyro_bias_true_rad_s": float(gyro_bias[1]),
        "state_slip_error_true_m_s": float(
            kin["slip_error_true_m_s"]
        ),
        # Body and wheel-axle poses retained for diagnostics.
        "x_m": float(body_pos[0]),
        "y_m": float(body_pos[1]),
        "z_m": float(body_pos[2]),
        "axle_x_m": float(axle_pos[0]),
        "axle_y_m": float(axle_pos[1]),
        "axle_z_m": float(axle_pos[2]),
        "quat_w": float(quat[0]),
        "quat_x": float(quat[1]),
        "quat_y": float(quat[2]),
        "quat_z": float(quat[3]),
        "roll_rad": float(kin["roll_rad"]),
        "pitch_rad": float(kin["pitch_rad"]),
        "yaw_rad": float(kin["yaw_rad"]),
        "vx_world_m_s": float(v_world[0]),
        "vy_world_m_s": float(v_world[1]),
        "vz_world_m_s": float(v_world[2]),
        "vx_body_m_s": float(v_body[0]),
        "vy_body_m_s": float(v_body[1]),
        "vz_body_m_s": float(v_body[2]),
        "wx_rad_s": float(w[0]),
        "wy_rad_s": float(w[1]),
        "wz_rad_s": float(w[2]),
        "wheel_l_pos_rad": float(kin["wheel_pos_l_rad"]),
        "wheel_r_pos_rad": float(kin["wheel_pos_r_rad"]),
        "wheel_l_vel_rad_s": float(kin["wheel_vel_l_rad_s"]),
        "wheel_r_vel_rad_s": float(kin["wheel_vel_r_rad_s"]),
        "wheel_avg_vel_rad_s": float(
            kin["wheel_vel_avg_signed_rad_s"]
        ),
        "body_forward_vel_true_m_s": float(
            kin["body_forward_vel_true_m_s"]
        ),
        "wheel_forward_vel_true_m_s": float(
            kin["wheel_forward_vel_true_m_s"]
        ),
        "slip_error_true_m_s": float(kin["slip_error_true_m_s"]),
        # Backward-compatible alias. This is wheel-based true velocity.
        "encoder_forward_vel_true_m_s": float(
            kin["wheel_forward_vel_true_m_s"]
        ),
    }
    row.update(lqr_info)
    row.update(torque_info)
    row.update(sensor)
    return row


FIELDNAMES: List[str] = [
    "episode",
    "control_step",
    "physics_step",
    "time_s",
    "interval_start_time_s",
    "interval_end_time_s",
    "control_dt_s",
    "requested_control_dt_s",
    "speed_setpoint_m_s",
    "yaw_setpoint_rad_s",
    "is_fallen",
    "state_position_true_m",
    "state_velocity_true_m_s",
    "state_pitch_true_rad",
    "state_pitch_rate_true_rad_s",
    "state_gyro_bias_true_rad_s",
    "state_slip_error_true_m_s",
    "x_m",
    "y_m",
    "z_m",
    "axle_x_m",
    "axle_y_m",
    "axle_z_m",
    "quat_w",
    "quat_x",
    "quat_y",
    "quat_z",
    "roll_rad",
    "pitch_rad",
    "yaw_rad",
    "vx_world_m_s",
    "vy_world_m_s",
    "vz_world_m_s",
    "vx_body_m_s",
    "vy_body_m_s",
    "vz_body_m_s",
    "wx_rad_s",
    "wy_rad_s",
    "wz_rad_s",
    "wheel_l_pos_rad",
    "wheel_r_pos_rad",
    "wheel_l_vel_rad_s",
    "wheel_r_vel_rad_s",
    "wheel_avg_vel_rad_s",
    "body_forward_vel_true_m_s",
    "wheel_forward_vel_true_m_s",
    "slip_error_true_m_s",
    "encoder_forward_vel_true_m_s",
    "lqr_pitch_rad",
    "pitch_for_lqr_rad",
    "pitch_dot_raw_rad_s",
    "pitch_dot_filtered_rad_s",
    "wheel_vel_avg_raw_rad_s",
    "wheel_vel_avg_filtered_rad_s",
    "velocity_linear_error_m_s",
    "lqr_motor_vel_raw_rad_s",
    "lqr_motor_vel_cmd_rad_s",
    "lqr_saturated",
    "ctrl_l_rad_s",
    "ctrl_r_rad_s",
    "actuator_force_l_raw_mean",
    "actuator_force_r_raw_mean",
    "actuator_torque_l_nm",
    "actuator_torque_r_nm",
    "actuator_torque_sum_nm",
    "actuator_torque_sum_std_nm",
    "actuator_torque_sum_min_nm",
    "actuator_torque_sum_max_nm",
    "actuator_torque_sample_count",
    "gyro_x_meas_rad_s",
    "gyro_y_meas_rad_s",
    "gyro_z_meas_rad_s",
    "gyro_pitch_rate_meas_rad_s",
    "gyro_bias_x_rad_s",
    "gyro_bias_y_rad_s",
    "gyro_bias_z_rad_s",
    "acc_x_meas_m_s2",
    "acc_y_meas_m_s2",
    "acc_z_meas_m_s2",
    "enc_l_pos_meas_rad",
    "enc_r_pos_meas_rad",
    "enc_l_vel_meas_rad_s",
    "enc_r_vel_meas_rad_s",
    "enc_forward_vel_meas_m_s",
    "encoder_forward_vel_meas_m_s",
    "encoder_measurement_noise_m_s",
    "vision_x_meas_m",
    "vision_y_meas_m",
    "vision_z_meas_m",
    "vision_yaw_meas_rad",
    "vision_forward_position_meas_m",
    "vision_forward_velocity_meas_m_s",
    "target_slip_error_m_s",
    "target_encoder_forward_vel_error_m_s",
    "target_gyro_x_error_rad_s",
    "target_gyro_y_error_rad_s",
    "target_gyro_z_error_rad_s",
    "target_vision_x_error_m",
    "target_vision_y_error_m",
    "target_vision_z_error_m",
    "target_vision_yaw_error_rad",
    "target_vision_forward_position_error_m",
    "target_vision_forward_velocity_error_m_s",
]


# ---------------------------------------------------------------------------
# Episode collection
# ---------------------------------------------------------------------------


def check_fallen(
    data: mujoco.MjData,
    handles: ModelHandles,
    pitch_rad: float,
    fall_pitch_rad: float,
    min_z: float,
) -> bool:
    """Check failure once per logged sample without recomputing pitch.

    ``get_kinematics`` has already computed pitch at the control boundary, so
    calling ``RobotLqr.get_pitch`` again is pure duplicate work.
    """
    if not np.all(np.isfinite(data.qpos)):
        return True
    if not np.all(np.isfinite(data.qvel)):
        return True
    if abs(float(pitch_rad)) > fall_pitch_rad:
        return True
    if float(data.xpos[handles.robot_body_id, 2]) < min_z:
        return True
    return False


def collect_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot: RobotLqr,
    handles: ModelHandles,
    signs: SignConvention,
    episode: int,
    duration_s: float,
    control_hz: float,
    cmd_mode: str,
    max_speed: float,
    max_yaw: float,
    command_interval_s: float,
    rng: np.random.Generator,
    writer: csv.DictWriter,
    log_every_physics_step: bool,
    geom: ModelGeometry,
    randomize: EpisodeRandomizationConfig,
    noise: SensorNoiseConfig,
    fall_pitch_deg: float,
) -> Tuple[int, int, bool]:
    reset_episode(model, data, robot, handles, rng, geom, randomize)

    physics_dt = float(model.opt.timestep)
    requested_control_dt = 1.0 / control_hz
    substeps = max(1, int(round(requested_control_dt / physics_dt)))
    effective_control_dt = substeps * physics_dt

    gyro_bias = rng.normal(0.0, noise.gyro_bias_std, size=3)
    speed_setpoint = 0.0
    yaw_setpoint = 0.0
    next_change_t = 0.0

    n_control_steps = int(math.ceil(duration_s / effective_control_dt))
    physics_step = 0
    rows_written = 0
    fell = False

    initial_kin = get_kinematics(
        model, data, handles, geom.wheel_radius, signs
    )
    prev_linear_vel_world = np.asarray(
        initial_kin["linear_vel_world"], dtype=float
    ).copy()

    fall_pitch_rad = math.radians(fall_pitch_deg)
    min_z = geom.floor_z - 0.05

    for control_step in range(n_control_steps):
        speed_setpoint, yaw_setpoint, next_change_t = sample_commands(
            cmd_mode,
            float(data.time),
            rng,
            speed_setpoint,
            yaw_setpoint,
            next_change_t,
            max_speed,
            max_yaw,
            command_interval_s,
        )

        lqr_info = compute_and_apply_lqr(robot, speed_setpoint, yaw_setpoint)
        interval_start_time = float(data.time)
        interval_start_velocity = prev_linear_vel_world.copy()
        torque_acc = TorqueAccumulator()

        # Fast default path: inside the 40-kHz loop do only mj_step and a few
        # scalar torque reads/accumulations.  Full kinematics, SciPy Rotation,
        # fall checking, sensor generation, and CSV writing happen only once at
        # the 200-Hz control boundary.
        for _substep in range(substeps):
            if log_every_physics_step:
                step_start_time = float(data.time)
                step_prev_velocity = prev_linear_vel_world.copy()

            mujoco.mj_step(model, data)
            physics_step += 1
            torque_acc.add(data, handles, signs)

            if log_every_physics_step:
                kin = get_kinematics(
                    model, data, handles, geom.wheel_radius, signs
                )
                current_linear_velocity = np.asarray(
                    kin["linear_vel_world"], dtype=float
                ).copy()
                fell_now = check_fallen(
                    data=data,
                    handles=handles,
                    pitch_rad=float(kin["pitch_rad"]),
                    fall_pitch_rad=fall_pitch_rad,
                    min_z=min_z,
                )
                sensor = make_sensor_measurements(
                    kin=kin,
                    prev_linear_vel_world=step_prev_velocity,
                    dt=physics_dt,
                    gyro_bias=gyro_bias,
                    wheel_radius=geom.wheel_radius,
                    signs=signs,
                    noise=noise,
                    rng=rng,
                )

                # One-sample statistics for this physics-step row.
                one_sample_acc = TorqueAccumulator()
                one_sample_acc.add(data, handles, signs)
                writer.writerow(
                    build_row(
                        episode=episode,
                        control_step=control_step,
                        physics_step=physics_step,
                        data=data,
                        interval_start_time_s=step_start_time,
                        interval_end_time_s=float(data.time),
                        requested_control_dt_s=physics_dt,
                        speed_setpoint=speed_setpoint,
                        yaw_setpoint=yaw_setpoint,
                        lqr_info=lqr_info,
                        torque_info=one_sample_acc.summary(),
                        kin=kin,
                        sensor=sensor,
                        gyro_bias=gyro_bias,
                        is_fallen=int(fell_now),
                    )
                )
                rows_written += 1
                prev_linear_vel_world = current_linear_velocity

                if fell_now:
                    fell = True
                    break

        if not log_every_physics_step:
            interval_end_time = float(data.time)
            actual_dt = interval_end_time - interval_start_time

            # Exactly one full kinematics evaluation per control interval.
            kin = get_kinematics(
                model, data, handles, geom.wheel_radius, signs
            )
            current_linear_velocity = np.asarray(
                kin["linear_vel_world"], dtype=float
            ).copy()
            sensor = make_sensor_measurements(
                kin=kin,
                prev_linear_vel_world=interval_start_velocity,
                dt=actual_dt,
                gyro_bias=gyro_bias,
                wheel_radius=geom.wheel_radius,
                signs=signs,
                noise=noise,
                rng=rng,
            )
            fell_now = check_fallen(
                data=data,
                handles=handles,
                pitch_rad=float(kin["pitch_rad"]),
                fall_pitch_rad=fall_pitch_rad,
                min_z=min_z,
            )
            writer.writerow(
                build_row(
                    episode=episode,
                    control_step=control_step,
                    physics_step=physics_step,
                    data=data,
                    interval_start_time_s=interval_start_time,
                    interval_end_time_s=interval_end_time,
                    requested_control_dt_s=effective_control_dt,
                    speed_setpoint=speed_setpoint,
                    yaw_setpoint=yaw_setpoint,
                    lqr_info=lqr_info,
                    torque_info=torque_acc.summary(),
                    kin=kin,
                    sensor=sensor,
                    gyro_bias=gyro_bias,
                    is_fallen=int(fell_now),
                )
            )
            rows_written += 1
            prev_linear_vel_world = current_linear_velocity

            if fell_now:
                fell = True

        if fell:
            break

    return rows_written, physics_step, fell


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect a time-aligned MuJoCo dataset for the six-state UKF and "
            "slip mean/uncertainty MLP."
        )
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to scene.xml. Auto-detected if omitted."
    )
    parser.add_argument(
        "--out", type=str,
        default="datasets/ukf_slip_dataset.csv",
        help="Output CSV path."
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--control-hz", type=float, default=200.0)

    parser.add_argument(
        "--cmd-mode",
        choices=["zero", "random_step", "sine"],
        default="random_step",
    )
    parser.add_argument("--max-speed", type=float, default=0.10)
    # Default to longitudinal-only operation for the first UKF baseline.
    parser.add_argument("--max-yaw", type=float, default=0.0)
    parser.add_argument("--command-interval", type=float, default=2.0)

    parser.add_argument("--init-pitch-deg", type=float, default=8.0)
    parser.add_argument("--init-roll-deg", type=float, default=0.0)
    parser.add_argument("--init-yaw-deg", type=float, default=0.0)
    parser.add_argument("--init-forward-vel", type=float, default=0.20)
    parser.add_argument("--init-pitch-rate", type=float, default=0.50)
    parser.add_argument("--fall-pitch-deg", type=float, default=60.0)

    # Sign conventions are configurable because CAD/URDF joint axes can differ.
    parser.add_argument("--left-wheel-sign", type=float, default=-1.0)
    parser.add_argument("--right-wheel-sign", type=float, default=1.0)
    parser.add_argument("--left-torque-sign", type=float, default=-1.0)
    parser.add_argument("--right-torque-sign", type=float, default=1.0)

    # MuJoCo object names.
    parser.add_argument("--robot-body", default="robot_body")
    parser.add_argument("--free-joint", default="robot_body_joint")
    parser.add_argument("--left-wheel-joint", default="torso_l_wheel")
    parser.add_argument("--right-wheel-joint", default="torso_r_wheel")
    parser.add_argument("--left-actuator", default="motor_l_wheel")
    parser.add_argument("--right-actuator", default="motor_r_wheel")
    parser.add_argument("--floor-geom", default="floor")
    parser.add_argument("--left-wheel-geom", default="l_wheel_geom")
    parser.add_argument("--right-wheel-geom", default="r_wheel_geom")
    parser.add_argument("--left-wheel-body", default="l_wheel")
    parser.add_argument("--right-wheel-body", default="r_wheel")

    parser.add_argument(
        "--physics-timestep",
        type=float,
        default=None,
        help=(
            "Optional MuJoCo timestep override in seconds. The XML value is "
            "used when omitted. Validate trajectory/contact fidelity before "
            "using a larger value for production data."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--append", action="store_true",
        help="Append only when the existing CSV header exactly matches."
    )
    parser.add_argument(
        "--log-every-physics-step",
        action="store_true",
        help=(
            "Write one row after every MuJoCo step. Default is one aligned row "
            "per control interval using interval-average torque."
        ),
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.episodes < 1:
        raise ValueError("--episodes must be >= 1")
    if args.duration <= 0.0:
        raise ValueError("--duration must be positive")
    if args.control_hz <= 0.0:
        raise ValueError("--control-hz must be positive")
    if args.command_interval <= 0.0:
        raise ValueError("--command-interval must be positive")
    if args.physics_timestep is not None and args.physics_timestep <= 0.0:
        raise ValueError("--physics-timestep must be positive when provided")


def validate_append_header(path: pathlib.Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        existing = next(reader, [])
    if existing != FIELDNAMES:
        raise ValueError(
            "Cannot append: the existing CSV header does not match this new "
            "UKF-slip collector. Use a new output file or remove the old file."
        )


def main() -> None:
    args = parse_args()
    validate_args(args)

    model_path = resolve_model_path(args.model)
    out_path = pathlib.Path(args.out).expanduser()
    if not out_path.is_absolute():
        out_path = pathlib.Path.cwd() / out_path
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(model_path))
    xml_physics_dt = float(model.opt.timestep)
    if args.physics_timestep is not None:
        model.opt.timestep = float(args.physics_timestep)
    data = mujoco.MjData(model)
    robot = RobotLqr(model, data)
    rng = np.random.default_rng(args.seed)

    handles = make_model_handles(
        model=model,
        robot_body=args.robot_body,
        free_joint=args.free_joint,
        left_wheel_joint=args.left_wheel_joint,
        right_wheel_joint=args.right_wheel_joint,
        left_actuator=args.left_actuator,
        right_actuator=args.right_actuator,
    )
    geom = infer_model_geometry(
        model=model,
        floor_geom=args.floor_geom,
        left_wheel_geom=args.left_wheel_geom,
        right_wheel_geom=args.right_wheel_geom,
        left_wheel_body=args.left_wheel_body,
        right_wheel_body=args.right_wheel_body,
    )
    signs = SignConvention(
        left_wheel_sign=args.left_wheel_sign,
        right_wheel_sign=args.right_wheel_sign,
        left_torque_sign=args.left_torque_sign,
        right_torque_sign=args.right_torque_sign,
    )
    randomize = EpisodeRandomizationConfig(
        init_pitch_max_rad=math.radians(args.init_pitch_deg),
        init_roll_max_rad=math.radians(args.init_roll_deg),
        init_yaw_max_rad=math.radians(args.init_yaw_deg),
        init_forward_vel_max_m_s=args.init_forward_vel,
        init_pitch_rate_max_rad_s=args.init_pitch_rate,
    )
    noise = SensorNoiseConfig()

    physics_dt = float(model.opt.timestep)
    substeps = max(1, int(round((1.0 / args.control_hz) / physics_dt)))
    effective_control_dt = substeps * physics_dt

    print("=== UKF-slip MuJoCo dataset collector ===")
    print(f"collector build          : {COLLECTOR_BUILD}")
    print(f"model                    : {model_path}")
    print(f"out                      : {out_path}")
    print(f"episodes                 : {args.episodes}")
    print(f"duration                 : {args.duration:.3f} s")
    print(f"XML physics_dt           : {xml_physics_dt:.9g} s")
    print(f"active physics_dt        : {physics_dt:.9g} s")
    print(f"requested control_hz     : {args.control_hz:.3f} Hz")
    print(f"substeps/control         : {substeps}")
    print(f"effective control_dt     : {effective_control_dt:.9g} s")
    print(f"effective control_hz     : {1.0/effective_control_dt:.3f} Hz")
    print(f"cmd_mode                 : {args.cmd_mode}")
    print(f"max_speed                : {args.max_speed:.3f} m/s")
    print(f"max_yaw                  : {args.max_yaw:.3f}")
    print(f"init_yaw_deg             : {args.init_yaw_deg:.3f}")
    print(f"floor_z                  : {geom.floor_z:.6f} m")
    print(f"XML wheel_radius         : {geom.wheel_radius:.6f} m")
    print(f"robot_lqr WHEEL_RADIUS   : {WHEEL_RADIUS:.6f} m")
    print(f"computed initial_body_z  : {geom.initial_body_z:.6f} m")
    print(f"wheel signs              : L={signs.left_wheel_sign:+g}, R={signs.right_wheel_sign:+g}")
    print(f"torque signs             : L={signs.left_torque_sign:+g}, R={signs.right_torque_sign:+g}")
    print(f"LQR_K                    : {LQR_K}")
    logging_mode = (
        "every-physics-step diagnostic path"
        if args.log_every_physics_step
        else "control-boundary fast path"
    )
    print(f"logging mode             : {logging_mode}")
    print()

    if abs(geom.wheel_radius - WHEEL_RADIUS) > 1e-6:
        print(
            "[WARN] XML wheel radius differs from robot_lqr.WHEEL_RADIUS. "
            "Ground-truth and measured encoder velocity in this collector use "
            "the XML radius, while the existing LQR controller still uses its "
            "own constant."
        )
    if abs(args.max_yaw) > 1e-12 or abs(args.init_yaw_deg) > 1e-12:
        print(
            "[WARN] The six-state UKF is longitudinal-pitch only. Nonzero yaw "
            "can make world-X position inconsistent with the 1D model. Keep "
            "--max-yaw 0 and --init-yaw-deg 0 for the nominal baseline."
        )

    mode = "a" if args.append else "w"
    if args.append:
        validate_append_header(out_path)
    need_header = (
        (not args.append)
        or (not out_path.exists())
        or out_path.stat().st_size == 0
    )

    total_rows = 0
    total_physics_steps = 0
    fallen_episodes = 0

    with out_path.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if need_header:
            writer.writeheader()

        for ep in range(args.episodes):
            rows, physics_steps, fell = collect_episode(
                model=model,
                data=data,
                robot=robot,
                handles=handles,
                signs=signs,
                episode=ep,
                duration_s=args.duration,
                control_hz=args.control_hz,
                cmd_mode=args.cmd_mode,
                max_speed=args.max_speed,
                max_yaw=args.max_yaw,
                command_interval_s=args.command_interval,
                rng=rng,
                writer=writer,
                log_every_physics_step=args.log_every_physics_step,
                geom=geom,
                randomize=randomize,
                noise=noise,
                fall_pitch_deg=args.fall_pitch_deg,
            )
            total_rows += rows
            total_physics_steps += physics_steps
            fallen_episodes += int(fell)

            status = "FELL" if fell else "OK"
            print(
                f"[episode {ep:04d}] {status} | rows={rows}, "
                f"physics_steps={physics_steps}, sim_time={data.time:.3f}s"
            )

    print()
    print(f"Saved: {out_path}")
    print(f"Total rows: {total_rows}")
    print(f"Total physics steps: {total_physics_steps}")
    print(f"Fallen episodes: {fallen_episodes}/{args.episodes}")
    print(f"Model: {model_path}")
    print()
    print("Primary UKF/MLP columns:")
    print("  state : state_position_true_m, state_velocity_true_m_s,")
    print("          state_pitch_true_rad, state_pitch_rate_true_rad_s,")
    print("          state_gyro_bias_true_rad_s, state_slip_error_true_m_s")
    print("  input : actuator_torque_sum_nm")
    print("  meas. : gyro_pitch_rate_meas_rad_s,")
    print("          encoder_forward_vel_meas_m_s,")
    print("          vision_forward_position_meas_m,")
    print("          vision_forward_velocity_meas_m_s")
    print("  label : target_slip_error_m_s")


if __name__ == "__main__":
    main()
