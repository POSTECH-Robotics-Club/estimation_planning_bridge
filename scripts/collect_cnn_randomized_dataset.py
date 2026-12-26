#!/usr/bin/env python3
"""Episode-randomized MuJoCo collector for CNN process-residual training.

This script intentionally builds on ``collect_ukf_slip_dataset.py`` so that the
existing row alignment, torque logging, state convention, sensor labels, and
CAD sign conventions stay unchanged.

What is randomized once per episode
-----------------------------------
1. Main-body mass scale
2. Main-body diagonal inertia scale
3. Wheel/floor sliding friction
4. Constant road slope
5. Actuator command scale
6. One short external disturbance pulse (longitudinal force and/or pitch moment)

Slope implementation
--------------------
The collision plane itself is NOT rotated at runtime.  MuJoCo documents runtime
changes to ``geom_quat`` as unsafe for collision geoms.  Instead this collector
uses an equivalent slope-aligned coordinate frame:

    gravity = [-g sin(gamma), 0, -g cos(gamma)]

with the floor kept horizontal.  In that frame, +X is the road tangent.  Logged
world pose/velocity are rotated back to the gravity-vertical world frame, while
``state_position_true_m`` remains distance along the road and
``state_velocity_true_m_s`` remains body-forward velocity, matching the
longitudinal model convention.  The LQR pitch fed to the controller is also
converted back to gravity-vertical pitch, so the controller is not given the
slope angle as privileged information.

Why the randomized parameters are logged
----------------------------------------
The ``domain_*`` columns are diagnostic labels only.  Do NOT automatically feed
them to the CNN, otherwise the network receives privileged simulation-only
information and the experiment becomes unsuitable for sim-to-real claims.

Typical training collection
---------------------------
    python scripts/collect_cnn_randomized_dataset.py \
        --model src/simulation/scene.xml \
        --out datasets/cnn_randomized_train_v001.csv \
        --episodes 200 \
        --duration 10 \
        --control-hz 200 \
        --cmd-mode random_step \
        --max-speed 0.08 \
        --max-yaw 0 \
        --init-yaw-deg 0 \
        --body-mass-scale-min 0.90 --body-mass-scale-max 1.10 \
        --body-inertia-scale-min 0.85 --body-inertia-scale-max 1.15 \
        --friction-min 0.50 --friction-max 1.20 \
        --slope-deg-min -5 --slope-deg-max 5 \
        --actuator-command-scale-min 0.90 \
        --actuator-command-scale-max 1.10 \
        --disturbance-prob 0.70 \
        --disturbance-force-max-n 1.5 \
        --disturbance-pitch-moment-max-nm 0.05 \
        --seed 1000

Nominal smoke test
------------------
    python scripts/collect_cnn_randomized_dataset.py \
        --model src/simulation/scene.xml \
        --out datasets/cnn_randomized_smoke.csv \
        --episodes 3 --duration 3 \
        --body-mass-scale-min 1 --body-mass-scale-max 1 \
        --body-inertia-scale-min 1 --body-inertia-scale-max 1 \
        --friction-min 1 --friction-max 1 \
        --slope-deg-min 0 --slope-deg-max 0 \
        --actuator-command-scale-min 1 \
        --actuator-command-scale-max 1 \
        --disturbance-prob 0

The output remains suitable for the existing nominal-model residual pipeline:
row k stores the measurement/truth at the END of the interval and the mean
actuator torque applied DURING that interval.
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# Reuse the validated aligned collector implementation.
# ---------------------------------------------------------------------------

_THIS_FILE = pathlib.Path(__file__).resolve()
for _p in (
    _THIS_FILE.parent,
    _THIS_FILE.parent.parent,
    pathlib.Path.cwd(),
    pathlib.Path.cwd() / "scripts",
):
    if _p.exists():
        sys.path.insert(0, str(_p))

try:
    import collect_ukf_slip_dataset as base
except Exception as exc:  # pragma: no cover - repository/runtime dependent
    raise RuntimeError(
        "Could not import scripts/collect_ukf_slip_dataset.py. "
        "Place this file in the same scripts/ directory and run from the "
        "repository root."
    ) from exc


COLLECTOR_BUILD = "cnn-domain-randomized-v1"


# ---------------------------------------------------------------------------
# Domain-randomization data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainHandles:
    floor_geom_id: int
    left_wheel_geom_id: int
    right_wheel_geom_id: int


@dataclass(frozen=True)
class BaselineDomainState:
    body_mass_kg: float
    body_inertia_kg_m2: np.ndarray
    floor_friction: np.ndarray
    left_wheel_friction: np.ndarray
    right_wheel_friction: np.ndarray
    gravity: np.ndarray


@dataclass(frozen=True)
class DomainRandomizationConfig:
    body_mass_scale_min: float = 0.90
    body_mass_scale_max: float = 1.10
    body_inertia_scale_min: float = 0.85
    body_inertia_scale_max: float = 1.15
    friction_min: float = 0.50
    friction_max: float = 1.20
    slope_deg_min: float = -5.0
    slope_deg_max: float = 5.0
    actuator_command_scale_min: float = 0.90
    actuator_command_scale_max: float = 1.10
    disturbance_prob: float = 0.70
    disturbance_force_max_n: float = 1.50
    disturbance_pitch_moment_max_nm: float = 0.05
    disturbance_min_peak_fraction: float = 0.50
    disturbance_duration_min_s: float = 0.05
    disturbance_duration_max_s: float = 0.20
    disturbance_start_fraction_min: float = 0.25
    disturbance_start_fraction_max: float = 0.75


@dataclass(frozen=True)
class EpisodeDomain:
    episode_seed: int
    body_mass_scale: float
    body_inertia_scale: float
    friction_mu: float
    slope_rad: float
    actuator_command_scale: float
    disturbance_kind: int  # 0 none, 1 force, 2 moment, 3 both
    disturbance_start_s: float
    disturbance_end_s: float
    disturbance_force_x_n: float
    disturbance_pitch_moment_y_nm: float

    @property
    def slope_deg(self) -> float:
        return math.degrees(self.slope_rad)

    @property
    def disturbance_scheduled(self) -> int:
        return int(self.disturbance_kind != 0)


@dataclass
class DisturbanceAccumulator:
    count: int = 0
    active_count: int = 0
    force_x_sum_n: float = 0.0
    pitch_moment_y_sum_nm: float = 0.0

    def add(self, active: bool, force_x_n: float, pitch_moment_y_nm: float) -> None:
        self.count += 1
        self.active_count += int(active)
        self.force_x_sum_n += float(force_x_n)
        self.pitch_moment_y_sum_nm += float(pitch_moment_y_nm)

    def summary(self) -> Dict[str, float | int]:
        if self.count <= 0:
            raise ValueError("DisturbanceAccumulator has no samples.")
        inv = 1.0 / self.count
        return {
            "disturbance_active": int(self.active_count > 0),
            "disturbance_active_fraction": float(self.active_count * inv),
            "disturbance_force_x_mean_n": float(self.force_x_sum_n * inv),
            "disturbance_pitch_moment_y_mean_nm": float(
                self.pitch_moment_y_sum_nm * inv
            ),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def uniform(rng: np.random.Generator, low: float, high: float) -> float:
    if high < low:
        raise ValueError(f"Invalid range [{low}, {high}]")
    if high == low:
        return float(low)
    return float(rng.uniform(low, high))


def sample_signed_peak(
    rng: np.random.Generator,
    max_abs: float,
    min_peak_fraction: float,
) -> float:
    if max_abs <= 0.0:
        return 0.0
    magnitude = uniform(rng, min_peak_fraction * max_abs, max_abs)
    sign = -1.0 if rng.random() < 0.5 else 1.0
    return sign * magnitude


def make_domain_handles(
    model: mujoco.MjModel,
    floor_geom: str,
    left_wheel_geom: str,
    right_wheel_geom: str,
) -> DomainHandles:
    return DomainHandles(
        floor_geom_id=base.name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, floor_geom
        ),
        left_wheel_geom_id=base.name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, left_wheel_geom
        ),
        right_wheel_geom_id=base.name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, right_wheel_geom
        ),
    )


def capture_baseline_domain_state(
    model: mujoco.MjModel,
    handles: base.ModelHandles,
    domain_handles: DomainHandles,
) -> BaselineDomainState:
    return BaselineDomainState(
        body_mass_kg=float(model.body_mass[handles.robot_body_id]),
        body_inertia_kg_m2=np.asarray(
            model.body_inertia[handles.robot_body_id], dtype=float
        ).copy(),
        floor_friction=np.asarray(
            model.geom_friction[domain_handles.floor_geom_id], dtype=float
        ).copy(),
        left_wheel_friction=np.asarray(
            model.geom_friction[domain_handles.left_wheel_geom_id], dtype=float
        ).copy(),
        right_wheel_friction=np.asarray(
            model.geom_friction[domain_handles.right_wheel_geom_id], dtype=float
        ).copy(),
        gravity=np.asarray(model.opt.gravity, dtype=float).copy(),
    )


def sample_episode_domain(
    rng: np.random.Generator,
    episode_seed: int,
    duration_s: float,
    cfg: DomainRandomizationConfig,
) -> EpisodeDomain:
    mass_scale = uniform(
        rng, cfg.body_mass_scale_min, cfg.body_mass_scale_max
    )
    inertia_scale = uniform(
        rng, cfg.body_inertia_scale_min, cfg.body_inertia_scale_max
    )
    friction = uniform(rng, cfg.friction_min, cfg.friction_max)
    slope_rad = math.radians(
        uniform(rng, cfg.slope_deg_min, cfg.slope_deg_max)
    )
    actuator_scale = uniform(
        rng,
        cfg.actuator_command_scale_min,
        cfg.actuator_command_scale_max,
    )

    disturbance_kind = 0
    disturbance_start = math.nan
    disturbance_end = math.nan
    force_x = 0.0
    pitch_moment = 0.0

    disturbance_enabled = (
        rng.random() < cfg.disturbance_prob
        and (
            cfg.disturbance_force_max_n > 0.0
            or cfg.disturbance_pitch_moment_max_nm > 0.0
        )
    )
    if disturbance_enabled:
        enabled_kinds: List[int] = []
        if cfg.disturbance_force_max_n > 0.0:
            enabled_kinds.append(1)
        if cfg.disturbance_pitch_moment_max_nm > 0.0:
            enabled_kinds.append(2)
        if (
            cfg.disturbance_force_max_n > 0.0
            and cfg.disturbance_pitch_moment_max_nm > 0.0
        ):
            enabled_kinds.append(3)

        disturbance_kind = int(rng.choice(enabled_kinds))
        pulse_duration = uniform(
            rng,
            cfg.disturbance_duration_min_s,
            cfg.disturbance_duration_max_s,
        )
        pulse_duration = min(pulse_duration, 0.90 * duration_s)

        nominal_low = cfg.disturbance_start_fraction_min * duration_s
        nominal_high = cfg.disturbance_start_fraction_max * duration_s
        latest_start = max(0.0, duration_s - pulse_duration)
        low = min(max(0.0, nominal_low), latest_start)
        high = min(max(low, nominal_high), latest_start)
        disturbance_start = uniform(rng, low, high)
        disturbance_end = disturbance_start + pulse_duration

        if disturbance_kind in (1, 3):
            force_x = sample_signed_peak(
                rng,
                cfg.disturbance_force_max_n,
                cfg.disturbance_min_peak_fraction,
            )
        if disturbance_kind in (2, 3):
            pitch_moment = sample_signed_peak(
                rng,
                cfg.disturbance_pitch_moment_max_nm,
                cfg.disturbance_min_peak_fraction,
            )

    return EpisodeDomain(
        episode_seed=int(episode_seed),
        body_mass_scale=mass_scale,
        body_inertia_scale=inertia_scale,
        friction_mu=friction,
        slope_rad=slope_rad,
        actuator_command_scale=actuator_scale,
        disturbance_kind=disturbance_kind,
        disturbance_start_s=float(disturbance_start),
        disturbance_end_s=float(disturbance_end),
        disturbance_force_x_n=float(force_x),
        disturbance_pitch_moment_y_nm=float(pitch_moment),
    )


def apply_episode_domain(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: base.ModelHandles,
    domain_handles: DomainHandles,
    baseline: BaselineDomainState,
    domain: EpisodeDomain,
) -> None:
    """Restore nominal values, then apply one episode's physical parameters."""

    body_id = handles.robot_body_id

    model.body_mass[body_id] = (
        baseline.body_mass_kg * domain.body_mass_scale
    )
    model.body_inertia[body_id, :] = (
        baseline.body_inertia_kg_m2 * domain.body_inertia_scale
    )

    # Set the same sliding friction on BOTH sides of the wheel-floor contact so
    # the requested value is not distorted by geom-pair mixing rules.  Keep the
    # nominal torsional and rolling friction entries unchanged.
    for geom_id, nominal in (
        (domain_handles.floor_geom_id, baseline.floor_friction),
        (domain_handles.left_wheel_geom_id, baseline.left_wheel_friction),
        (domain_handles.right_wheel_geom_id, baseline.right_wheel_friction),
    ):
        model.geom_friction[geom_id, :] = nominal
        model.geom_friction[geom_id, 0] = domain.friction_mu

    g = float(np.linalg.norm(baseline.gravity))
    if g <= 0.0:
        raise ValueError("Nominal MuJoCo gravity magnitude must be positive.")

    # Slope-aligned frame: +X points uphill when gamma > 0.
    model.opt.gravity[:] = np.array(
        [
            -g * math.sin(domain.slope_rad),
            0.0,
            -g * math.cos(domain.slope_rad),
        ],
        dtype=float,
    )

    # MuJoCo requires mj_setConst after runtime mass/inertia modifications.
    mujoco.mj_setConst(model, data)


def reset_episode_randomized(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot: base.RobotLqr,
    handles: base.ModelHandles,
    rng: np.random.Generator,
    geom: base.ModelGeometry,
    randomize: base.EpisodeRandomizationConfig,
    slope_rad: float,
) -> None:
    """Reset state while treating the requested initial pitch as world pitch."""

    mujoco.mj_resetData(model, data)
    base.reset_lqr_internal_state(robot)

    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    data.qfrc_applied[:] = 0.0
    data.xfrc_applied[:] = 0.0

    free_qpos_adr = int(model.jnt_qposadr[handles.free_joint_id])
    free_dof_adr = int(model.jnt_dofadr[handles.free_joint_id])

    init_roll_world = uniform(
        rng, -randomize.init_roll_max_rad, randomize.init_roll_max_rad
    )
    init_pitch_world = uniform(
        rng, -randomize.init_pitch_max_rad, randomize.init_pitch_max_rad
    )
    init_yaw_world = uniform(
        rng, -randomize.init_yaw_max_rad, randomize.init_yaw_max_rad
    )

    # W: gravity-vertical world frame, S: slope-aligned simulation frame.
    # R_SW = RotY(+gamma), so R_SB = R_SW * R_WB.
    rot_world_body = Rotation.from_euler(
        "xyz", [init_roll_world, init_pitch_world, init_yaw_world]
    )
    rot_slope_world = Rotation.from_euler("y", slope_rad)
    rot_slope_body = rot_slope_world * rot_world_body
    q_xyzw = rot_slope_body.as_quat()
    q_wxyz = np.array(
        [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float
    )

    data.qpos[free_qpos_adr : free_qpos_adr + 3] = [
        0.0,
        0.0,
        geom.initial_body_z,
    ]
    data.qpos[free_qpos_adr + 3 : free_qpos_adr + 7] = q_wxyz

    for joint_id in (
        handles.left_wheel_joint_id,
        handles.right_wheel_joint_id,
    ):
        data.qpos[int(model.jnt_qposadr[joint_id])] = 0.0

    v_forward_body = uniform(
        rng,
        -randomize.init_forward_vel_max_m_s,
        randomize.init_forward_vel_max_m_s,
    )
    v_slope = rot_slope_body.apply([v_forward_body, 0.0, 0.0])
    data.qvel[free_dof_adr : free_dof_adr + 3] = v_slope

    # Rotation about Y is unchanged by the W<->S coordinate rotation.
    data.qvel[free_dof_adr + 4] = uniform(
        rng,
        -randomize.init_pitch_rate_max_rad_s,
        randomize.init_pitch_rate_max_rad_s,
    )

    # A non-zero slope means the robot is pitched in the slope-aligned frame.
    # Recompute the free-body z translation so both wheel centers still start
    # one wheel radius above the horizontal simulation plane.
    mujoco.mj_forward(model, data)
    wheel_center_z = 0.5 * (
        float(data.xanchor[handles.left_wheel_joint_id, 2])
        + float(data.xanchor[handles.right_wheel_joint_id, 2])
    )
    desired_wheel_center_z = geom.floor_z + geom.wheel_radius
    data.qpos[free_qpos_adr + 2] += (
        desired_wheel_center_z - wheel_center_z
    )

    mujoco.mj_forward(model, data)


def get_kinematics_randomized(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: base.ModelHandles,
    wheel_radius: float,
    signs: base.SignConvention,
    slope_rad: float,
) -> Dict[str, float | np.ndarray]:
    """Return the existing kinematics with pose transformed back to world W."""

    kin = dict(base.get_kinematics(model, data, handles, wheel_radius, signs))

    sim_quat = np.asarray(kin["quat_wxyz"], dtype=float).copy()
    sim_pos = np.asarray(kin["body_pos"], dtype=float).copy()
    sim_axle = np.asarray(kin["axle_pos"], dtype=float).copy()
    sim_vel = np.asarray(kin["linear_vel_world"], dtype=float).copy()
    sim_ang = np.asarray(kin["angular_vel"], dtype=float).copy()

    rot_slope_body = Rotation.from_quat(
        [sim_quat[1], sim_quat[2], sim_quat[3], sim_quat[0]]
    )
    rot_world_slope = Rotation.from_euler("y", -slope_rad)
    rot_world_body = rot_world_slope * rot_slope_body

    roll_w, pitch_w, yaw_w = rot_world_body.as_euler("xyz", degrees=False)
    q_xyzw_w = rot_world_body.as_quat()
    q_wxyz_w = np.array(
        [q_xyzw_w[3], q_xyzw_w[0], q_xyzw_w[1], q_xyzw_w[2]],
        dtype=float,
    )

    kin["sim_quat_wxyz"] = sim_quat
    kin["sim_body_pos"] = sim_pos
    kin["sim_axle_pos"] = sim_axle
    kin["sim_linear_vel_world"] = sim_vel
    kin["sim_angular_vel"] = sim_ang

    kin["body_pos"] = rot_world_slope.apply(sim_pos)
    kin["axle_pos"] = rot_world_slope.apply(sim_axle)
    kin["quat_wxyz"] = q_wxyz_w
    kin["linear_vel_world"] = rot_world_slope.apply(sim_vel)
    kin["angular_vel"] = rot_world_slope.apply(sim_ang)
    kin["roll_rad"] = float(roll_w)
    kin["pitch_rad"] = float(pitch_w)
    kin["yaw_rad"] = float(yaw_w)

    # State position is distance along the road (+X of the slope frame), not
    # horizontal projection in the gravity-vertical frame.
    kin["state_position_true_m"] = float(sim_axle[0])
    return kin


def compute_and_apply_lqr_randomized(
    robot: base.RobotLqr,
    data: mujoco.MjData,
    handles: base.ModelHandles,
    speed_setpoint: float,
    yaw_setpoint: float,
    slope_rad: float,
    actuator_command_scale: float,
) -> Dict[str, float | int]:
    """Existing LQR update, but use gravity-vertical pitch and scale command."""

    robot.set_velocity_linear_set_point(speed_setpoint)
    robot.set_yaw(yaw_setpoint)

    sim_quat = np.asarray(data.xquat[handles.robot_body_id], dtype=float)
    rot_slope_body = Rotation.from_quat(
        [sim_quat[1], sim_quat[2], sim_quat[3], sim_quat[0]]
    )
    rot_world_body = Rotation.from_euler("y", -slope_rad) * rot_slope_body
    pitch_world = float(rot_world_body.as_euler("xyz", degrees=False)[1])

    pitch_for_lqr = -pitch_world
    pitch_dot = robot.get_pitch_dot()

    robot.pitch_dot_filtered = (
        robot.pitch_dot_filtered * 0.975 + pitch_dot * 0.025
    )
    wheel_vel_avg = robot.get_wheel_velocity()
    robot.velocity_angular_filtered = (
        robot.velocity_angular_filtered * 0.975 + wheel_vel_avg * 0.025
    )

    velocity_linear_error = robot.velocity_linear_set_point - (
        robot.velocity_angular_filtered * base.WHEEL_RADIUS
    )
    lqr_v = (
        base.LQR_K[0] * (0.0 - pitch_for_lqr)
        + base.LQR_K[1] * robot.pitch_dot_filtered
        + base.LQR_K[2] * 0.0
        + base.LQR_K[3] * velocity_linear_error
    )

    motor_velocity_raw = -lqr_v / base.WHEEL_RADIUS
    motor_velocity_cmd = base.clamp(
        motor_velocity_raw, -base.MAX_MOTOR_VEL, base.MAX_MOTOR_VEL
    )

    ctrl_l = -motor_velocity_cmd + robot.yaw
    ctrl_r = motor_velocity_cmd + robot.yaw
    ctrl_l_applied = actuator_command_scale * ctrl_l
    ctrl_r_applied = actuator_command_scale * ctrl_r

    data.ctrl[handles.left_actuator_id] = ctrl_l_applied
    data.ctrl[handles.right_actuator_id] = ctrl_r_applied

    return {
        "lqr_pitch_rad": float(pitch_world),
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
        "lqr_saturated": int(
            abs(motor_velocity_raw) > base.MAX_MOTOR_VEL
        ),
        "ctrl_l_rad_s": float(ctrl_l),
        "ctrl_r_rad_s": float(ctrl_r),
        "ctrl_l_applied_rad_s": float(ctrl_l_applied),
        "ctrl_r_applied_rad_s": float(ctrl_r_applied),
    }


def make_sensor_measurements_randomized(
    kin: Dict[str, float | np.ndarray],
    prev_sim_linear_vel: np.ndarray,
    dt: float,
    gravity_sim: np.ndarray,
    gyro_bias: np.ndarray,
    wheel_radius: float,
    signs: base.SignConvention,
    noise: base.SensorNoiseConfig,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """Same pseudo-sensors as the base collector, using the tilted gravity."""

    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"Sensor interval dt must be positive, got {dt}")

    sim_quat = np.asarray(kin["sim_quat_wxyz"], dtype=float)
    rot_slope_body = Rotation.from_quat(
        [sim_quat[1], sim_quat[2], sim_quat[3], sim_quat[0]]
    )

    sim_linear_vel = np.asarray(
        kin["sim_linear_vel_world"], dtype=float
    )
    sim_angular_vel = np.asarray(kin["sim_angular_vel"], dtype=float)
    world_angular_vel = np.asarray(kin["angular_vel"], dtype=float)

    acc_sim = (sim_linear_vel - prev_sim_linear_vel) / dt
    specific_force_body = rot_slope_body.inv().apply(
        acc_sim - np.asarray(gravity_sim, dtype=float)
    )
    accel_meas = specific_force_body + rng.normal(
        0.0, noise.accel_noise_std, size=3
    )

    # Preserve the base collector's world-axis pseudo-gyro convention.  The
    # pitch Y axis is identical in the slope-aligned and gravity-vertical
    # frames, which is the channel used by the estimator.
    gyro_meas = world_angular_vel + gyro_bias + rng.normal(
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

    body_pos_world = np.asarray(kin["body_pos"], dtype=float)
    vision_body_pos = body_pos_world + rng.normal(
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
    encoder_measurement_noise = (
        encoder_forward_vel_meas - wheel_forward_vel_true
    )

    world_ang = world_angular_vel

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
        "encoder_forward_vel_meas_m_s": float(
            encoder_forward_vel_meas
        ),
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
        "target_slip_error_m_s": float(slip_error_true),
        "target_encoder_forward_vel_error_m_s": float(
            body_forward_vel_true - encoder_forward_vel_meas
        ),
        # Preserve the base collector's residual semantics.  For the pitch
        # axis, S and W share the same Y direction, so this remains exact.
        "target_gyro_x_error_rad_s": float(world_ang[0] - gyro_meas[0]),
        "target_gyro_y_error_rad_s": float(world_ang[1] - gyro_meas[1]),
        "target_gyro_z_error_rad_s": float(world_ang[2] - gyro_meas[2]),
        "target_vision_x_error_m": float(
            body_pos_world[0] - vision_body_pos[0]
        ),
        "target_vision_y_error_m": float(
            body_pos_world[1] - vision_body_pos[1]
        ),
        "target_vision_z_error_m": float(
            body_pos_world[2] - vision_body_pos[2]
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


def disturbance_at_time(
    domain: EpisodeDomain, time_s: float
) -> Tuple[bool, float, float]:
    active = bool(
        domain.disturbance_scheduled
        and domain.disturbance_start_s <= time_s < domain.disturbance_end_s
    )
    if not active:
        return False, 0.0, 0.0
    return (
        True,
        domain.disturbance_force_x_n,
        domain.disturbance_pitch_moment_y_nm,
    )


def apply_disturbance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: base.ModelHandles,
    force_x_n: float,
    pitch_moment_y_nm: float,
) -> None:
    """Apply force/moment in the slope-aligned global frame for one step."""

    data.qfrc_applied[:] = 0.0
    if abs(force_x_n) <= 0.0 and abs(pitch_moment_y_nm) <= 0.0:
        return

    force = np.array([force_x_n, 0.0, 0.0], dtype=float)
    torque = np.array([0.0, pitch_moment_y_nm, 0.0], dtype=float)
    point = np.asarray(data.xipos[handles.robot_body_id], dtype=float).copy()
    mujoco.mj_applyFT(
        model,
        data,
        force,
        torque,
        point,
        handles.robot_body_id,
        data.qfrc_applied,
    )


def domain_row(
    baseline: BaselineDomainState,
    domain: EpisodeDomain,
    gravity_sim: np.ndarray,
) -> Dict[str, float | int]:
    body_inertia = baseline.body_inertia_kg_m2 * domain.body_inertia_scale
    return {
        "episode_seed": int(domain.episode_seed),
        "domain_body_mass_scale": float(domain.body_mass_scale),
        "domain_body_mass_kg": float(
            baseline.body_mass_kg * domain.body_mass_scale
        ),
        "domain_body_inertia_scale": float(domain.body_inertia_scale),
        "domain_body_inertia_x_kg_m2": float(body_inertia[0]),
        "domain_body_inertia_y_kg_m2": float(body_inertia[1]),
        "domain_body_inertia_z_kg_m2": float(body_inertia[2]),
        "domain_friction_mu": float(domain.friction_mu),
        "domain_slope_rad": float(domain.slope_rad),
        "domain_slope_deg": float(domain.slope_deg),
        "domain_gravity_x_m_s2": float(gravity_sim[0]),
        "domain_gravity_y_m_s2": float(gravity_sim[1]),
        "domain_gravity_z_m_s2": float(gravity_sim[2]),
        "domain_actuator_command_scale": float(
            domain.actuator_command_scale
        ),
        "domain_disturbance_scheduled": int(
            domain.disturbance_scheduled
        ),
        "domain_disturbance_kind": int(domain.disturbance_kind),
        "domain_disturbance_start_s": float(domain.disturbance_start_s),
        "domain_disturbance_end_s": float(domain.disturbance_end_s),
        "domain_disturbance_force_x_n": float(
            domain.disturbance_force_x_n
        ),
        "domain_disturbance_pitch_moment_y_nm": float(
            domain.disturbance_pitch_moment_y_nm
        ),
    }


DOMAIN_FIELDNAMES: List[str] = [
    "episode_seed",
    "domain_body_mass_scale",
    "domain_body_mass_kg",
    "domain_body_inertia_scale",
    "domain_body_inertia_x_kg_m2",
    "domain_body_inertia_y_kg_m2",
    "domain_body_inertia_z_kg_m2",
    "domain_friction_mu",
    "domain_slope_rad",
    "domain_slope_deg",
    "domain_gravity_x_m_s2",
    "domain_gravity_y_m_s2",
    "domain_gravity_z_m_s2",
    "domain_actuator_command_scale",
    "domain_disturbance_scheduled",
    "domain_disturbance_kind",
    "domain_disturbance_start_s",
    "domain_disturbance_end_s",
    "domain_disturbance_force_x_n",
    "domain_disturbance_pitch_moment_y_nm",
    "disturbance_active",
    "disturbance_active_fraction",
    "disturbance_force_x_mean_n",
    "disturbance_pitch_moment_y_mean_nm",
    "ctrl_l_applied_rad_s",
    "ctrl_r_applied_rad_s",
]

# Insert domain labels immediately after the base timing/failure columns.  The
# exact order is not mathematically important, but deterministic headers matter
# for safe append mode.
FIELDNAMES: List[str] = list(base.FIELDNAMES)
_insert_at = FIELDNAMES.index("is_fallen") + 1
for _name in reversed(DOMAIN_FIELDNAMES):
    if _name not in FIELDNAMES:
        FIELDNAMES.insert(_insert_at, _name)


def build_row_randomized(
    *,
    baseline_domain: BaselineDomainState,
    domain: EpisodeDomain,
    disturbance_info: Dict[str, float | int],
    gravity_sim: np.ndarray,
    **base_kwargs,
) -> Dict[str, float | int]:
    row = base.build_row(**base_kwargs)
    row.update(domain_row(baseline_domain, domain, gravity_sim))
    row.update(disturbance_info)
    return row


# ---------------------------------------------------------------------------
# Episode collection
# ---------------------------------------------------------------------------


def collect_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot: base.RobotLqr,
    handles: base.ModelHandles,
    domain_handles: DomainHandles,
    baseline_domain: BaselineDomainState,
    domain: EpisodeDomain,
    signs: base.SignConvention,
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
    geom: base.ModelGeometry,
    randomize: base.EpisodeRandomizationConfig,
    noise: base.SensorNoiseConfig,
    fall_pitch_deg: float,
) -> Tuple[int, int, bool]:
    apply_episode_domain(
        model,
        data,
        handles,
        domain_handles,
        baseline_domain,
        domain,
    )
    reset_episode_randomized(
        model,
        data,
        robot,
        handles,
        rng,
        geom,
        randomize,
        domain.slope_rad,
    )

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

    initial_kin = get_kinematics_randomized(
        model,
        data,
        handles,
        geom.wheel_radius,
        signs,
        domain.slope_rad,
    )
    prev_sim_linear_velocity = np.asarray(
        initial_kin["sim_linear_vel_world"], dtype=float
    ).copy()

    fall_pitch_rad = math.radians(fall_pitch_deg)
    # The simulation frame has a horizontal floor, so this z threshold remains
    # valid even for non-zero domain_slope_rad.
    min_z = geom.floor_z - 0.05

    for control_step in range(n_control_steps):
        speed_setpoint, yaw_setpoint, next_change_t = base.sample_commands(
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

        lqr_info = compute_and_apply_lqr_randomized(
            robot,
            data,
            handles,
            speed_setpoint,
            yaw_setpoint,
            domain.slope_rad,
            domain.actuator_command_scale,
        )
        interval_start_time = float(data.time)
        interval_start_sim_velocity = prev_sim_linear_velocity.copy()
        torque_acc = base.TorqueAccumulator()
        disturbance_acc = DisturbanceAccumulator()

        for _substep in range(substeps):
            if log_every_physics_step:
                step_start_time = float(data.time)
                step_prev_sim_velocity = prev_sim_linear_velocity.copy()

            active, force_x, pitch_moment = disturbance_at_time(
                domain, float(data.time)
            )
            apply_disturbance(
                model,
                data,
                handles,
                force_x,
                pitch_moment,
            )
            disturbance_acc.add(active, force_x, pitch_moment)

            mujoco.mj_step(model, data)
            physics_step += 1
            torque_acc.add(data, handles, signs)

            if log_every_physics_step:
                kin = get_kinematics_randomized(
                    model,
                    data,
                    handles,
                    geom.wheel_radius,
                    signs,
                    domain.slope_rad,
                )
                current_sim_velocity = np.asarray(
                    kin["sim_linear_vel_world"], dtype=float
                ).copy()
                fell_now = base.check_fallen(
                    data=data,
                    handles=handles,
                    pitch_rad=float(kin["pitch_rad"]),
                    fall_pitch_rad=fall_pitch_rad,
                    min_z=min_z,
                )
                sensor = make_sensor_measurements_randomized(
                    kin=kin,
                    prev_sim_linear_vel=step_prev_sim_velocity,
                    dt=physics_dt,
                    gravity_sim=np.asarray(model.opt.gravity, dtype=float),
                    gyro_bias=gyro_bias,
                    wheel_radius=geom.wheel_radius,
                    signs=signs,
                    noise=noise,
                    rng=rng,
                )

                one_torque = base.TorqueAccumulator()
                one_torque.add(data, handles, signs)
                one_disturbance = DisturbanceAccumulator()
                one_disturbance.add(active, force_x, pitch_moment)

                writer.writerow(
                    build_row_randomized(
                        baseline_domain=baseline_domain,
                        domain=domain,
                        disturbance_info=one_disturbance.summary(),
                        gravity_sim=np.asarray(model.opt.gravity, dtype=float),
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
                        torque_info=one_torque.summary(),
                        kin=kin,
                        sensor=sensor,
                        gyro_bias=gyro_bias,
                        is_fallen=int(fell_now),
                    )
                )
                rows_written += 1
                prev_sim_linear_velocity = current_sim_velocity

                if fell_now:
                    fell = True
                    break

        # Applied forces persist until explicitly changed; clear after each
        # control interval as a defensive measure (also cleared every substep).
        data.qfrc_applied[:] = 0.0

        if not log_every_physics_step:
            interval_end_time = float(data.time)
            actual_dt = interval_end_time - interval_start_time

            kin = get_kinematics_randomized(
                model,
                data,
                handles,
                geom.wheel_radius,
                signs,
                domain.slope_rad,
            )
            current_sim_velocity = np.asarray(
                kin["sim_linear_vel_world"], dtype=float
            ).copy()
            sensor = make_sensor_measurements_randomized(
                kin=kin,
                prev_sim_linear_vel=interval_start_sim_velocity,
                dt=actual_dt,
                gravity_sim=np.asarray(model.opt.gravity, dtype=float),
                gyro_bias=gyro_bias,
                wheel_radius=geom.wheel_radius,
                signs=signs,
                noise=noise,
                rng=rng,
            )
            fell_now = base.check_fallen(
                data=data,
                handles=handles,
                pitch_rad=float(kin["pitch_rad"]),
                fall_pitch_rad=fall_pitch_rad,
                min_z=min_z,
            )
            writer.writerow(
                build_row_randomized(
                    baseline_domain=baseline_domain,
                    domain=domain,
                    disturbance_info=disturbance_acc.summary(),
                    gravity_sim=np.asarray(model.opt.gravity, dtype=float),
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
            prev_sim_linear_velocity = current_sim_velocity

            if fell_now:
                fell = True

        if fell:
            break

    data.qfrc_applied[:] = 0.0
    data.xfrc_applied[:] = 0.0
    return rows_written, physics_step, fell


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Collect an aligned CNN/UKF MuJoCo dataset with episode-wise "
            "plant, slope, friction, actuator and disturbance randomization."
        )
    )

    p.add_argument("--model", type=str, default=None)
    p.add_argument(
        "--out", type=str, default="datasets/cnn_randomized_dataset.csv"
    )
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--episode-offset", type=int, default=0)
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--control-hz", type=float, default=200.0)

    p.add_argument(
        "--cmd-mode",
        choices=["zero", "random_step", "sine"],
        default="random_step",
    )
    p.add_argument("--max-speed", type=float, default=0.10)
    p.add_argument("--max-yaw", type=float, default=0.0)
    p.add_argument("--command-interval", type=float, default=2.0)

    p.add_argument("--init-pitch-deg", type=float, default=8.0)
    p.add_argument("--init-roll-deg", type=float, default=0.0)
    p.add_argument("--init-yaw-deg", type=float, default=0.0)
    p.add_argument("--init-forward-vel", type=float, default=0.20)
    p.add_argument("--init-pitch-rate", type=float, default=0.50)
    p.add_argument("--fall-pitch-deg", type=float, default=60.0)

    p.add_argument("--left-wheel-sign", type=float, default=-1.0)
    p.add_argument("--right-wheel-sign", type=float, default=1.0)
    p.add_argument("--left-torque-sign", type=float, default=-1.0)
    p.add_argument("--right-torque-sign", type=float, default=1.0)

    p.add_argument("--robot-body", default="robot_body")
    p.add_argument("--free-joint", default="robot_body_joint")
    p.add_argument("--left-wheel-joint", default="torso_l_wheel")
    p.add_argument("--right-wheel-joint", default="torso_r_wheel")
    p.add_argument("--left-actuator", default="motor_l_wheel")
    p.add_argument("--right-actuator", default="motor_r_wheel")
    p.add_argument("--floor-geom", default="floor")
    p.add_argument("--left-wheel-geom", default="l_wheel_geom")
    p.add_argument("--right-wheel-geom", default="r_wheel_geom")
    p.add_argument("--left-wheel-body", default="l_wheel")
    p.add_argument("--right-wheel-body", default="r_wheel")

    p.add_argument("--body-mass-scale-min", type=float, default=0.90)
    p.add_argument("--body-mass-scale-max", type=float, default=1.10)
    p.add_argument("--body-inertia-scale-min", type=float, default=0.85)
    p.add_argument("--body-inertia-scale-max", type=float, default=1.15)
    p.add_argument("--friction-min", type=float, default=0.50)
    p.add_argument("--friction-max", type=float, default=1.20)
    p.add_argument("--slope-deg-min", type=float, default=-5.0)
    p.add_argument("--slope-deg-max", type=float, default=5.0)
    p.add_argument(
        "--actuator-command-scale-min", type=float, default=0.90
    )
    p.add_argument(
        "--actuator-command-scale-max", type=float, default=1.10
    )

    p.add_argument("--disturbance-prob", type=float, default=0.70)
    p.add_argument("--disturbance-force-max-n", type=float, default=1.50)
    p.add_argument(
        "--disturbance-pitch-moment-max-nm", type=float, default=0.05
    )
    p.add_argument(
        "--disturbance-min-peak-fraction", type=float, default=0.50
    )
    p.add_argument(
        "--disturbance-duration-min-s", type=float, default=0.05
    )
    p.add_argument(
        "--disturbance-duration-max-s", type=float, default=0.20
    )
    p.add_argument(
        "--disturbance-start-fraction-min", type=float, default=0.25
    )
    p.add_argument(
        "--disturbance-start-fraction-max", type=float, default=0.75
    )

    p.add_argument("--physics-timestep", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--append", action="store_true")
    p.add_argument("--log-every-physics-step", action="store_true")
    return p.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.episodes < 1:
        raise ValueError("--episodes must be >= 1")
    if args.episode_offset < 0:
        raise ValueError("--episode-offset must be >= 0")
    if args.duration <= 0.0:
        raise ValueError("--duration must be positive")
    if args.control_hz <= 0.0:
        raise ValueError("--control-hz must be positive")
    if args.command_interval <= 0.0:
        raise ValueError("--command-interval must be positive")
    if args.physics_timestep is not None and args.physics_timestep <= 0.0:
        raise ValueError("--physics-timestep must be positive")

    ordered_ranges = [
        ("body mass scale", args.body_mass_scale_min, args.body_mass_scale_max),
        (
            "body inertia scale",
            args.body_inertia_scale_min,
            args.body_inertia_scale_max,
        ),
        ("friction", args.friction_min, args.friction_max),
        ("slope", args.slope_deg_min, args.slope_deg_max),
        (
            "actuator command scale",
            args.actuator_command_scale_min,
            args.actuator_command_scale_max,
        ),
        (
            "disturbance duration",
            args.disturbance_duration_min_s,
            args.disturbance_duration_max_s,
        ),
        (
            "disturbance start fraction",
            args.disturbance_start_fraction_min,
            args.disturbance_start_fraction_max,
        ),
    ]
    for name, low, high in ordered_ranges:
        if not np.isfinite(low) or not np.isfinite(high) or high < low:
            raise ValueError(f"Invalid {name} range: [{low}, {high}]")

    if args.body_mass_scale_min <= 0.0:
        raise ValueError("Body mass scale must stay positive")
    if args.body_inertia_scale_min <= 0.0:
        raise ValueError("Body inertia scale must stay positive")
    if args.friction_min <= 0.0:
        raise ValueError("Friction must stay positive")
    if args.actuator_command_scale_min <= 0.0:
        raise ValueError("Actuator command scale must stay positive")
    if not 0.0 <= args.disturbance_prob <= 1.0:
        raise ValueError("--disturbance-prob must be in [0, 1]")
    if args.disturbance_force_max_n < 0.0:
        raise ValueError("--disturbance-force-max-n must be >= 0")
    if args.disturbance_pitch_moment_max_nm < 0.0:
        raise ValueError("--disturbance-pitch-moment-max-nm must be >= 0")
    if not 0.0 <= args.disturbance_min_peak_fraction <= 1.0:
        raise ValueError("--disturbance-min-peak-fraction must be in [0,1]")
    if args.disturbance_duration_min_s <= 0.0:
        raise ValueError("Disturbance duration must be positive")
    if not 0.0 <= args.disturbance_start_fraction_min <= 1.0:
        raise ValueError("Disturbance start fraction must be in [0,1]")
    if not 0.0 <= args.disturbance_start_fraction_max <= 1.0:
        raise ValueError("Disturbance start fraction must be in [0,1]")


def validate_append_header(path: pathlib.Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("r", newline="") as f:
        existing = next(csv.reader(f), [])
    if existing != FIELDNAMES:
        raise ValueError(
            "Cannot append: existing CSV header does not match this "
            "domain-randomized collector. Use a new output path."
        )


def make_domain_config(args: argparse.Namespace) -> DomainRandomizationConfig:
    return DomainRandomizationConfig(
        body_mass_scale_min=args.body_mass_scale_min,
        body_mass_scale_max=args.body_mass_scale_max,
        body_inertia_scale_min=args.body_inertia_scale_min,
        body_inertia_scale_max=args.body_inertia_scale_max,
        friction_min=args.friction_min,
        friction_max=args.friction_max,
        slope_deg_min=args.slope_deg_min,
        slope_deg_max=args.slope_deg_max,
        actuator_command_scale_min=args.actuator_command_scale_min,
        actuator_command_scale_max=args.actuator_command_scale_max,
        disturbance_prob=args.disturbance_prob,
        disturbance_force_max_n=args.disturbance_force_max_n,
        disturbance_pitch_moment_max_nm=(
            args.disturbance_pitch_moment_max_nm
        ),
        disturbance_min_peak_fraction=args.disturbance_min_peak_fraction,
        disturbance_duration_min_s=args.disturbance_duration_min_s,
        disturbance_duration_max_s=args.disturbance_duration_max_s,
        disturbance_start_fraction_min=(
            args.disturbance_start_fraction_min
        ),
        disturbance_start_fraction_max=(
            args.disturbance_start_fraction_max
        ),
    )


def main() -> None:
    args = parse_args()
    validate_args(args)

    model_path = base.resolve_model_path(args.model)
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
    robot = base.RobotLqr(model, data)

    handles = base.make_model_handles(
        model=model,
        robot_body=args.robot_body,
        free_joint=args.free_joint,
        left_wheel_joint=args.left_wheel_joint,
        right_wheel_joint=args.right_wheel_joint,
        left_actuator=args.left_actuator,
        right_actuator=args.right_actuator,
    )
    geom = base.infer_model_geometry(
        model=model,
        floor_geom=args.floor_geom,
        left_wheel_geom=args.left_wheel_geom,
        right_wheel_geom=args.right_wheel_geom,
        left_wheel_body=args.left_wheel_body,
        right_wheel_body=args.right_wheel_body,
    )
    domain_handles = make_domain_handles(
        model,
        args.floor_geom,
        args.left_wheel_geom,
        args.right_wheel_geom,
    )
    baseline_domain = capture_baseline_domain_state(
        model, handles, domain_handles
    )

    signs = base.SignConvention(
        left_wheel_sign=args.left_wheel_sign,
        right_wheel_sign=args.right_wheel_sign,
        left_torque_sign=args.left_torque_sign,
        right_torque_sign=args.right_torque_sign,
    )
    initial_randomization = base.EpisodeRandomizationConfig(
        init_pitch_max_rad=math.radians(args.init_pitch_deg),
        init_roll_max_rad=math.radians(args.init_roll_deg),
        init_yaw_max_rad=math.radians(args.init_yaw_deg),
        init_forward_vel_max_m_s=args.init_forward_vel,
        init_pitch_rate_max_rad_s=args.init_pitch_rate,
    )
    noise = base.SensorNoiseConfig()
    domain_cfg = make_domain_config(args)

    physics_dt = float(model.opt.timestep)
    substeps = max(1, int(round((1.0 / args.control_hz) / physics_dt)))
    effective_control_dt = substeps * physics_dt

    print("=== CNN domain-randomized MuJoCo dataset collector ===")
    print(f"collector build          : {COLLECTOR_BUILD}")
    print(f"base collector build     : {base.COLLECTOR_BUILD}")
    print(f"model                    : {model_path}")
    print(f"out                      : {out_path}")
    print(f"episodes                 : {args.episodes}")
    print(f"episode offset           : {args.episode_offset}")
    print(f"duration                 : {args.duration:.3f} s")
    print(f"XML physics_dt           : {xml_physics_dt:.9g} s")
    print(f"active physics_dt        : {physics_dt:.9g} s")
    print(f"effective control_dt     : {effective_control_dt:.9g} s")
    print(f"effective control_hz     : {1.0/effective_control_dt:.3f} Hz")
    print(f"body mass nominal        : {baseline_domain.body_mass_kg:.6g} kg")
    print(
        "body inertia nominal     : "
        f"{baseline_domain.body_inertia_kg_m2} kg m^2"
    )
    print(
        "mass scale range         : "
        f"[{args.body_mass_scale_min:.3g}, {args.body_mass_scale_max:.3g}]"
    )
    print(
        "inertia scale range      : "
        f"[{args.body_inertia_scale_min:.3g}, {args.body_inertia_scale_max:.3g}]"
    )
    print(
        "friction range           : "
        f"[{args.friction_min:.3g}, {args.friction_max:.3g}]"
    )
    print(
        "slope range              : "
        f"[{args.slope_deg_min:.3g}, {args.slope_deg_max:.3g}] deg"
    )
    print(
        "actuator cmd scale       : "
        f"[{args.actuator_command_scale_min:.3g}, "
        f"{args.actuator_command_scale_max:.3g}]"
    )
    print(
        "disturbance              : "
        f"p={args.disturbance_prob:.3g}, "
        f"|Fx|<= {args.disturbance_force_max_n:.3g} N, "
        f"|My|<= {args.disturbance_pitch_moment_max_nm:.3g} Nm"
    )
    print()

    if abs(geom.wheel_radius - base.WHEEL_RADIUS) > 1e-6:
        print(
            "[WARN] XML wheel radius differs from robot_lqr.WHEEL_RADIUS. "
            "The dataset uses XML radius for encoder truth while LQR uses its "
            "existing nominal constant."
        )
    if abs(args.max_yaw) > 1e-12 or abs(args.init_yaw_deg) > 1e-12:
        print(
            "[WARN] The current estimator is longitudinal-pitch. Keep yaw at "
            "zero for the first randomized benchmark."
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

        for local_ep in range(args.episodes):
            episode = args.episode_offset + local_ep
            episode_seed = int(
                np.random.SeedSequence([args.seed, episode])
                .generate_state(1, dtype=np.uint32)[0]
            )
            rng = np.random.default_rng(episode_seed)
            domain = sample_episode_domain(
                rng, episode_seed, args.duration, domain_cfg
            )

            rows, physics_steps, fell = collect_episode(
                model=model,
                data=data,
                robot=robot,
                handles=handles,
                domain_handles=domain_handles,
                baseline_domain=baseline_domain,
                domain=domain,
                signs=signs,
                episode=episode,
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
                randomize=initial_randomization,
                noise=noise,
                fall_pitch_deg=args.fall_pitch_deg,
            )
            total_rows += rows
            total_physics_steps += physics_steps
            fallen_episodes += int(fell)

            status = "FELL" if fell else "OK"
            disturbance_text = (
                "none"
                if not domain.disturbance_scheduled
                else (
                    f"kind={domain.disturbance_kind}, "
                    f"t=[{domain.disturbance_start_s:.2f},"
                    f"{domain.disturbance_end_s:.2f}], "
                    f"Fx={domain.disturbance_force_x_n:+.2f}N, "
                    f"My={domain.disturbance_pitch_moment_y_nm:+.3f}Nm"
                )
            )
            print(
                f"[episode {episode:04d}] {status} | rows={rows}, "
                f"m={domain.body_mass_scale:.3f}x, "
                f"I={domain.body_inertia_scale:.3f}x, "
                f"mu={domain.friction_mu:.3f}, "
                f"slope={domain.slope_deg:+.2f}deg, "
                f"act={domain.actuator_command_scale:.3f}x, "
                f"dist={disturbance_text}"
            )

    print()
    print(f"Saved: {out_path}")
    print(f"Total rows: {total_rows:,}")
    print(f"Total physics steps: {total_physics_steps:,}")
    print(f"Fallen episodes: {fallen_episodes}/{args.episodes}")
    print()
    print("Important downstream rule:")
    print(
        "  Keep domain_* and disturbance-plan columns for stratified analysis, "
        "not as CNN input features unless you explicitly study a privileged-"
        "information oracle."
    )
    print(
        "  Compute process-residual labels against ONE FIXED nominal dynamics "
        "model; do not re-fit the nominal model separately for each episode."
    )


if __name__ == "__main__":
    main()
