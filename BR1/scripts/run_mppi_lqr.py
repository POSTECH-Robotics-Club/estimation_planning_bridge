#!/usr/bin/env python3
"""키보드 조작 + 원본 collector의 6-state 정답/가상 센서 표시."""

import argparse, json
from pathlib import Path
from state_mppi_bridge import Bridge
import math
import sys
import time
from contextlib import nullcontext
from itertools import count

import mujoco
import numpy as np
from run_headless_lqr import (
    MODEL_PATH,
    RobotLqr,
    get_floor_z,
    infer_body_z_for_wheel_contact,
    set_initial_pose,
    reset_filters_and_commands,
)
from collect_ukf_slip_dataset import (
    make_model_handles,
    get_kinematics,
    make_sensor_measurements,
    SignConvention,
    SensorNoiseConfig,
)


def keys():
    # Windows 터미널에 초점을 두고 조작. 명령은 Space까지 유지.
    import msvcrt

    result = []
    while msvcrt.kbhit():
        k = msvcrt.getwch()
        if k in ("\x00", "\xe0"):
            k = {"H": "w", "P": "s", "K": "a", "M": "d"}.get(msvcrt.getwch(), "")
        result.append(k.lower())
    return result


def yaw_rate(kin):
    roll, pitch = kin["roll_rad"], kin["pitch_rad"]
    angular = kin["angular_vel"]
    if abs(math.cos(pitch)) < 1e-6:
        return 0.0
    return float(
        (math.sin(roll) * angular[1] + math.cos(roll) * angular[2]) / math.cos(pitch)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--speed", type=float, default=0.05, help="W/S 목표 속도(m/s)")
    p.add_argument(
        "--turn-rate", type=float, default=0.4, help="A/D 목표 yaw rate(rad/s)"
    )
    p.add_argument("--yaw-kp", type=float, default=2.0)
    p.add_argument("--yaw-offset-limit", type=float, default=5.0)
    p.add_argument(
        "--gyro-bias",
        type=float,
        default=0.015,
        help="가상 gyro Y축에 주입할 bias(rad/s), 추정값 아님",
    )
    p.add_argument("--duration", type=float, default=0)
    p.add_argument("--print-hz", type=float, default=5)
    p.add_argument("--no-viewer", action="store_true")
    p.add_argument("--auto", action="store_true", help="Receive MPPI commands via UDP")
    p.add_argument("--state-port", type=int, default=15001)
    p.add_argument("--command-port", type=int, default=15002)
    p.add_argument("--log", type=Path, help="New JSONL file for 200 Hz samples")
    args = p.parse_args()
    if sys.platform != "win32" and not args.auto:
        p.error("이 키 입력 버전은 Windows 터미널용입니다.")
    if not all(
        math.isfinite(v) for v in vars(args).values() if isinstance(v, (int, float))
    ):
        p.error("수치는 유한해야 합니다.")
    if (
        min(args.speed, args.turn_rate, args.yaw_kp, args.duration) < 0
        or min(args.print_hz, args.yaw_offset_limit) <= 0
    ):
        p.error("잘못된 속도/주기/제한")
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    robot = RobotLqr(model, data)
    z = infer_body_z_for_wheel_contact(model, get_floor_z(model, None), 0)
    set_initial_pose(model, data, z, 0, "y")
    reset_filters_and_commands(robot)
    handles = make_model_handles(
        model,
        "robot_body",
        "robot_body_joint",
        "torso_l_wheel",
        "torso_r_wheel",
        "motor_l_wheel",
        "motor_r_wheel",
    )
    signs, noise = SignConvention(), SensorNoiseConfig()
    radius = float(model.geom("l_wheel_geom").size[0])
    track = abs(float(model.body("l_wheel").pos[1] - model.body("r_wheel").pos[1]))
    rng = np.random.default_rng(0)
    bias = np.array([0.0, args.gyro_bias, 0.0])
    dt = float(model.opt.timestep)
    steps = max(1, round(0.005 / dt))
    control_dt = steps * dt
    print_steps = max(1, round(1 / (args.print_hz * dt)))
    kin = get_kinematics(model, data, handles, radius, signs)
    prev_velocity = kin["linear_vel_world"].copy()
    measurement = None
    v_cmd, w_cmd, offset = 0.0, 0.0, 0.0
    mode, quit_requested = "STOP", False
    turn_origin = None
    path_s = 0.0
    context = nullcontext(None)
    if not args.no_viewer:
        from mujoco import viewer

        context = viewer.launch_passive(model, data)
    print(
        "Terminal focus: W/up forward, S/down backward, A/left turn left, D/right turn right"
    )
    print("Space: stop command; Q/Esc: exit. Commands remain active until next key.")
    print("GROUND TRUTH + collector pseudo sensors; UKF is NOT running.")
    print(
        "s uses collector world-X axle position; path_s integrates body-forward speed."
    )
    print("Turning: v_target=0 + yaw-rate feedback, NOT exact XY position hold.")
    bridge = Bridge(args.state_port, args.command_port)
    log_path = args.log or Path("runs") / ("sim_" + str(time.time_ns()) + ".jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Sensor log:", log_path)
    log = log_path.open("x", encoding="utf8")
    ox = oy = oh = op = 0.0
    next_state = 0
    # Initial axle midpoint is odom origin; world axes assumed aligned with team convention.
    mujoco.mj_forward(model, data)
    left = model.body("l_wheel").id
    right = model.body("r_wheel").id
    origin = (data.xpos[left] + data.xpos[right]).copy() / 2
    wall, next_frame = time.perf_counter(), 0.0
    try:
        with context as gui:
            for step in count():
                if args.duration > 0 and data.time >= args.duration:
                    break
                if gui is not None and not gui.is_running():
                    break
                if step % steps == 0:
                    for k in (keys() if sys.platform == "win32" else []):
                        if k in ("q", "\x1b"):
                            quit_requested = True
                        elif args.auto:
                            continue
                        elif k == "w":
                            v_cmd, w_cmd, mode = args.speed, 0.0, "FORWARD"
                        elif k == "s":
                            v_cmd, w_cmd, mode = -args.speed, 0.0, "BACKWARD"
                        elif k == "a":
                            v_cmd, w_cmd, mode = 0.0, args.turn_rate, "TURN_LEFT"
                        elif k == "d":
                            v_cmd, w_cmd, mode = 0.0, -args.turn_rate, "TURN_RIGHT"
                        elif k == " ":
                            v_cmd, w_cmd, mode = 0.0, 0.0, "STOP"
                    if quit_requested:
                        break
                    # 시간 정렬된 정답/센서 snapshot. 원본 collector 함수 재사용.
                    mujoco.mj_forward(model, data)
                    kin = get_kinematics(model, data, handles, radius, signs)
                    measurement = make_sensor_measurements(
                        kin, prev_velocity, control_dt, bias, radius, signs, noise, rng
                    )
                    prev_velocity = kin["linear_vel_world"].copy()
                    path_s += float(kin["body_forward_vel_true_m_s"]) * control_dt
                    if mode.startswith("TURN"):
                        if turn_origin is None:
                            turn_origin = kin["body_pos"][:2].copy()
                    else:
                        turn_origin = None
                    stamp = round(float(data.time) * 1e9)
                    if args.auto:
                        v_cmd, w_cmd = bridge.receive(stamp)
                        mode = "MPPI"
                    # CAD 반대 wheel axes 기준: 동일 ctrl offset이 yaw를 만듦.
                    measured_w = yaw_rate(kin)
                    offset = float(
                        np.clip(
                            track / (2 * radius) * w_cmd
                            + args.yaw_kp * (w_cmd - measured_w),
                            -args.yaw_offset_limit,
                            args.yaw_offset_limit,
                        )
                    )
                    # Flat-floor dead reckoning. Sensor channel inputs only.
                    gz = float(measurement["gyro_z_meas_rad_s"])
                    gy = (
                        float(measurement["gyro_pitch_rate_meas_rad_s"])
                        - args.gyro_bias
                    )
                    speed = (
                        float(measurement["encoder_forward_vel_meas_m_s"]) + radius * gy
                    )
                    if step:
                        dh = gz * control_dt
                        ox += speed * control_dt * math.cos(oh + dh / 2)
                        oy += speed * control_dt * math.sin(oh + dh / 2)
                        oh += dh
                        op += gy * control_dt
                    sensors = {
                        k: float(v)
                        for k, v in measurement.items()
                        if k.endswith(
                            ("_meas_rad", "_meas_rad_s", "_meas_m_s", "_meas_m_s2")
                        )
                        and k.startswith(("gyro_", "acc_", "enc_", "encoder_"))
                    }
                    est = [ox, oy, oh, speed, gz]
                    pitch = float(kin["pitch_rad"])
                    pos = kin["axle_pos"] - origin
                    truth = [
                        float(pos[0]),
                        float(pos[1]),
                        float(kin["yaw_rad"]),
                        float(kin["body_forward_vel_true_m_s"]),
                        measured_w,
                    ]
                    state = dict(
                        x=ox,
                        y=oy,
                        yaw=oh,
                        v=speed,
                        omega=gz,
                        pitch=op,
                        roll=None,
                        mppi_state=est,
                        source="sim_encoder_gyro",
                        estimate_valid=True,
                        covariance=None,
                        pose_transform_valid=False,
                        control_ready=False,
                        base_footprint_translation=[ox, oy, 0.0],
                        sensors=sensors,
                        v_cmd=v_cmd,
                        omega_cmd=w_cmd,
                    )
                    if stamp >= next_state:
                        bridge.publish(stamp, state, abs(pitch) <= math.pi / 3)
                        next_state = (stamp // 10_000_000 + 1) * 10_000_000
                    robot.set_velocity_linear_set_point(v_cmd)
                    robot.set_yaw(offset)
                    robot.update_motor_speed()
                    log.write(
                        json.dumps(
                            dict(
                                stamp_ns=stamp,
                                frame_epoch=bridge.epoch,
                                clock="mujoco_sim",
                                sample=step // steps,
                                **state,
                                reference=dict(
                                    xy_yaw_body_v_yawrate=truth,
                                    pitch=pitch,
                                    state6=[
                                        float(kin["state_position_true_m"]),
                                        truth[3],
                                        pitch,
                                        float(kin["angular_vel"][1]),
                                        args.gyro_bias,
                                        float(kin["slip_error_true_m_s"]),
                                    ],
                                ),
                                ctrl=data.ctrl.tolist(),
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    if step % print_steps < steps:
                        print("[MPPI] x y yaw v omega", np.round(est, 5))
                        print(
                            "[ENC] L/R rad",
                            sensors["enc_l_pos_meas_rad"],
                            sensors["enc_r_pos_meas_rad"],
                        )
                        print(
                            "[GYRO] XYZ rad/s",
                            [sensors["gyro_" + axis + "_meas_rad_s"] for axis in "xyz"],
                        )
                        s = float(kin["state_position_true_m"])
                        v = float(kin["body_forward_vel_true_m_s"])
                        theta, omega = float(kin["pitch_rad"]), float(
                            kin["angular_vel"][1]
                        )
                        slip = float(kin["slip_error_true_m_s"])
                        drift = (
                            0.0
                            if turn_origin is None
                            else float(
                                np.linalg.norm(kin["body_pos"][:2] - turn_origin)
                            )
                        )
                        print(
                            f"\nt={data.time:.3f}s mode={mode} "
                            f"v_cmd={v_cmd:+.3f} w_cmd={w_cmd:+.3f}rad/s"
                        )
                        print(
                            f"[REF] [s,v,theta,omega,b_g,b_s]="
                            f"[{s:+.5f},{v:+.5f},{theta:+.5f},{omega:+.5f},"
                            f"{args.gyro_bias:+.5f},{slip:+.5f}]"
                        )
                        print(
                            "  units=[m,m/s,rad,rad/s,rad/s,m/s]; "
                            "b_g=KNOWN_INJECTED, b_s=TRUTH_DIFFERENCE; not estimates"
                        )
                        print(
                            f"[SENSOR] gyro_y={measurement['gyro_pitch_rate_meas_rad_s']:+.5f}rad/s "
                            f"enc_v={measurement['encoder_forward_vel_meas_m_s']:+.5f}m/s"
                        )
                        print(
                            "[SENSOR] accel_xyz_m_s2=",
                            [
                                round(measurement[k], 4)
                                for k in (
                                    "acc_x_meas_m_s2",
                                    "acc_y_meas_m_s2",
                                    "acc_z_meas_m_s2",
                                )
                            ],
                        )
                        print(
                            f"[POSE] xyz={np.round(kin['body_pos'],4)} "
                            f"yaw={math.degrees(kin['yaw_rad']):+.2f}deg "
                            f"yaw_rate={measured_w:+.4f}rad/s path_s={path_s:+.4f}m"
                        )
                        print(
                            f"[WHEELS] rates=({kin['wheel_vel_l_rad_s']:+.3f},"
                            f"{kin['wheel_vel_r_rad_s']:+.3f})rad/s "
                            f"ctrl={np.round(data.ctrl,3)} turn_xy_drift={drift:.4f}m",
                            flush=True,
                        )
                    if abs(float(kin["pitch_rad"])) > math.pi / 3:
                        print("[STOP] pitch exceeds 60deg")
                        break
                mujoco.mj_step(model, data)
                if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                    print("[STOP] nonfinite state")
                    break
                if data.time >= next_frame:
                    if gui:
                        gui.sync()
                    delay = wall + float(data.time) - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    next_frame = float(data.time) + 1 / 30

    finally:
        log.close()
        bridge.publish(round(float(data.time) * 1e9), dict(reason="closed"), False)
        bridge.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
