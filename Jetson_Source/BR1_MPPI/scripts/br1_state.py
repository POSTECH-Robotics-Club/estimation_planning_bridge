"""BR1 read-only logger adapters. No serial writes or motor command topic."""

import argparse, csv, json, math, socket, time
from pathlib import Path
from log_experiment_200hz import CSV_COLUMNS
from state_mppi_bridge import Bridge

HOST = "127.0.0.1"
R = 0.05855
YAW_GAIN = 1.0134


def finite(*a):
    result = tuple(float(v) for v in a)
    if not all(math.isfinite(x) for x in result):
        raise ValueError("nonfinite sample")
    return result


def packet(x, y, yaw, v, w, pitch, source, sensors):
    x, y, yaw, v, w, pitch = finite(x, y, yaw, v, w, pitch)
    return dict(
        x=x,
        y=y,
        yaw=yaw,
        v=v,
        omega=w,
        pitch=pitch,
        roll=None,
        mppi_state=[x, y, yaw, v, w],
        sensors=sensors,
        source=source,
        base_footprint_translation=[x, y, 0.0],
        pose_transform_valid=False,
        control_ready=False,
        covariance=None,
    )


class Raw:
    """BR1 plan_drive.Drive.odo signs and midpoint integration, SI units."""

    def __init__(self):
        self.last = None
        self.x = self.y = self.yaw = 0.0
        self.clock = 0

    def step(self, d):
        if (
            int(d["control_state"]) != 3
            or any(
                int(d[k]) != 1
                for k in (
                    "state_valid",
                    "imu_data_valid",
                    "left_encoder_fresh",
                    "right_encoder_fresh",
                )
            )
            or any(
                int(d[k])
                for k in (
                    "airborne_detected",
                    "left_axis_error",
                    "right_axis_error",
                    "stop_reason",
                )
            )
        ):
            raise ValueError("inactive/invalid hardware")
        u = int(d["frame_time_us"])
        if not 0 <= u < 2**32:
            raise ValueError("clock range")
        q, p, pitch = finite(
            d["inner_q_w_rad"], d["inner_psi_rad"], d["corrected_pitch_deg"]
        )
        keys = [
            "left_wheel_rate_rad_s",
            "right_wheel_rate_rad_s",
            "gx_dps",
            "gy_dps",
            "gz_dps",
            "ax_g",
            "ay_g",
            "az_g",
            "command_tau_left_nm",
            "command_tau_right_nm",
        ]
        sensor = dict(zip(keys, finite(*(d[k] for k in keys))))
        if self.last is None:
            self.clock = u
            self.last = u, q, p
            return
        t, q0, p0 = self.last
        dt = (u - t) % 2**32
        if dt == 0:
            raise ValueError("duplicate frame")
        if dt > 50000:
            raise ValueError("frame gap or restart")
        ds = -(q - q0) * R
        da = -math.remainder(p - p0, 2 * math.pi) * YAW_GAIN
        if abs(ds) > 0.05 or abs(da) > 0.5:
            raise ValueError("odometry jump")
        h = self.yaw + da / 2
        self.x += ds * math.cos(h)
        self.y += ds * math.sin(h)
        self.yaw += da
        self.clock += dt
        self.last = u, q, p
        return self.clock * 1000, packet(
            self.x,
            self.y,
            self.yaw,
            ds * 1e6 / dt,
            da * 1e6 / dt,
            math.radians(pitch),
            "br1_wheel_heading",
            sensor,
        )


def posterior(r):
    # long_core.reference: +yaw clockwise, +y right. slope_core.Path: forward = -filter v.
    t, x, y, psi, v, w, pitch = finite(
        *(r[k] for k in ("t_us", "px", "py", "x7", "u_v", "x8", "u_p"))
    )
    if t < 0:
        raise ValueError("bad posterior timestamp")
    return round(t * 1000), packet(
        -x, y, -psi, -v * 0.01, -w, -math.radians(pitch), "br1_posterior", {}
    )


def npz_rows(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        data = {
            k: z["o_" + k]
            for k in ("t_us", "px", "py", "x7", "u_v", "x8", "u_p", "seg")
        }
        if len({a.shape for a in data.values()}) != 1 or data["px"].ndim != 1:
            raise ValueError("unequal NPZ arrays")
        for vals in zip(*data.values()):
            yield dict(zip(data, vals))


def samples(a):
    if a.serial:
        import serial
        from log_experiment_200hz import extract, row, DEFAULT_BAUD

        buf = bytearray()
        with serial.Serial(
            a.serial, DEFAULT_BAUD, timeout=0.01, exclusive=True
        ) as port:
            deadline = time.monotonic() + 0.10
            while True:
                buf.extend(port.read(max(1, min(port.in_waiting, 8192))))
                for pkt in extract(buf):
                    deadline = time.monotonic() + 0.10
                    yield dict(zip(CSV_COLUMNS, row(pkt, time.time())))
                if time.monotonic() > deadline:
                    deadline = time.monotonic() + 0.10
                    yield None
    elif a.csv:
        with open(a.csv, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if "frame_time_us" not in (reader.fieldnames or []):
                raise ValueError(
                    "BR25 v4 raw200 CSV required; legacy BR25T/X incompatible"
                )
            yield from reader
    elif a.npz:
        yield from npz_rows(a.npz)
    else:
        names = CSV_COLUMNS
        if a.header:
            with open(a.header, encoding="utf-8-sig", newline="") as f:
                names = next(csv.reader(f))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind((HOST, a.raw_port or a.ukf_port))
            s.settimeout(0.10)
            while True:
                try:
                    data = json.loads(s.recv(65535))
                    if (
                        a.raw_port
                        and isinstance(data, list)
                        and len(data) == len(names)
                    ):
                        yield dict(zip(names, data))
                    elif a.ukf_port and isinstance(data, dict):
                        yield data
                    else:
                        yield None
                except (socket.timeout, ValueError, RecursionError):
                    yield None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    for k, typ in [("csv", Path), ("npz", Path), ("raw-port", int), ("ukf-port", int)]:
        group.add_argument("--" + k, type=typ)
    group.add_argument(
        "--serial", help="Read-only BR25 V4, exclusive; do not share the serial port"
    )
    p.add_argument("--header", type=Path)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--log", type=Path, required=True)
    a = p.parse_args()
    replay = bool(a.csv or a.npz)
    ukf = bool(a.npz or a.ukf_port)
    clock = "br1_replay_us_to_ns" if replay else "br1_mcu_unwrapped"
    raw = Raw()
    b = Bridge()
    epoch_seg = None
    last = last_print = last_pub = None
    valid = False
    invalid_sent = False
    a.log.parent.mkdir(parents=True, exist_ok=True)
    with a.log.open("x", encoding="utf8") as out:

        def emit(ns, data, ok):
            data.update(clock=clock, replay=replay, control_ready=False)
            msg = b.publish(ns, data, ok)
            out.write(json.dumps(msg, allow_nan=False) + "\n")
            if not ok or b.seq % 100 == 0:
                out.flush()

        try:
            for d in samples(a):
                try:
                    if d is None:
                        raise ValueError("input timeout/format")
                    if ukf:
                        if not replay and d.get("active") is not True:
                            raise ValueError("inactive posterior")
                        seg = int(d["seg"])
                        if epoch_seg != seg:
                            epoch_seg = seg
                            last = last_pub = last_print = None
                            b.reset()
                        sample = posterior(d)
                    else:
                        sample = raw.step(d)
                    if sample is None:
                        continue
                    ns, data = sample
                    if last is not None and (ns <= last or ns - last > 100_000_000):
                        raise ValueError("posterior gap/order")
                    if replay and not a.fast and last is not None:
                        time.sleep((ns - last) / 1e9)
                    last = ns
                    if last_pub is not None and ns // 10000000 == last_pub // 10000000:
                        continue
                    last_pub = ns
                    if ukf:
                        data["segment"] = seg
                        data["estimator_arm"] = d.get("arm", "unspecified")
                    data["estimate_valid"] = True
                    data["clock_synchronized"] = False
                    v, w = b.receive(ns) if not replay else (0.0, 0.0)
                    scale = max(1.0, (abs(v) / 0.06 + abs(w) / 0.45) / 0.95)
                    data["command_preview"] = (
                        [v / scale, w / scale] if not replay else None
                    )
                    emit(ns, data, True)
                    valid = True
                    invalid_sent = False
                    if last_print is None or ns - last_print >= 200000000:
                        print(
                            data["source"],
                            [round(x, 5) for x in data["mppi_state"]],
                            "pitch",
                            round(data["pitch"], 5),
                            data["sensors"],
                            "preview",
                            data["command_preview"],
                            flush=True,
                        )
                        last_print = ns
                except (KeyError, ValueError, TypeError, OverflowError) as e:
                    if valid or not invalid_sent:
                        emit(last or 0, dict(reason=str(e)), False)
                        invalid_sent = True
                        print("INVALID", e, flush=True)
                        b.reset()
                    raw = Raw()
                    valid = False
                    last = last_pub = last_print = None
        finally:
            emit(last or 0, dict(reason="closed"), False)
            b.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
