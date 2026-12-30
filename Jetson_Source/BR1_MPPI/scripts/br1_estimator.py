"""BR25 v4 wheel/IMU estimator. No hardware access, ROS or motor commands."""
import math
import secrets

RADIUS_M = 0.05855
YAW_GAIN = 1.0134
U32 = 2**32
MAX_GAP_US = 50_000
MAX_AGE_NS = 120_000_000
ROLL_HOLD_US = 250_000


def finite(value):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("nonfinite")
    return v


def safe_number(value):
    try:
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


class Estimator:
    """Team signs: +x forward, +y left; q_w and psi inverted as in Raw.
    Roll is a provisional low-pass gravity estimate (not an EKF/UKF).
    Invalid wheel intervals create a new odom epoch instead of integrating lost motion.
    """
    def __init__(self, radius=RADIUS_M, yaw_gain=YAW_GAIN, roll_zero_deg=0.0):
        if not (0 < radius < 1 and 0 < yaw_gain < 10 and math.isfinite(roll_zero_deg)):
            raise ValueError("bad calibration")
        self.radius = radius
        self.yaw_gain = yaw_gain
        self.roll_zero = math.radians(roll_zero_deg)
        self.epoch = secrets.randbits(31)
        self.sequence = 0
        self.reason = "waiting for STM32"
        self.last = None
        self.x = self.y = self.yaw = 0.0
        self.roll = self.roll_at = None
        self.mcu_us = None
        self.offset = None
        self.last_stamp = None
        self.last_good = None
        self.segment = 0

    def invalidate(self, reason):
        if self.last is not None:
            self.epoch = (self.epoch + 1) % U32
            self.segment += 1
        self.last = None
        self.mcu_us = self.offset = self.last_stamp = None
        self.x = self.y = self.yaw = 0.0
        self.roll = self.roll_at = None
        self.last_good = None
        self.reason = reason

    def packet(self, stamp_ns, *, odom_valid=False, pose_valid=False, reason=None,
               pitch=None, v=None, omega=None, d=None):
        self.sequence += 1
        p = dict(schema_version=1, sequence=self.sequence,
                 frame_epoch=self.epoch, segment=self.segment,
                 frame_id="odom", stamp_ns=int(stamp_ns), clock="host_receive_estimate",
                 clock_synchronized=False, diagnostic_only=True, replay=False,
                 source="br1_wheel_heading", valid=bool(pose_valid),
                 estimate_valid=bool(odom_valid), pose_transform_valid=bool(pose_valid),
                 control_ready=False, reason=reason or self.reason,
                 x=self.x if odom_valid else None, y=self.y if odom_valid else None,
                 yaw=self.yaw if odom_valid else None, roll=self.roll if pose_valid else None,
                 pitch=pitch, v=v if odom_valid else None, omega=omega if odom_valid else None,
                 mcu_stamp_ns=self.mcu_us*1000 if self.mcu_us is not None else None,
                 covariance=None)
        if odom_valid:
            p["mppi_state"] = [self.x, self.y, self.yaw, v, omega]
            p["base_footprint_translation"] = [self.x, self.y, 0.0]
        else:
            p["mppi_state"] = None
        if d is not None:
            p["sensor_health"] = {k:safe_number(d.get(k)) for k in (
                "control_state","stop_reason","state_valid","imu_data_valid",
                "left_encoder_fresh","right_encoder_fresh","airborne_detected",
                "odrive_status","left_axis_error","right_axis_error")}
        return p

    def feed(self, d, recv_ns, arrival_ns=None):
        pitch = None
        arrival_ns = recv_ns if arrival_ns is None else arrival_ns
        try:
            if d["wire_version"] != 4:
                raise ValueError("BR25 v4 required")
            if d["imu_data_valid"] == 1:
                pitch = math.radians(finite(d["corrected_pitch_deg"]))
            if d["control_state"] != 3:
                raise ValueError("waiting for active balancing (ctrl=3)")
            for k in ("state_valid","imu_data_valid","left_encoder_fresh","right_encoder_fresh"):
                if d[k] != 1:
                    raise ValueError(k+" invalid")
            for k in ("airborne_detected","left_axis_error","right_axis_error","stop_reason"):
                if d[k] != 0:
                    raise ValueError(k+" nonzero")
            if d["odrive_status"] != 8 or d["imu_init_stage"] != 4:
                raise ValueError("ODrive/IMU not ready")
            u = int(d["frame_time_us"])
            seq = int(d["sequence"])
            if not (0 <= u < U32 and 0 <= seq < U32):
                raise ValueError("MCU counter range")
            q, psi = finite(d["inner_q_w_rad"]), finite(d["inner_psi_rad"])
            ax, ay, az = (finite(d[k]) for k in ("ax_g","ay_g","az_g"))
            if self.last is None:
                self.last = (u, seq, q, psi)
                self.mcu_us = u
                self.offset = recv_ns - u*1000
                self.last_stamp = recv_ns
                self._update_roll(ax,ay,az,0)
                self.reason = "initializing odometry"
                return self.packet(recv_ns, pitch=pitch, d=d)
            t, n, q0, psi0 = self.last
            du, dn = (u-t)%U32, (seq-n)%U32
            if du == 0 and dn == 0:
                return None  # duplicate is not a new observation or heartbeat
            if not (0 < du <= MAX_GAP_US and 0 < dn < U32//2):
                raise ValueError("MCU gap/order/restart")
            ds = -(q-q0)*self.radius
            da = -math.remainder(psi-psi0,2*math.pi)*self.yaw_gain
            if abs(ds) > .05 or abs(da) > .5:
                raise ValueError("odometry jump")
            mcu = self.mcu_us + du
            # Lower-envelope receive clock; permit slow drift but never stamp after arrival.
            offset = min(recv_ns-mcu*1000, self.offset+du)
            stamp = mcu*1000+offset
            if arrival_ns-stamp > MAX_AGE_NS:
                raise ValueError("telemetry backlog")
            if stamp <= self.last_stamp:
                # USB batch receipt jitter can overlap the prior estimate. Keep true
                # MCU spacing where possible, never place a sample after its arrival.
                stamp = min(arrival_ns, self.last_stamp + du*1000)
                if stamp <= self.last_stamp:
                    raise ValueError("timestamp discontinuity")
                offset = stamp-mcu*1000
            h = self.yaw + da/2
            self.x += ds*math.cos(h)
            self.y += ds*math.sin(h)
            self.yaw = math.remainder(self.yaw+da,2*math.pi)
            self.last = (u,seq,q,psi)
            self.mcu_us,self.offset,self.last_stamp = mcu,offset,stamp
            self._update_roll(ax,ay,az,du)
            roll_ok = self.roll_at is not None and mcu-self.roll_at <= ROLL_HOLD_US
            self.reason = "OK" if roll_ok else "gravity roll unavailable"
            v, omega = ds*1e6/du, da*1e6/du
            result = self.packet(stamp, odom_valid=True, pose_valid=roll_ok,
                                 pitch=pitch,v=v,omega=omega,d=d)
            self.last_good = result
            return result
        except (ValueError, TypeError, KeyError, OverflowError) as e:
            self.invalidate(str(e))
            return self.packet(recv_ns,pitch=pitch,d=d)

    def _update_roll(self, ax, ay, az, dt_us):
        norm = math.sqrt(ax*ax+ay*ay+az*az)
        # During large acceleration, gravity cannot be reliably isolated.
        if .85 <= norm <= 1.15 and math.hypot(ay,az) > .25 and az > 0:
            measured = math.atan2(ay,az)-self.roll_zero
            alpha = 1-math.exp(-dt_us/1e6/.10)
            self.roll = measured if self.roll is None else self.roll+alpha*(measured-self.roll)
            self.roll_at = self.mcu_us


def batch_stamps(rows, now_ns):
    """Reconstruct spacing inside USB batches from the newest MCU timestamp.
    The absolute time remains a host-receive approximation."""
    if not rows:
        return []
    newest = int(rows[-1]["frame_time_us"]) if rows[-1]["wire_version"] == 4 else 0
    result = []
    for d in rows:
        delta = (newest-int(d["frame_time_us"]))%U32 if d["wire_version"] == 4 else 0
        result.append(now_ns - delta*1000 if delta <= 1_000_000 else now_ns)
    return result
