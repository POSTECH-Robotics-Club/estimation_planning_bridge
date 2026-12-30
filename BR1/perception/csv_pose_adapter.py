import argparse
import csv
import json
import math
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--csv", required=True)
p.add_argument("--hz", type=float, default=100)
a = p.parse_args()

path = Path(a.csv)
period = 1.0 / a.hz
last_stamp = 0
last_emit = 0
roll = None
last_segment = None
last_pose = None

# Unique epoch for this adapter session.
epoch = time.time_ns() // 1000000000

def emit(d):
    print(json.dumps(d, allow_nan=False), flush=True)

with path.open() as f:
    fields = next(csv.reader([f.readline()]))

    # Skip historical records.
    f.seek(0, 2)

    while True:
        pos = f.tell()
        line = f.readline()

        if not line or not line.endswith("\n"):
            f.seek(pos)

            if last_pose is not None:
                if time.time_ns() - last_stamp > 300_000_000:
                    if time.monotonic() - last_emit >= 0.1:
                        emit(dict(last_pose, valid=False))
                        last_emit = time.monotonic()

            time.sleep(0.002)
            continue

        values = next(csv.reader([line]))
        if len(values) != len(fields):
            continue

        d = dict(zip(fields, values))

        try:
            stamp = int(float(d["host_time_s"]) * 1e9)
            segment = int(float(d["segment"]))

            if segment != last_segment or stamp < last_stamp:
                epoch += 1
                roll = None
                last_segment = segment

            if stamp == last_stamp:
                continue

            last_stamp = stamp

            valid = all(
                float(d[k]) == 1
                for k in (
                    "valid_odom",
                    "imu_data_valid",
                    "left_encoder_fresh",
                    "right_encoder_fresh"
                )
            )

            ax = float(d["ax_g"])
            ay = float(d["ay_g"])
            az = float(d["az_g"])
            norm = math.sqrt(ax*ax + ay*ay + az*az)

            # Provisional gravity-based roll estimate.
            if 0.85 <= norm <= 1.15:
                measured = math.atan2(ay, az)
                roll = measured if roll is None else (
                    0.95 * roll + 0.05 * measured
                )

            age = time.time_ns() - stamp

            pose = {
                "stamp_ns": stamp,
                "frame_epoch": epoch,
                "x": float(d["x_m"]),
                "y": float(d["y_m"]),
                "yaw": float(d["yaw_rad"]),
                "pitch": math.radians(
                    float(d["corrected_pitch_deg"])
                ),
                "roll": roll if roll is not None else 0.0,
                "valid": bool(
                    valid
                    and roll is not None
                    and 0 <= age <= 300_000_000
                ),
                "clock_synchronized": False,
                "diagnostic_only": True,
                "source": "dashboard_csv"
            }

            if not all(math.isfinite(pose[k]) for k in (
                "x", "y", "yaw", "pitch", "roll"
            )):
                raise ValueError("nonfinite pose")

            last_pose = pose

            now = time.monotonic()

            if not pose["valid"] or now - last_emit >= period:
                emit(pose)
                last_emit = now

        except (ValueError, KeyError, TypeError):
            if last_pose is not None:
                emit(dict(last_pose, valid=False))
