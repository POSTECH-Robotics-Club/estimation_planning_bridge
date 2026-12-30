"""BR1 read-only raw CSV recorder and local diagnostic publisher. Never sends commands."""
import argparse
import csv
import math
import time
from pathlib import Path
from contextlib import closing
from br1_state import samples
from log_experiment_200hz import CSV_COLUMNS
from state_mppi_bridge import Bridge


def summary(d):
    def wheel(side):
        if d[side + "_encoder_fresh"] != 1 or d[side + "_wheel_rate_rad_s"] is None:
            return "STALE"
        return f'{d[side + "_wheel_rate_rad_s"]:.3f}'

    pitch = f'{d["corrected_pitch_deg"]:.2f}deg' if d["imu_data_valid"] == 1 and d["corrected_pitch_deg"] is not None else "NO_IMU"
    return (f'DIAG pitch={pitch} enc_rad_s={wheel("left")}/{wheel("right")} '
            f'ctrl={d["control_state"]} state={d["state_valid"]} stop={d["stop_reason"]} '
            f'axis={d["left_axis_error"]}/{d["right_axis_error"]} '
            f'odrive={d["odrive_status"]} startup={d["startup_failure_reason"]} '
            f'node={d["startup_failure_node"]} attempts={d["odrive_init_attempts"]}')


def record(stream, duration, path):
    count = 0
    start = time.monotonic()
    next_print = start
    previous = None
    with path.open("x", newline="") as out, closing(Bridge()) as bridge:
        writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        print("CSV", path.resolve(), flush=True)

        def send(reason, raw):
            bridge.publish(time.monotonic_ns(), dict(
                reason=reason, source="br1_diag", clock="host_monotonic",
                raw=raw, estimate_valid=False, control_ready=False,
                pose_transform_valid=False, replay=False), valid=False)
            print(reason, flush=True)

        try:
            for d in stream:
                now = time.monotonic()
                if d is not None:
                    writer.writerow(d)
                    count += 1
                status = "timeout" if d is None else "data"
                if now >= next_print or status != previous:
                    out.flush()
                    raw = {} if d is None else {
                        k: v if math.isfinite(v) else None for k, v in d.items()
                    }
                    send(summary(raw) if raw.get("wire_version") == 4 else
                         ("DIAG input timeout" if not raw else "DIAG unsupported version"), raw)
                    next_print = now + 0.5
                    previous = status
                if duration and now - start >= duration:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            send("DIAG closed", {})
            print(f"frames={count} mean={count/max(0.001,time.monotonic()-start):.2f} Hz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial", default="/dev/ttyACM0")
    p.add_argument("--duration", type=float, default=10, help="seconds, 0 until Ctrl+C")
    a = p.parse_args()
    if not math.isfinite(a.duration) or a.duration < 0:
        p.error("Use a nonnegative duration")
    directory = Path(__file__).resolve().parents[1] / "runs"
    directory.mkdir(exist_ok=True)
    with closing(samples(a)) as stream:
        record(stream, a.duration, directory / f"diag_{time.time_ns()}.csv")
