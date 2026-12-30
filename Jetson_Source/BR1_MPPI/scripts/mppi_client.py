"""Read state. Optional constant commands (sim) or non-actuating previews (BR1)."""

import argparse, json, math, socket


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v", type=float, default=0.0)
    p.add_argument("--omega", type=float, default=0.0)
    p.add_argument("--state-port", type=int, default=15001)
    p.add_argument("--command-port", type=int, default=15002)
    p.add_argument("--monitor", action="store_true")
    a = p.parse_args()
    if not all(math.isfinite(v) for v in (a.v, a.omega)):
        p.error("finite commands required")
    epoch = None
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", a.state_port))
        s.settimeout(0.3)
        while True:
            try:
                m = json.loads(s.recv(65535))
                if m["schema_version"] != 1 or m["frame_id"] != "odom":
                    continue
                if not m["valid"]:
                    print("INVALID", m.get("reason", "end"), flush=True)
                    continue
                if epoch != m["frame_epoch"]:
                    epoch = m["frame_epoch"]
                    last = -1
                    next_cmd = 0
                stamp = m["stamp_ns"]
                if m["sequence"] <= last or stamp < next_cmd:
                    continue
                x = m["mppi_state"]
                if len(x) != 5 or not all(math.isfinite(v) for v in x):
                    continue
                last = m["sequence"]
                next_cmd = (stamp // 50000000 + 1) * 50000000
                # Replace this constant pair with planner output after checking perception.
                v, w = a.v, a.omega
                send = (
                    not a.monitor
                    and not m.get("replay", False)
                    and m["clock"] in ("mujoco_sim", "br1_mcu_unwrapped")
                )
                if send:
                    cmd = dict(
                        schema_version=1,
                        frame_epoch=epoch,
                        sequence=stamp,
                        stamp_ns=stamp,
                        clock=m["clock"],
                        v_cmd=v,
                        omega_cmd=w,
                    )
                    s.sendto(json.dumps(cmd).encode(), ("127.0.0.1", a.command_port))
                print(
                    m["source"],
                    x,
                    (
                        ("SIM" if m["clock"] == "mujoco_sim" else "PREVIEW")
                        if send
                        else "MONITOR"
                    ),
                    flush=True,
                )
            except socket.timeout:
                continue
            except (
                KeyError,
                TypeError,
                ValueError,
                OverflowError,
                RecursionError,
                ConnectionResetError,
            ):
                continue


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
