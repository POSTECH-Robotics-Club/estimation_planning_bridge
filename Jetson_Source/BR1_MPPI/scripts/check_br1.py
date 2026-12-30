"""PC-only regression tests and repeatable 200 Hz synthetic bridge fixture."""

import csv, math, json, subprocess, sys, tempfile, socket, time, struct
from pathlib import Path
import numpy as np
import log_experiment_200hz as fmt
from br1_state import Raw, posterior, R, YAW_GAIN
from state_mppi_bridge import Bridge


def row(i):
    d = dict.fromkeys(fmt.CSV_COLUMNS, 0)
    d.update(
        control_state=3,
        state_valid=1,
        imu_data_valid=1,
        left_encoder_fresh=1,
        right_encoder_fresh=1,
        frame_time_us=(2**32 - 100000 + i * 5000) % 2**32,
        inner_q_w_rad=-0.03 * 0.005 * i / R,
        inner_psi_rad=-0.2 * 0.005 * i / YAW_GAIN,
        wire_version=4,
        az_g=1,
        sequence=i,
        left_wheel_rate_rad_s=-0.03 / R,
        right_wheel_rate_rad_s=-0.03 / R,
        gz_dps=-math.degrees(0.2),
    )
    return d


def check():
    raw = Raw()
    for i in range(201):
        s = raw.step(row(i))
    ns, m = s
    assert ns == (2**32 + 900000) * 1000
    np.testing.assert_allclose(
        m["mppi_state"],
        [0.15 * math.sin(0.2), 0.15 * (1 - math.cos(0.2)), 0.2, 0.03, 0.2],
        atol=1e-7,
    )
    for bad in [
        dict(state_valid=0),
        dict(inner_q_w_rad=float("nan")),
        dict(control_state=0),
        dict(left_encoder_fresh=0),
    ]:
        try:
            raw.step(dict(row(202), **bad))
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    pre = fmt.V4_PREFIX.pack(
        b"BR25",
        4,
        fmt.HEADER_SIZE + 2,
        *([0] * 9),
        3,
        0,
        0,
        33,
        0,
        0,
        0,
        0,
        *([0] * 4),
        *([0.0] * 29),
        0,
        0
    )
    ext = list(fmt.EXTENSION.unpack(bytes(fmt.EXTENSION.size)))
    ext[fmt.EXT_FLAGS_INDEX] = 0x62
    ext[-1] = 5000
    data = pre + fmt.EXTENSION.pack(*ext)
    frame = data + struct.pack("<H", fmt.crc16_ccitt(data))
    buf = bytearray(frame[:-2] + b"xx" + frame[:90])
    assert not list(fmt.extract(buf))
    buf.extend(frame[90:])
    (pkt,) = fmt.extract(buf)
    d = dict(zip(fmt.CSV_COLUMNS, fmt.row(pkt, 0)))
    assert d["frame_time_us"] == 5000
    Raw().step(d)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        with (root / "fixture.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fmt.CSV_COLUMNS)
            w.writeheader()
            w.writerows(row(i) for i in range(201))
        np.savez(
            root / "fixture.npz",
            o_px=[0, -0.1],
            o_py=[0, 0.01],
            o_x7=[0, -0.1],
            o_x8=[-0.1, -0.1],
            o_u_p=[0, -1],
            o_u_v=[-3, -3],
            o_t_us=[10000, 20000],
            o_seg=[1, 1],
        )
        for ext in ("csv", "npz"):
            out = root / (ext + ".jsonl")
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("br1_state.py")),
                    "--" + ext,
                    str(root / ("fixture." + ext)),
                    "--fast",
                    "--log",
                    str(out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            a = [json.loads(l) for l in out.read_text().splitlines()]
            assert not a[-1]["valid"] and all(
                r["valid"] and r["replay"] for r in a[:-1]
            )
            if ext == "npz":
                np.testing.assert_allclose(
                    a[-2]["mppi_state"], [0.1, 0.01, 0.1, 0.03, 0.1]
                )
            else:
                assert len(a) in (101, 102)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as c:
        c.bind(("127.0.0.1", 0))
        c.settimeout(1)
        b = Bridge(c.getsockname()[1], 0)
        b.publish(100, dict(x=1))
        state = json.loads(c.recv(4096))
        cmd = dict(
            schema_version=1,
            frame_epoch=state["frame_epoch"],
            stamp_ns=100,
            sequence=0,
            v_cmd=0.1,
            omega_cmd=-0.6,
        )
        for k, v in [
            ("sequence", -1),
            ("frame_epoch", -1),
            ("stamp_ns", 105),
            ("v_cmd", float("nan")),
            ("clock", "wrong"),
        ]:
            c.sendto(json.dumps(dict(cmd, **{k: v})).encode(), b.sock.getsockname())
            time.sleep(0.005)
            assert b.receive(100) == (0.0, 0.0)
        c.sendto(json.dumps(cmd).encode(), b.sock.getsockname())
        time.sleep(0.005)
        assert b.receive(100) == (0.06, -0.45) and b.receive(300000101) == (0.0, 0.0)
        b.close()
    print("PASS V4 CRC, wrap, invalid flags, CSV/NPZ replay, UDP commands and timeout")


if __name__ == "__main__":
    check()
