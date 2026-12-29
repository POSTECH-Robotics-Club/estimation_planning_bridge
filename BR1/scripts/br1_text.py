#!/usr/bin/env python3
"""BR1 터미널 측정기. 주행 명령을 보내지 않습니다.
python3 scripts/br1_text.py
python3 scripts/br1_text.py --dashboard
python3 scripts/br1_text.py --once --all
"""
import argparse
import csv
import math
import sys
import time
from contextlib import closing, nullcontext
from pathlib import Path

from br1_state import Raw, samples

RUNS = Path(__file__).resolve().parents[1] / "runs"
STATES = {0: "ODrive 대기", 1: "활성화 대기", 2: "영점 보정",
          3: "밸런싱", 4: "기울기 제한", 5: "IMU 대기"}
MASK = {0: "-", 1: "W", 2: "S", 4: "A", 8: "D"}
ODOM = ("x_m", "y_m", "yaw_rad", "v_m_s", "omega_rad_s")


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def last_complete(path):
    """Only read the end of a live CSV. Skip a partially flushed final row."""
    with path.open("rb") as f:
        header = f.readline()
        start = f.tell()
        f.seek(0, 2)
        f.seek(max(start, f.tell() - 65536))
        tail = f.read().split(b'\n')[:-1]
    fields = next(csv.reader([header.decode('utf-8-sig')]), [])
    if not {'host_time_s', 'valid_odom', 'control_state'}.issubset(fields):
        return None
    for line in reversed(tail):
        values = next(csv.reader([line.decode()]), [])
        if len(values) == len(fields):
            return dict(zip(fields, values))
    return None


def from_dashboard(args):
    path = None
    next_scan = 0
    while True:
        if time.monotonic() >= next_scan:
            path = max(RUNS.glob("wasd_*.csv"), key=lambda p: p.stat().st_mtime_ns, default=None)
            next_scan = time.monotonic() + 1
        try:
            d = last_complete(path) if path else None
        except FileNotFoundError:
            d = None
        stamp = number(d.get("host_time_s")) if d else None
        age = time.time() - stamp if stamp else math.inf
        if 0 <= age <= 1.5:
            yield d, f"CSV {path.name} · 기록 지연 {age:.2f}s"
        else:
            yield None, "대시보드의 새 CSV 기록 대기 (1.5초 초과 또는 파일 없음)"
        time.sleep(min(args.interval, .2))


def from_robot(args):
    ctx = nullcontext(None)
    if not args.no_camera:
        try:
            from br1_dashboard import camera
            ctx = camera()
        except ImportError:
            print("카메라 모듈 없음 · STM32만 표시합니다.", file=sys.stderr)
    raw = Raw()
    start = time.monotonic()
    count = segment = 0
    active = False
    rate = None
    with closing(samples(args)) as source, ctx as camera_data:
        for d in source:
            if d is None:
                raw = Raw()
                active = False
                rate = None
                start = time.monotonic()
                count = 0
                yield None, "STM32 수신 대기 · 최근 100ms 동안 유효한 패킷 없음"
                continue
            if d["wire_version"] != 4:
                raise SystemExit("BR25 v4 펌웨어가 필요합니다.")
            count += 1
            now = time.monotonic()
            if now - start >= 1:
                rate = count / (now - start)
                count, start = 0, now
            try:
                result = raw.step(d)
            except (ValueError, OverflowError):
                result = None
                raw = Raw()
            if result and not active:
                segment += 1
            active = result is not None
            d.update(valid_odom=int(active), segment=segment,
                     depth_m=camera_data.meters() if camera_data else None,
                     rx_hz=rate, tx_key="-",
                     rx_key=MASK.get(d["received_key_mask"], "?"),
                     applied_key=MASK.get(d["control_key_mask"], "?"))
            if active:
                d.update(zip(ODOM, result[1]["mppi_state"]))
            yield d, args.serial


def render(d, source, args):
    title = time.strftime("%H:%M:%S") + "  BR1 측정 전용 | " + source
    if not d:
        return title
    def val(k, digits=4, gate=None):
        n = number(d.get(k))
        if n is None or (gate and number(d.get(gate)) != 1):
            return "—"
        return f"{n:.{digits}f}"

    def pair(pattern, gate=None):
        return " / ".join(val(pattern.format(s), 4, gate.format(s) if gate else None)
                          for s in ("left", "right"))

    def axes(prefix, unit):
        return "  ".join(val(prefix + axis + unit, 4, "imu_data_valid") for axis in "xyz")

    c = number(d.get("control_state"))
    od = "READY" if number(d.get("odrive_status")) == 8 else val("odrive_status", 0)
    hz = "" if args.dashboard else f"  수신 {val('rx_hz', 1)} Hz"
    summary = [
        title + hz,
        f"상태 {STATES.get(c, '?')}  ODrive {od}  정지 코드 {val('stop_reason',0)}  "
        f"축 오류 L/R {val('left_axis_error',0)}/{val('right_axis_error',0)}",
        f"구간 {d['segment']}  위치 유효 {d['valid_odom']}  "
        f"송신 {d.get('tx_key','-')}  수신 {d.get('rx_key','-')}  적용 {d.get('applied_key','-')}",
        "  ".join(f"{k}={val(k, 4, 'valid_odom')}" for k in ODOM[:3]),
        "  ".join(f"{k}={val(k, 4, 'valid_odom')}" for k in ODOM[3:]),
        f"Pitch {val('corrected_pitch_deg',3,'imu_data_valid')} °  "
        f"Pitch rate {val('corrected_pitch_rate_dps',3,'imu_data_valid')} °/s  "
        f"중앙 Depth {val('depth_m',3)} m",
        f"가속도 XYZ [g]      {axes('a','_g')}",
        f"자이로 XYZ [°/s]    {axes('g','_dps')}",
        f"엔코더 L/R [rad]    {pair('{}_encoder_raw_rad','{}_encoder_fresh')}",
        f"각속도 L/R [rad/s]  {pair('{}_wheel_rate_rad_s','{}_encoder_fresh')}",
        f"토크 명령 L/R [Nm]  {pair('command_tau_{}_nm')}",
        f"토크 추정 L/R [Nm]  {pair('odrive_{}_torque_estimate_nm','{}_torque_feedback_fresh')}",
    ]
    if args.full:
        summary.append("----- 전체 원시값 (유효성 플래그와 함께 확인) -----")
        summary.extend(f"{k:34} = {v}" for k, v in d.items())
    return "\n".join(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--serial", default="/dev/ttyACM0")
    ap.add_argument("--dashboard", action="store_true", help="최근 대시보드 CSV만 읽기")
    ap.add_argument("--no-camera", action="store_true", help="단독 실행 시 카메라 사용 안 함")
    ap.add_argument("--once", action="store_true", help="현재 값 한 번 출력 후 종료")
    ap.add_argument("--all", action="store_true", dest="full", help="원시 항목도 모두 표시")
    ap.add_argument("--lines", action="store_true", help="이전 출력을 지우지 않고 이어 쓰기")
    ap.add_argument("--interval", type=float, default=.5, help="표시 간격(초), 기본 0.5")
    args = ap.parse_args()
    if not math.isfinite(args.interval) or args.interval < .1:
        ap.error("--interval은 0.1초 이상으로 지정하세요.")
    live = sys.stdout.isatty() and not (args.lines or args.once or args.full)
    source = from_dashboard(args) if args.dashboard else from_robot(args)
    start = time.monotonic()
    next_show = 0
    prev = None
    with closing(source):
        for d, label in source:
            now = time.monotonic()
            if args.once:
                if not d:
                    if now-start > 5:
                        raise SystemExit(label)
                    continue
                if not args.dashboard and now-start < 5 and (d.get("rx_hz") is None or
                    (not args.no_camera and d['depth_m'] is None and now-start < 3)):
                    continue
            if now < next_show and prev == bool(d):
                continue
            print(("\033[H\033[2J" if live else "") + render(d, label, args), flush=True)
            if args.once:
                return
            prev = bool(d)
            next_show = now + args.interval


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n측정 종료")
    except OSError as exc:
        sys.exit(f"입출력 오류: {exc}\n대시보드가 실행 중이면 --dashboard 옵션을 사용하세요.")
    except ModuleNotFoundError as exc:
        sys.exit(f"필요한 모듈을 확인하세요. {exc}")
