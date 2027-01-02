"""BR1 Jetson control via SSH localhost tunnel. Requires the existing BR1 scripts.
No automatic B1 activation. Only arm on clear flat ground with an operator at B1.
"""

import argparse, csv, json, math, secrets, signal, threading, time
from contextlib import closing
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from log_experiment_200hz import CSV_COLUMNS, DEFAULT_BAUD, extract, row
from br1_state import Raw
from state_mppi_bridge import Bridge


# The camera runs outside the drive loop. It never grants or removes drive permission.
import sys
import statistics
import subprocess
from contextlib import contextmanager

DEPTH_MAX_AGE = 0.40


def center_depth(frame):
    """Optical-axis depth (m), median of the central 7 x 7 pixels."""
    x, y = frame.get_width() // 2, frame.get_height() // 2
    good = []
    for v in range(y - 3, y + 4):
        for u in range(x - 3, x + 4):
            z = frame.get_distance(u, v)
            if math.isfinite(z) and z > 0:
                good.append(z)
    return round(statistics.median(good), 4) if len(good) >= 25 else None


def camera_worker(check=False):
    try:
        import pyrealsense2 as rs
    except ImportError as err:
        print("RealSense Python 모듈을 불러올 수 없습니다.", err, file=sys.stderr)
        return 1
    pipe = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
    started = False
    try:
        profile = pipe.start(config)
        started = True
        print("Depth camera:", profile.get_device().get_info(rs.camera_info.name),
              file=sys.stderr, flush=True)
        count = valid = 0
        while True:
            frame = pipe.wait_for_frames(2000).get_depth_frame()
            stamp = time.monotonic()
            z = center_depth(frame) if frame else None
            if check:
                count += 1
                valid += int(z is not None)
                if count % 5 == 0:
                    print("중앙 깊이", f"{z:.3f} m" if z is not None else "미측정", flush=True)
                if count >= 45:
                    return 0 if valid else 2
            else:
                print(json.dumps([stamp, z]), flush=True)
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
    except Exception as exc:
        print("RealSense 수신 오류:", exc, file=sys.stderr, flush=True)
        return 1
    finally:
        if started:
            pipe.stop()


class Depth:
    latest = (0.0, None)

    def meters(self):
        stamp, z = self.latest
        return z if 0 <= time.monotonic() - stamp <= DEPTH_MAX_AGE else None

    def read(self, stream):
        try:
            for line in stream:
                stamp, z = json.loads(line)
                self.latest = (stamp, z)
        finally:
            self.latest = (0.0, None)


@contextmanager
def camera():
    depth = Depth()
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--camera-worker"],
                            stdout=subprocess.PIPE, text=True, start_new_session=True)
    reader = threading.Thread(target=depth.read, args=(proc.stdout,), daemon=True)
    reader.start()
    try:
        yield depth
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        reader.join(timeout=0.25)
        proc.stdout.close()


# BR1_q40_slope_hold/Tools/wasd_control.py protocol and test vectors
SYNC_BYTE = 0xA5
KEY_BITS = {"w": 0x01, "s": 0x02, "a": 0x04, "d": 0x08}
VALID_MASK = 0x0F
DEFAULT_BAUD = 921_600
DEFAULT_RATE_HZ = 100


def crc8_update(crc: int, value: int) -> int:
    crc ^= value
    for _ in range(8):
        crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def frame_crc(sequence: int, key_mask: int) -> int:
    crc = 0xFF
    for value in (SYNC_BYTE, sequence & 0xFF, key_mask & 0xFF):
        crc = crc8_update(crc, value)
    return crc


def build_frame(sequence: int, key_mask: int) -> bytes:
    if key_mask & ~VALID_MASK:
        raise ValueError(f"invalid key mask: 0x{key_mask:02X}")
    sequence &= 0xFF
    key_mask &= 0xFF
    return bytes((SYNC_BYTE, sequence, key_mask, frame_crc(sequence, key_mask)))


def protocol_self_test() -> None:
    vectors = (
        (0x00, 0x00, "a50000a3"),
        (0x12, KEY_BITS["w"] | KEY_BITS["a"], "a51205c5"),
        (0xFF, KEY_BITS["s"] | KEY_BITS["d"], "a5ff0a42"),
    )
    for sequence, mask, expected_hex in vectors:
        actual = build_frame(sequence, mask).hex()
        if actual != expected_hex:
            raise RuntimeError(f"protocol self-test failed: {actual} != {expected_hex}")
    print("WASD protocol self-test: PASS")


PAGE = """<!doctype html><html lang=ko><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>BR1 · WASD</title>
<style>
body{background:#101921;color:#e3eef6;font:17px system-ui;margin:6vh auto;padding:0 4%;max-width:800px}
small{color:#83b7cb;letter-spacing:2px} h1{margin:12px 0}
section,article{background:#1b2934;border-radius:14px;padding:18px;margin:12px 0}
main{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
article{margin:0;color:#aac0d2}b{display:block;color:#fff;font: bold 23px monospace;margin-top:6px}
button{padding:14px;border:0;border-radius:9px;font:bold 16px system-ui;background:#6de0c6;color:#101921}
button:disabled{opacity:.4}#stop{background:#ffab93}#state{color:#6de0c6}p{line-height:1.7}
</style>
<small>BR1 / JETSON &nbsp; · &nbsp; LOCAL CONTROL</small>
<h1>연속 주행 · 실시간 기록</h1><section id=state>연결 중</section>
<main id=grid></main><section style="display:flex;justify-content:space-between;align-items:center;margin:10px 0;padding:12px 18px"><span>RealSense · 화면 중앙 깊이</span><b id=depth style="color:#6de0c6;margin:0">미측정</b></section><section id=keys>대기 중</section>
<button id=arm disabled>연속 주행 허용</button> <button id=stop>Space / Esc · 정지 및 잠금</button>
<p>W 전진　S 후진　A 좌회전　D 우회전<br><strong style="color:#ffab93">키를 떼도 계속 움직입니다.</strong> 다른 방향 키를 누르면 그 방향으로 바뀝니다.<br>
Space 또는 Esc로 주행을 멈추고 잠급니다. 밸런싱은 계속됩니다.</p>
<script>
const el=id=>document.getElementById(id), token=location.hash.slice(1);
let key='',act='',ticket='',last=0,held=false;
const labels=['x · m','y · m','yaw · rad','v · m/s','ω · rad/s','pitch · °','왼쪽 · rad/s','오른쪽 · rad/s','수신 · Hz'];
labels.forEach((l,i)=>el('grid').innerHTML+='<article>'+l+'<b id=m'+i+'>—</b></article>');
function off(){
 key='';act='stop';el('arm').disabled=true;el('arm').dataset.live='no';
 el('state').textContent='정지 요청 · 입력 잠금';
}
el('arm').onclick=()=>{if(!held)act='arm';el('arm').blur()};
el('stop').onclick=off;
window.onblur=()=>{held=false;off()};document.onvisibilitychange=window.onblur;
window.onpagehide=window.onblur;
window.onkeydown=e=>{
 if(['Space','Escape'].includes(e.code)){e.preventDefault();off();return}
 if(e.repeat || e.ctrlKey || e.altKey || e.metaKey)return;
 if(/^Key[WASD]$/.test(e.code)){if(held){off();return}
 held=true;if(document.hasFocus()&&act!=='stop'&&el('arm').dataset.live==='yes'&&performance.now()-last<150)key=e.code[3]}
};
window.onkeyup=e=>{if(/^Key[WASD]$/.test(e.code)){held=false}};
function lost(){off();el('arm').dataset.live='no';el('state').textContent='연결 확인 필요 · 입력 잠금';
 labels.forEach((_,i)=>el('m'+i).textContent='—');el('depth').textContent='미측정';el('keys').textContent='수신 중단'}
setInterval(()=>{if(performance.now()-last>250)lost()},100);
async function poll(){
 const action=act; act='';
 try{
 let r=await fetch('/tick',{method:'POST',headers:{'X-BR1':token},cache:'no-store',
 body:JSON.stringify([ticket,document.hasFocus()?action:'stop',key]),signal:AbortSignal.timeout(230)});
 if(!r.ok)throw Error();
 let d=await r.json();ticket=d.ticket;last=performance.now();
 if(act==='stop')d.live=d.ready=false;
 if(act!=='stop')el('state').textContent=d.status;
 el('state').style.color=(d.live&&key)?'#ffab93':'#6de0c6';
 el('arm').disabled=!d.ready||d.live;el('arm').dataset.live=d.live?'yes':'no';
 if(!d.live)key='';
 el('keys').textContent=d.info;
 el('depth').textContent=Number.isFinite(d.depth_m)?d.depth_m.toFixed(3)+' m':'미측정';
 labels.forEach((_,i)=>{let v=d.values[i];el('m'+i).textContent=Number.isFinite(v)?v.toFixed(i===8?0:4):'—'})
 }catch(e){ticket='';lost()}
 setTimeout(poll,30)
}poll()
</script></html>""".encode()

NAMES = {0: "-", 1: "W", 2: "S", 4: "A", 8: "D"}
PORT = 8765


class Panel:
    def __init__(self, drive, depth):
        self.depth = depth
        self.drive = drive
        self.lock = threading.Lock()
        self.live = self.ready = False
        self.ticket = self.key = ""
        self.deadline = self.issued = self.updated = 0
        self.values = []
        self.info = "대기"
        self.reason = "STM32 대기"

    def stop(self):
        self.live = False
        self.key = ""

    def tick(self, request):
        now = time.monotonic()
        with self.lock:
            ticket, action, key = request
            good = ticket and ticket == self.ticket and now - self.issued < 0.15
            if now - self.updated > 0.07:
                self.ready = False
                self.reason = "데이터 지연"
                self.values = []
            if not good or not self.ready or action not in ("", "arm") or not self.drive:
                self.stop()
            elif action == "arm" and key == "" and not self.live:
                self.live = True
            if self.live:
                # The focused page repeats the selected direction on each fresh
                # heartbeat. Never retain a command across a heartbeat lapse.
                if key not in ("", "W", "A", "S", "D") or (now >= self.deadline and action != "arm"):
                    self.stop()
                else:
                    self.key = key
                    self.deadline = self.issued + 0.16
            self.ticket = secrets.token_hex(12)
            self.issued = now
            status = self.reason
            if self.ready:
                status = (
                    "기록 전용"
                    if not self.drive
                    else (
                        "키 입력 잠금 · 준비됨"
                        if not self.live
                        else (
                            "연속 주행 · " + self.key + " · Space로 정지"
                            if self.key
                            else "입력 허용 · 정지 목표"
                        )
                    )
                )
            return dict(
                ticket=self.ticket,
                ready=self.ready and self.drive,
                live=self.live,
                status=status,
                info=self.info,
                values=self.values,
                depth_m=self.depth.meters(),
            )

    def command(self, now):
        if not self.ready or now >= self.deadline or now - self.updated > 0.06:
            self.stop()
        return KEY_BITS.get(self.key.lower(), 0) if self.live else 0


def server(panel, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(0.4)

        def reply(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(PAGE, "text/html")
            else:
                self.send_error(404)

        def do_POST(self):
            if (
                self.path != "/tick"
                or self.headers.get("Origin") != f"http://127.0.0.1:{PORT}"
                or self.headers.get("X-BR1") != token
            ):
                return self.send_error(403)
            try:
                n = int(self.headers["Content-Length"])
                if not 0 < n < 256:
                    raise ValueError
                data = json.loads(self.rfile.read(n))
                if (
                    not isinstance(data, list)
                    or len(data) != 3
                    or not all(isinstance(i, str) for i in data)
                ):
                    raise ValueError
                body = json.dumps(panel.tick(data), allow_nan=False).encode()
            except (TypeError, ValueError):
                return self.send_error(400)
            self.reply(body, "application/json")

    return HTTPServer(("127.0.0.1", PORT), Handler)


def run(port, panel, bridge, out):
    extra = [
        "tx_key",
        "rx_key",
        "applied_key",
        "valid_odom",
        "segment",
        "x_m",
        "y_m",
        "yaw_rad",
        "v_m_s",
        "omega_rad_s",
    ]
    writer = csv.writer(out)
    writer.writerow(extra + CSV_COLUMNS + ["depth_m"])
    raw = Raw()
    buf = bytearray()
    seq = sent = frames = segment = 0
    last = last_ack = last_pub = next_tx = stable = hz = 0
    ack_count = None
    active = False
    begin = time.monotonic()

    def send(mask):
        nonlocal seq, sent
        if port.write(build_frame(seq, mask)) != 4:
            raise IOError("short serial write")
        seq = (seq + 1) & 255
        sent = mask

    try:
        while True:
            buf.extend(port.read(max(1, min(port.in_waiting, 8192))))
            now = time.monotonic()
            if now - begin >= 1:
                hz = frames / (now - begin)
                frames = 0
                begin = now
                out.flush()
            if now - last > 0.06:
                stable = 0
                with panel.lock:
                    panel.ready = False
                    panel.stop()
                    panel.values = []
                    panel.reason = "STM32 수신 대기"
                    panel.info = "입력 잠금"
                if active:
                    bridge.publish(
                        0, dict(reason="timeout", control_ready=False), False
                    )
                    active = False
                    raw = Raw()
                    bridge.reset()
            for packet in extract(buf):
                if packet[1] != 4:
                    raise RuntimeError("BR25 v4 required")
                frames += 1
                last = now
                d = dict(zip(CSV_COLUMNS, row(packet, time.time())))
                if d["command_count"] != ack_count:
                    if ack_count is not None:
                        last_ack = now
                    ack_count = d["command_count"]
                rx = NAMES.get(d["received_key_mask"], "?")
                applied = NAMES.get(d["control_key_mask"], "?")
                sample = None
                try:
                    sample = raw.step(d)
                except (ValueError, OverflowError):
                    raw = Raw()
                valid = sample is not None
                if valid:
                    ns, state = sample
                    if not active:
                        segment += 1
                        last_pub = -1
                        active = True
                    if ns // 10000000 != last_pub:
                        last_pub = ns // 10000000
                        state.update(
                            clock="br1_mcu_unwrapped",
                            clock_synchronized=False,
                            replay=False,
                            control_ready=False,
                            tx_key=NAMES[sent],
                            applied_key=applied,
                        )
                        bridge.publish(ns, state, True)
                elif active:
                    bridge.publish(
                        0, dict(reason="invalid telemetry", control_ready=False), False
                    )
                    active = False
                    bridge.reset()
                x = sample[1]["mppi_state"] if valid else [None] * 5
                writer.writerow(
                    [NAMES[sent], rx, applied, int(valid), segment]
                    + x
                    + [d[k] for k in CSV_COLUMNS]
                    + [panel.depth.meters()]
                )
                ok = (
                    valid
                    and d["odrive_status"] == 8
                    and d["contact_state"] == 0
                    and d["imu_init_stage"] == 4
                    and not d["bench_zero_torque_only"]
                    and not d["landing_recovery_active"]
                    and abs(d["corrected_pitch_deg"]) < 8
                    and abs(x[3]) < 0.35
                    and abs(x[4]) < 2.0
                    and (
                        not panel.drive
                        or (now - last_ack < 0.08 and d["keyboard_link_alive"] == 1)
                    )
                )
                if not ok:
                    stable = 0
                elif not stable:
                    stable = now
                with panel.lock:
                    panel.updated = now
                    panel.ready = bool(stable and now - stable >= 0.4)
                    if not panel.ready:
                        panel.stop()
                    panel.reason = f"입력 잠금 · ctrl={d['control_state']} odrive={d['odrive_status']} valid={d['state_valid']} link={d['keyboard_link_alive']} contact={d['contact_state']} stop={d['stop_reason']}"
                    panel.info = f"송신 {NAMES[sent]}　STM32 수신 {rx}　제어 적용 {applied}　구간 {segment}"
                    panel.values = [
                        v if v is not None and math.isfinite(v) else None
                        for v in x
                        + [
                            d["corrected_pitch_deg"],
                            (
                                d["left_wheel_rate_rad_s"]
                                if d["left_encoder_fresh"]
                                else None
                            ),
                            (
                                d["right_wheel_rate_rad_s"]
                                if d["right_encoder_fresh"]
                                else None
                            ),
                            hz,
                        ]
                    ]
            now = time.monotonic()
            with panel.lock:
                mask = panel.command(now)
            if panel.drive and (now >= next_tx or mask != sent):
                send(mask)
                next_tx = now + 0.01
    finally:
        if panel.drive:
            for _ in range(4):
                try:
                    send(0)
                except OSError:
                    break
                time.sleep(0.01)
        bridge.publish(0, dict(reason="closed", control_ready=False), False)


def main():
    if sys.argv[1:] == ["--camera-worker"]:
        sys.exit(camera_worker())
    if sys.argv[1:] == ["--depth-check"]:
        sys.exit(camera_worker(check=True))
    import serial

    protocol_self_test()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--drive", action="store_true", help="allow WASD after explicit browser enable"
    )
    p.add_argument("--serial", default="/dev/ttyACM0")
    a = p.parse_args()
    token = secrets.token_urlsafe(24)
    path = Path(__file__).resolve().parents[1] / "runs" / f"wasd_{time.time_ns()}.csv"
    path.parent.mkdir(exist_ok=True)

    def finish(*args):
        raise KeyboardInterrupt

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, finish)
    with camera() as depth:
        panel = Panel(a.drive, depth)
        with closing(Bridge()) as bridge, server(panel, token) as web, serial.Serial(
            a.serial, DEFAULT_BAUD, timeout=0.003, write_timeout=0.018, exclusive=True
        ) as port, path.open("x", newline="") as out:
            threading.Thread(target=web.serve_forever, daemon=True).start()
            print("CSV", path)
            print(f"http://127.0.0.1:{PORT}/#{token}", flush=True)
            try:
                run(port, panel, bridge, out)
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
