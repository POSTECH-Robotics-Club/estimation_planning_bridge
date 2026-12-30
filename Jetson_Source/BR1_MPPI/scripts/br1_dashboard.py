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
def camera(enabled=True):
    if not enabled:
        print("Dashboard camera disabled", flush=True)
        yield Depth()
        return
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
<title>BR1 · 주행 모니터</title>
<style>
*{box-sizing:border-box}body{color:#f1f6fb;background:#0a131c;font:15px/1.45 system-ui,sans-serif;margin:0 auto;padding:0 18px 30px;max-width:1160px}
header,nav,.bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header{justify-content:space-between;padding:16px 0}
h1{font-size:20px;margin:0}small,#keys,footer,summary{color:#a9bfce}small{letter-spacing:1px}
nav{position:sticky;top:0;background:#0a131c;padding:9px 0;z-index:2}
button{font:bold 15px system-ui;cursor:pointer;border:0;padding:12px 18px;border-radius:8px;background:#73e3c8;color:#092228}
button:disabled{opacity:.42;cursor:default}#stop{background:#ffb092}#state{color:#73e3c8;flex:1;min-width:185px}
.bar{justify-content:space-between;margin:5px 0 13px;color:#ffbf9d}
main,.triple,#raw{display:grid;gap:10px;grid-template-columns:repeat(3,minmax(0,1fr))}
section,article,details{background:#132330;border:1px solid #223643;border-radius:12px;padding:13px 16px}
section{margin:10px 0}article{color:#abc1d1}b,td,output{font-family:ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;color:#f3f8ff}
b{display:block;font-size:23px;margin-top:3px}#range{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;background:#10312f;border-color:#21524a}
#depth{font-size:31px;color:#8debd6}h2{font-size:16px;margin:0 0 7px}
table{width:100%;border-collapse:collapse}td,th{text-align:right;border-top:1px solid #29404e;padding:6px 0;font-size:14px}
th{color:#a9bfce;font-weight:400}th:first-child{text-align:left}summary{cursor:pointer}#raw{margin-top:12px}
#raw div{display:flex;justify-content:space-between;gap:6px;font-size:12px;color:#a9bfce;overflow-wrap:anywhere}
footer{margin:12px 0;font-size:13px}
@media(max-width:880px){.triple,#raw{grid-template-columns:1fr}article{padding:10px;font-size:12px}b{font-size:16px}body{padding:0 9px}main{gap:5px}button{font-size:13px;padding:10px}}
</style>
<header><h1>BR1　주행 모니터</h1><small>JETSON　/　WASD　+　DEPTH</small></header>
<nav><span id=state>연결 중</span><button id=arm disabled>연속 주행 허용</button><button id=stop>Space / Esc · 정지 및 잠금</button></nav>
<div class=bar><span>W 전진　S 후진　A 좌회전　D 우회전</span><strong>키를 떼도 계속 움직입니다. 정지 후에도 밸런싱은 유지됩니다.</strong></div>
<section id=range><div><h2>RealSense　중앙 깊이</h2><small>중앙 7×7 픽셀 · 유효값 중앙값 · 자동 제동 없음</small></div><b id=depth>미측정</b></section>
<main id=grid></main>
<section id=keys>대기 중</section>
<div class=triple>
<article><h2>바퀴와 모터</h2><table><tr><th>측정 항목</th><th>왼쪽</th><th>오른쪽</th></tr>
<tr><th>엔코더 · rad</th><td id=lw></td><td id=rw></td></tr>
<tr><th>명령 · N·m</th><td id=lt></td><td id=rt></td></tr>
<tr><th>추정 · N·m</th><td id=le></td><td id=re></td></tr>
<tr><th>축 오류</th><td id=la></td><td id=ra></td></tr></table></article>
<article><h2>IMU</h2><table><tr><th>축</th><th>가속도 · g</th><th>각속도 · °/s</th></tr>
<tr><th>X</th><td id=ax></td><td id=gx></td></tr>
<tr><th>Y</th><td id=ay></td><td id=gy></td></tr>
<tr><th>Z</th><td id=az></td><td id=gz></td></tr>
<tr><th colspan=2>Pitch 변화율 · °/s</th><td id=pr></td></tr></table></article>
<article><h2>제어 상태</h2><table>
<tr><th>STM32</th><td id=ctrl></td></tr>
<tr><th>ODrive</th><td id=od></td></tr>
<tr><th>IMU / 상태 유효</th><td id=ok></td></tr>
<tr><th>정지 사유 코드</th><td id=reason></td></tr>
<tr><th>부팅 후 · s</th><td id=up></td></tr></table></article>
</div>
<footer>위치는 구간 시작점 기준 추정값입니다. 미갱신 값은 — 로 표시됩니다. CSV와 아래 상세 표에는 원시값도 포함됩니다.</footer>
<details id=more><summary>STM32 전체 텔레메트리 · __COUNT__개 항목 펼치기</summary><div id=raw>__RAW__</div></details>
<script>
const fields=__FIELDS__;
function display(a){
 const t=Object.fromEntries(fields.map((name,i)=>[name,a[i]]));
 const show=(id,v)=>el(id).textContent=v??'—';
 const num=(v,n=4)=>Number.isFinite(v)?v.toFixed(n):'—';
 for(const [p,s] of [['l','left'],['r','right']]){
  show(p+'w',t[s+'_encoder_fresh']?num(t[s+'_encoder_raw_rad'],3):null);
  show(p+'t',num(t['command_tau_'+s+'_nm']));
  show(p+'e',t[s+'_torque_feedback_fresh']?num(t['odrive_'+s+'_torque_estimate_nm']):null);
  show(p+'a',t[s+'_axis_error']);
 }
 for(const axis of 'xyz'){
  show('a'+axis,t.imu_data_valid?num(t['a'+axis+'_g']):null);
  show('g'+axis,t.imu_data_valid?num(t['g'+axis+'_dps'],3):null);
 }
 show('pr',t.imu_data_valid?num(t.corrected_pitch_rate_dps,3):null);
 show('ctrl',['ODrive 대기','활성화 대기','영점 보정','밸런싱','기울기 한계','IMU 대기'][t.control_state]??t.control_state);
 show('od',t.odrive_status===8?'READY':t.odrive_status);
 show('ok',a.length?(t.imu_data_valid+' / '+t.state_valid):null);
 show('reason',t.stop_reason);show('up',num(t.time_ms/1000,1));
 if(el('more').open||!a.length)fields.forEach((k,i)=>show('r'+i,Number.isInteger(a[i])?a[i]:num(a[i],6)));
}
const el=id=>document.getElementById(id), token=location.hash.slice(1);
let key='',act='',ticket='',last=0,held=false;
const down=new Set();
const labels=['x · m','y · m','yaw · rad','v · m/s','ω · rad/s','pitch · °','왼쪽 · rad/s','오른쪽 · rad/s','수신 · Hz'];
labels.forEach((l,i)=>el('grid').innerHTML+='<article>'+l+'<b id=m'+i+'>—</b></article>');
function off(){
 key='';act='stop';el('arm').disabled=true;el('arm').dataset.live='no';
 el('state').textContent='정지 요청 · 입력 잠금';
}
el('arm').onclick=()=>{if(!held)act='arm';el('arm').blur()};
el('stop').onclick=off;
window.onblur=()=>{down.clear();held=false;off()};document.onvisibilitychange=window.onblur;
window.onpagehide=window.onblur;
window.onkeydown=e=>{
 if(['Space','Escape'].includes(e.code)){e.preventDefault();off();return}
 if(e.repeat || e.ctrlKey || e.altKey || e.metaKey)return;
 if(/^Key[WASD]$/.test(e.code)){down.add(e.code);if(held){key='';return}
 held=true;if(document.hasFocus()&&act!=='stop'&&el('arm').dataset.live==='yes'&&el('arm').dataset.ready==='yes'&&performance.now()-last<150)key=e.code[3]}
};
window.onkeyup=e=>{if(/^Key[WASD]$/.test(e.code)){down.delete(e.code);held=down.size>0}};
function lost(){off();display([]);el('arm').dataset.live='no';el('state').textContent='연결 확인 필요 · 입력 잠금';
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
 el('arm').dataset.ready=d.ready&&!d.paused?'yes':'no';
 if(!d.live||!d.ready||d.paused)key='';
 el('keys').textContent=d.info;display(d.telemetry);
 el('depth').textContent=Number.isFinite(d.depth_m)?d.depth_m.toFixed(3)+' m':'미측정';
 labels.forEach((_,i)=>{let v=d.values[i];el('m'+i).textContent=Number.isFinite(v)?v.toFixed(i===8?0:4):'—'})
 }catch(e){ticket='';lost()}
 setTimeout(poll,30)
}poll()
</script></html>""".replace("__FIELDS__",json.dumps(CSV_COLUMNS)).replace(
    "__COUNT__",str(len(CSV_COLUMNS))).replace("__RAW__", "".join(
    f'<div>{name}<output id=r{i}>—</output></div>' for i,name in enumerate(CSV_COLUMNS))).encode()

NAMES = {0: "-", 1: "W", 2: "S", 4: "A", 8: "D"}
PORT = 8765


class Panel:
    def __init__(self, drive, depth):
        self.depth = depth
        self.latest = None
        self.drive = drive
        self.lock = threading.Lock()
        self.live = self.ready = False
        self.paused = False
        self.ticket = self.key = ""
        self.deadline = self.issued = self.updated = 0
        self.values = []
        self.info = "대기"
        self.reason = "STM32 대기"

    def stop(self):
        self.live = False
        self.paused = False
        self.key = ""

    def pause(self):
        self.key = ""
        self.paused = self.live

    def tick(self, request):
        now = time.monotonic()
        with self.lock:
            ticket, action, key = request
            good = ticket and ticket == self.ticket and now - self.issued < 0.15
            if now - self.updated > 0.07:
                self.ready = False
                self.reason = "데이터 지연"
                self.values = []
            if not good or action not in ("", "arm") or not self.drive or now - self.updated > 0.06:
                self.stop()
            elif action == "arm" and key == "" and not self.live and self.ready:
                self.live = True
            if self.live:
                # The focused page repeats the selected direction on each fresh
                # heartbeat. Never retain a command across a heartbeat lapse.
                if key not in ("", "W", "A", "S", "D") or (now >= self.deadline and action != "arm"):
                    self.stop()
                else:
                    self.deadline = now + 0.16
                    if not self.ready:
                        self.pause()
                    elif self.paused:
                        self.key = ""
                        if key == "":
                            self.paused = False
                    else:
                        self.key = key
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
            snapshot = self.latest if now - self.updated <= 0.06 else None
            return dict(
                telemetry=[snapshot[k] if math.isfinite(snapshot[k]) else None
                           for k in CSV_COLUMNS] if snapshot else [],
                ticket=self.ticket,
                ready=self.ready and self.drive,
                live=self.live,
                paused=self.paused,
                status=status,
                info=self.info,
                values=self.values,
                depth_m=self.depth.meters(),
            )

    def command(self, now):
        if now >= self.deadline or now - self.updated > 0.06:
            self.stop()
        elif not self.ready:
            self.pause()
        return KEY_BITS.get(self.key.lower(), 0) if self.live and self.ready and not self.paused else 0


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
                            depth_m=panel.depth.meters(),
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
                hard_ok = (
                    valid
                    and d["odrive_status"] == 8
                    and d["contact_state"] == 0
                    and d["imu_init_stage"] == 4
                    and not d["bench_zero_torque_only"]
                    and not d["landing_recovery_active"]
                    and (
                        not panel.drive
                        or (now - last_ack < 0.08 and d["keyboard_link_alive"] == 1)
                    )
                )
                ok = (hard_ok and abs(d["corrected_pitch_deg"]) < 8
                      and abs(x[3]) < 0.35 and abs(x[4]) < 2.0)
                if not ok:
                    stable = 0
                elif not stable:
                    stable = now
                with panel.lock:
                    panel.updated = now
                    panel.latest = d
                    panel.ready = bool(stable and now - stable >= 0.4)
                    if not hard_ok:
                        panel.stop()
                    elif not panel.ready:
                        panel.pause()
                    panel.reason = f"입력 잠금 · ctrl={d['control_state']} odrive={d['odrive_status']} valid={d['state_valid']} link={d['keyboard_link_alive']} contact={d['contact_state']} stop={d['stop_reason']}"
                    if panel.paused:
                        panel.reason = "주행 일시 정지 · 안정화 후 새 WASD 입력 필요 · " + panel.reason
                    panel.info = f"송신 {NAMES[sent]}　STM32 수신 {rx}　제어 적용 {applied}　구간 {segment}"
                    panel.values = [
                        v if v is not None and math.isfinite(v) else None
                        for v in x
                        + [
                            d["corrected_pitch_deg"] if d["imu_data_valid"] else None,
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
    p.add_argument(
        "--no-camera",
        action="store_true",
        help="disable Dashboard RealSense worker"
    )
    a = p.parse_args()
    token = secrets.token_urlsafe(24)
    path = Path(__file__).resolve().parents[1] / "runs" / f"wasd_{time.time_ns()}.csv"
    path.parent.mkdir(exist_ok=True)

    def finish(*args):
        raise KeyboardInterrupt

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, finish)
    with camera(enabled=not a.no_camera) as depth:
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
