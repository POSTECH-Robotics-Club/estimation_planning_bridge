"""BR1 state estimation v2: one serial owner, direct ROS2 pose, optional WASD."""

import argparse, csv, json, math, secrets, signal, threading, time
from contextlib import closing
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from br1_wire_v4 import CSV_COLUMNS, DEFAULT_BAUD, extract, row
from br1_estimator import Estimator, batch_stamps
from br1_state_io import Recorder, Output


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
b{display:block;font-size:23px;margin-top:3px}
h2{font-size:16px;margin:0 0 7px}
table{width:100%;border-collapse:collapse}td,th{text-align:right;border-top:1px solid #29404e;padding:6px 0;font-size:14px}
th{color:#a9bfce;font-weight:400}th:first-child{text-align:left}summary{cursor:pointer}#raw{margin-top:12px}
#raw div{display:flex;justify-content:space-between;gap:6px;font-size:12px;color:#a9bfce;overflow-wrap:anywhere}
footer{margin:12px 0;font-size:13px}
@media(max-width:880px){.triple,#raw{grid-template-columns:1fr}article{padding:10px;font-size:12px}b{font-size:16px}body{padding:0 9px}main{gap:5px}button{font-size:13px;padding:10px}}
</style>
<header><h1>BR1　주행 모니터</h1><small>JETSON　/　WASD</small></header>
<nav><span id=state>연결 중</span><button id=arm disabled>연속 주행 허용</button><button id=stop>Space / Esc · 정지 및 잠금</button></nav>
<div class=bar><span>W 전진　S 후진　A 좌회전　D 우회전</span><strong>키를 떼도 계속 움직입니다. 정지 후에도 밸런싱은 유지됩니다.</strong></div>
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
let key='',act='',ticket='',last=0;let recoverable=false;
const down=new Set();
const labels=['x · m','y · m','yaw · rad','v · m/s','ω · rad/s','pitch · °','왼쪽 · rad/s','오른쪽 · rad/s','수신 · Hz','roll · °'];
labels.forEach((l,i)=>el('grid').innerHTML+='<article>'+l+'<b id=m'+i+'>—</b></article>');
function off(){
 key='';recoverable=false;act='stop';el('arm').disabled=true;el('arm').dataset.live='no';
 el('state').textContent='정지 요청 · 입력 잠금';
}
el('arm').onclick=()=>{if(down.size===0)act='arm';el('arm').blur()};
el('stop').onclick=off;
window.onblur=()=>{down.clear();off()};document.onvisibilitychange=window.onblur;
window.onpagehide=window.onblur;
window.onkeydown=e=>{
 if(['Space','Escape'].includes(e.code)){e.preventDefault();off();return}
 if(e.repeat || e.ctrlKey || e.altKey || e.metaKey)return;
 if(/^Key[WASD]$/.test(e.code)){down.add(e.code);
 if(document.hasFocus()&&act!=='stop'&&performance.now()-last<250){
     if(el('arm').dataset.ready==='yes'){
       if(el('arm').dataset.live==='yes'){
         key=e.code[3];
       }else if(recoverable){
         act='auto_arm';
         key=e.code[3];
       }
     }
   }}
};
window.onkeyup=e=>{if(/^Key[WASD]$/.test(e.code)){down.delete(e.code);if(key===e.code[3])key=''}};
function lost(){key='';if(act!=='stop')act='';display([]);el('arm').dataset.live='no';el('state').textContent='연결 확인 필요 · 입력 잠금';
 labels.forEach((_,i)=>el('m'+i).textContent='—');el('keys').textContent='수신 중단'}
setInterval(()=>{if(performance.now()-last>400)lost()},100);
async function poll(){
 const action=act; act='';
 try{
 let r=await fetch('/tick',{method:'POST',headers:{'X-BR1':token},cache:'no-store',
 body:JSON.stringify([ticket,document.hasFocus()?action:'stop',key]),signal:AbortSignal.timeout(350)});
 if(!r.ok)throw Error();
 let d=await r.json();ticket=d.ticket;last=performance.now();
 recoverable=!!d.recoverable;
 if(act==='stop')d.live=d.ready=false;
 if(act!=='stop')el('state').textContent=d.status;
 el('state').style.color=(d.live&&key)?'#ffab93':'#6de0c6';
 el('arm').disabled=!d.ready||d.live;el('arm').dataset.live=d.live?'yes':'no';
 el('arm').dataset.ready=d.ready&&!d.paused?'yes':'no';
 if(!d.live||!d.ready||d.paused)key='';
 el('keys').textContent=d.info;display(d.telemetry);
 labels.forEach((_,i)=>{let v=d.values[i];el('m'+i).textContent=Number.isFinite(v)?v.toFixed(i===8?0:4):'—'})
 }catch(e){
            key='';
            if(action==='stop')act='stop';
            else if(act==='auto_arm')act='';
            if(performance.now()-last>400){
                ticket='';
                lost();
            }else{
                el('state').textContent='통신 지연 · 재시도';
            }
        }
 setTimeout(poll,30)
}poll()
</script></html>""".replace("__FIELDS__",json.dumps(CSV_COLUMNS)).replace(
    "__COUNT__",str(len(CSV_COLUMNS))).replace("__RAW__", "".join(
    f'<div>{name}<output id=r{i}>—</output></div>' for i,name in enumerate(CSV_COLUMNS))).encode()

NAMES = {0: "-", 1: "W", 2: "S", 4: "A", 8: "D"}
PORT = 8765


class Panel:
    def __init__(self, drive, demo=False):
        self.latest = None
        self.drive = drive
        self.demo = demo
        self.lock = threading.Lock()
        self.live = self.ready = False
        self.paused = False
        self.recoverable = False
        self.ticket = self.key = ""
        self.deadline = self.issued = self.updated = 0
        self.values = []
        self.info = "대기"
        self.reason = "STM32 대기"

    def stop(self, recover=False):
        self.recoverable = bool(recover and
                                (self.live or self.recoverable))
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
            good = ticket and ticket == self.ticket and now - self.issued < 0.25
            if now - self.updated > 0.07:
                self.ready = False
                self.reason = "데이터 지연"
                self.values = []
            if action not in ("", "arm", "auto_arm") or not self.drive or now - self.updated > 0.06:
                self.stop()
            elif not good:
                self.stop(recover=True)
            elif action == "arm" and key == "" and not self.live and self.ready:
                self.live = True
                self.recoverable = False
            elif action == "auto_arm" and self.recoverable and self.ready and not self.live and key in ("W", "A", "S", "D"):
                self.live = True
                self.paused = False
                self.recoverable = False
                self.deadline = now + 0.25
            if self.live:
                # The focused page repeats the selected direction on each fresh
                # heartbeat. Never retain a command across a heartbeat lapse.
                if key not in ("", "W", "A", "S", "D"):
                    self.stop()
                elif now >= self.deadline and action != "arm":
                    self.stop(recover=True)
                else:
                    self.deadline = now + 0.25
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
                        ("WASD 재입력 가능" if self.recoverable else "키 입력 잠금 · 준비됨")
                        if not self.live
                        else (
                            "연속 주행 · " + self.key + " · Space로 정지"
                            if self.key
                            else "입력 허용 · 정지 목표"
                        )
                    )
                )
            if self.demo: status = "모의 데이터 · "+status
            snapshot = self.latest if now - self.updated <= 0.06 else None
            return dict(
                telemetry=[snapshot[k] if math.isfinite(snapshot[k]) else None
                           for k in CSV_COLUMNS] if snapshot else [],
                ticket=self.ticket,
                ready=self.ready and self.drive,
                live=self.live,
                paused=self.paused,
                recoverable=self.recoverable,
                status=status,
                info=self.info,
                values=self.values,
            )

    def command(self, now):
        if now - self.updated > 0.06:
            self.stop()
        elif now >= self.deadline:
            self.stop(recover=True)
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


def run(port, panel, estimator, output, recorder, duration=0):
    """Only this loop owns serial. ROS/CSV/web never read/write it."""
    buf=bytearray()
    seq=sent=frames=0
    stable=last_ack=next_tx=0.
    last_rx=time.monotonic()
    first=begin=last_status=last_rx
    prev_wall=time.time_ns()
    prev_mono=time.monotonic_ns()
    ack_count=None
    hz=0.
    had_rx=False
    last_identity=None
    latest=None

    def send(mask):
        nonlocal seq,sent
        if port.write(build_frame(seq,mask)) != 4:
            raise OSError("short WASD serial write")
        seq=(seq+1)&255
        sent=mask

    def disable(reason,clear=True):
        nonlocal stable
        stable=0.
        with panel.lock:
            panel.ready=False
            panel.stop()
            panel.reason=reason
            if clear:
                panel.values=[]
                panel.latest=None

    try:
        while not duration or time.monotonic()-first < duration:
            now=time.monotonic()
            # Do not leave a latched drive active when the reader falls behind.
            if port.in_waiting > 8192:
                disable("STM32 backlog")
                if panel.drive: send(0)
                port.reset_input_buffer()
                buf.clear()
                estimator.invalidate("serial backlog discarded")
                output.set(estimator.packet(time.time_ns()))
                last_identity=None
            buf.extend(port.read(max(1,min(port.in_waiting,8192))))
            now=time.monotonic()
            wall_ns=time.time_ns()
            mono_ns=time.monotonic_ns()
            if abs((wall_ns-prev_wall)-(mono_ns-prev_mono))>50_000_000:
                disable("host clock adjusted")
                estimator.invalidate("host clock adjusted")
                output.set(estimator.packet(wall_ns))
                last_identity=None
            prev_wall,prev_mono=wall_ns,mono_ns
            if now-begin>=1:
                hz=frames/(now-begin)
                frames=0
                begin=now
            if not had_rx or now-last_rx>.06:
                disable("STM32 수신 대기")
                if estimator.last is not None or now-last_status>=.1:
                    estimator.invalidate("STM32 timeout")
                    output.set(estimator.packet(wall_ns))
                    last_status=now
                last_identity=None
            packets=list(extract(buf))
            rows=[dict(zip(CSV_COLUMNS,row(pkt,wall_ns/1e9))) for pkt in packets]
            for d,recv_ns in zip(rows,batch_stamps(rows,wall_ns)):
                if d["wire_version"]!=4:
                    disable("BR25 v4 required")
                    estimator.invalidate("unsupported firmware")
                    output.set(estimator.packet(wall_ns))
                    continue
                identity=(d["sequence"],d["frame_time_us"])
                if identity==last_identity:
                    continue
                last_identity=identity
                last_rx=now
                had_rx=True
                frames+=1
                d["host_time_s"]=recv_ns/1e9
                if d["command_count"]!=ack_count:
                    if ack_count is not None:
                        last_ack=now
                    ack_count=d["command_count"]
                p=estimator.feed(d,recv_ns,wall_ns)
                if p is None:
                    continue
                p["rx_hz"]=hz
                p["tx_key"]=NAMES[sent]
                p["applied_key"]=NAMES.get(d["control_key_mask"],"?")
                p["logging_dropped"]=recorder.dropped
                rx=NAMES.get(d["received_key_mask"],"?")
                # No ROS/CSV output call blocks here.
                output.set(p,d)
                recorder.add(d,p,NAMES[sent],rx,p["applied_key"],recv_ns/1e9)
                x=p["mppi_state"] or [None]*5
                # Preserve previous dashboard limits; never use map or depth to authorize motion.
                hard_ok=(p["estimate_valid"]
                    and d["odrive_status"]==8 and d["contact_state"]==0
                    and d["imu_init_stage"]==4 and not d["bench_zero_torque_only"]
                    and not d["landing_recovery_active"]
                    and (not panel.drive or (now-last_ack<.08 and d["keyboard_link_alive"]==1))
                    and 0 <= wall_ns-p["stamp_ns"] <= 60_000_000)
                ok=(hard_ok and abs(d["corrected_pitch_deg"])<8
                    and abs(x[3])<.35 and abs(x[4])<2.0)
                if not ok: stable=0.
                elif not stable: stable=now
                with panel.lock:
                    panel.updated=now
                    panel.latest=d
                    panel.ready=bool(stable and now-stable>=.4)
                    if not hard_ok: panel.stop()
                    elif not panel.ready: panel.stop(recover=True)
                    panel.reason=(f"ctrl={d['control_state']} odrive={d['odrive_status']} "
                                  f"state={d['state_valid']} stop={d['stop_reason']} "
                                  f"pose={p['reason']}")
                    if panel.paused: panel.reason="주행 일시 정지 · "+panel.reason
                    panel.info=(f"송신 {NAMES[sent]}　STM32 수신 {rx}　적용 {p['applied_key']}　"
                                f"epoch {p['frame_epoch']}　pose {'VALID' if p['valid'] else 'INVALID'}　"
                                f"CSV drop {recorder.dropped}")
                    if recorder.error: panel.info+="　CSV ERROR: "+recorder.error
                    if output.error: panel.info+="　OUTPUT ERROR: "+output.error
                    panel.values=[*x,
                        d["corrected_pitch_deg"] if d["imu_data_valid"] else None,
                        d["left_wheel_rate_rad_s"] if d["left_encoder_fresh"] else None,
                        d["right_wheel_rate_rad_s"] if d["right_encoder_fresh"] else None,
                        hz, math.degrees(p["roll"]) if p["roll"] is not None else None]
                    panel.values=[v if v is not None and math.isfinite(v) else None for v in panel.values]
                latest=p
            now=time.monotonic()
            with panel.lock:
                mask=panel.command(now)
            if panel.drive and (now>=next_tx or mask!=sent):
                send(mask)
                next_tx=now+.01
    finally:
        disable("closed")
        if panel.drive:
            for _ in range(4):
                try:
                    send(0)
                except (OSError,ValueError):
                    break
                time.sleep(.01)
        estimator.invalidate("closed")
        output.set(estimator.packet(time.time_ns()))


def main():
    import sys
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive",action="store_true",help="explicit browser arm required")
    p.add_argument("--serial",default="/dev/ttyACM0")
    p.add_argument("--no-ros",action="store_true",help="disable ROS output")
    p.add_argument("--no-camera",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--pose-topic",default="/br1/pose")
    p.add_argument("--udp-port",type=int,default=15001,help="0 disables legacy UDP monitor")
    p.add_argument("--text",action="store_true",help="terminal JSON including all raw telemetry")
    p.add_argument("--no-web",action="store_true")
    p.add_argument("--interval",type=float,default=1.0,help="terminal display interval seconds")
    p.add_argument("--no-log",action="store_true")
    p.add_argument("--log-hz",type=float,default=200)
    p.add_argument("--rotate-mib",type=int,default=64)
    p.add_argument("--duration",type=float,default=0,help="seconds, 0 continuous")
    p.add_argument("--roll-zero-deg",type=float,default=0.)
    p.add_argument("--demo",action="store_true",help="PC synthetic, no ROS/UDP/serial/motor")
    a=p.parse_args()
    if a.drive and (a.demo or a.no_web): p.error("--drive requires real hardware and browser")
    if not 0<=a.udp_port<=65535 or not 0<a.log_hz<=200 or not 1<=a.rotate_mib<=1024:
        p.error("bad output settings")
    if not math.isfinite(a.interval) or a.interval<.1: p.error("display interval must be >=0.1s")
    if not math.isfinite(a.duration) or a.duration<0: p.error("bad duration")
    protocol_self_test()
    if not a.demo:
        try: import serial
        except ImportError: p.error("Install pyserial in Jetson Python environment")
    token=secrets.token_urlsafe(24)
    panel=Panel(a.drive,a.demo)
    estimator=Estimator(roll_zero_deg=a.roll_zero_deg)
    def finish(*_): raise KeyboardInterrupt
    for sig in (signal.SIGTERM,getattr(signal,"SIGHUP",signal.SIGTERM)):
        signal.signal(sig,finish)
    from contextlib import ExitStack
    with ExitStack() as stack:
        if a.demo:
            from br1_state_fixture import DemoPort
            port=DemoPort()
            print("SYNTHETIC DEMO — no hardware/ROS/UDP",flush=True)
        else:
            port=stack.enter_context(serial.Serial(a.serial,DEFAULT_BAUD,timeout=.003,
                                                  write_timeout=.018,exclusive=True))
        output=Output(ros=not(a.no_ros or a.demo),udp_port=0 if a.demo else a.udp_port,
                      text=a.text,demo=a.demo,text_interval=a.interval,topic=a.pose_topic)
        stack.callback(output.close)
        recorder=Recorder(Path(__file__).resolve().parents[1]/"runs",
                          enabled=not(a.no_log or a.demo),log_hz=a.log_hz,rotate_mib=a.rotate_mib)
        stack.callback(recorder.close)
        if recorder.enabled: print("CSV",recorder.path,flush=True)
        if not a.no_web:
            web=stack.enter_context(server(panel,token))
            web_thread=threading.Thread(target=web.serve_forever,daemon=True)
            web_thread.start()
            stack.callback(web.shutdown)
            print(f"http://127.0.0.1:{PORT}/#{token}",flush=True)
        print(f"STATE v2 — direct ROS: {not(a.no_ros or a.demo)} topic={a.pose_topic}; "
              f"drive={a.drive}; serial={a.serial if not a.demo else 'demo'}",flush=True)
        try: run(port,panel,estimator,output,recorder,a.duration)
        except KeyboardInterrupt: pass


if __name__=="__main__":
    main()
