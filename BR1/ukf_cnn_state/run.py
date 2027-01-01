"""BR1 live UKF + causal CNN state provider. No planner or actuation code."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid
from .bridge import load_config,DEFAULT_CONFIG
from .estimator import FastUKF
from .residual import load_model,demo_model
from .legacy_helpers import atomic_json,read_rows,synthetic

DEFAULT_TOPIC="/br1/pose_ukf_cnn"
DEFAULT_MODEL=Path("models/br1_nonlinear_cnn.npz")
MAX_AGE_NS=150_000_000

class StateProvider:
    """Keep numerical research readiness distinct from deployment validity."""
    def __init__(self,cfg,cnn=None,require_cnn=False):
        self.est=FastUKF(cfg,cnn)
        self.require_cnn=require_cnn
        self.session_id=uuid.uuid4().hex
        self.cnn=cnn

    def invalid(self,reason,replay=True):
        if self.est.prev is not None: self.est.reset()
        return self.output(self.est.packet(reason,replay=replay),replay)

    def step(self,row,replay=True,now_ns=None):
        if "invalid" in row:
            return self.invalid(str(row["invalid"]),replay)
        p=self.est.step(row,replay,now_ns)
        return self.output(p,replay,now_ns) if p is not None else None

    def output(self,p,replay=True,now_ns=None):
        p=dict(p)
        mode=("UKF_CNN" if p.get("cnn_residual") is not None else
              "UKF_ONLY" if p["candidate_valid"] else "INVALID")
        age=None if replay or not p["stamp_ns"] else (time.time_ns() if now_ns is None else now_ns)-p["stamp_ns"]
        ready=bool(p["candidate_valid"] and p.get("stable_samples",0)>=10 and
                   (replay or (age is not None and 0<=age<=MAX_AGE_NS)) and
                   (not self.require_cnn or mode=="UKF_CNN"))
        reason=(
            p["reason"] if not p["candidate_valid"] else
            "STATE_STALE" if not replay and (age is None or not 0<=age<=MAX_AGE_NS) else
            "FILTER_WARMUP" if p.get("stable_samples",0)<10 else
            "CNN_NOT_READY" if self.require_cnn and mode!="UKF_CNN" else "OK_RESEARCH"
        )
        # Keep diagnostic estimates available, but do not provide the integration
        # vector during initialization, stale inputs, or mandatory CNN dropout.
        candidate=p.get("mppi_state") if p["candidate_valid"] else None
        p.update(session_id=self.session_id,estimator_mode=mode,
                 cnn_status=p.get("cnn_status","RESET"),
                 cnn_applied=bool(p.get("cnn_residual") is not None),
                 checkpoint_loaded=self.cnn is not None and not self.cnn.meta.get("demo",False),
                 test_weights=bool(self.cnn is not None and self.cnn.meta.get("demo",False)),
                 require_cnn=self.require_cnn,ready_for_analysis=ready,reason=reason,
                 age_ns=age,candidate_state=candidate,mppi_state=candidate if ready else None,
                 state_order=["x_m","y_m","yaw_rad","v_m_s","yaw_rate_rad_s"],
                 position_source="UKF_LONGITUDINAL_INTEGRATION_WITH_WHEEL_HEADING",
                 yaw_source="EXISTING_BR1_WHEEL_ODOMETRY",map_alignment_verified=False,
                 valid=False,pose_transform_valid=False,control_ready=False,diagnostic_only=True)
        return p

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    m=pa.add_mutually_exclusive_group(required=True)
    m.add_argument("--demo",action="store_true")
    m.add_argument("--csv",type=Path)
    m.add_argument("--live",action="store_true")
    pa.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    pa.add_argument("--cnn",type=Path,help="trained nonlinear residual .npz; defaults to models/br1_nonlinear_cnn.npz if present")
    pa.add_argument("--require-cnn",action="store_true",help="withhold research state vector until CNN actually applied")
    pa.add_argument("--serial",default="/dev/ttyACM0")
    pa.add_argument("--drive",action="store_true",help="existing manual WASD, requires explicit arm")
    pa.add_argument("--ros",action="store_true",help="publish diagnostic-only state in std_msgs/String")
    pa.add_argument("--topic",default=DEFAULT_TOPIC)
    pa.add_argument("--output-hz",type=float,default=20.)
    pa.add_argument("--output",type=Path,default=Path("runs/ukf_cnn_state_latest.json"))
    pa.add_argument("--frames",type=int,default=0)
    a=pa.parse_args()
    if not math.isfinite(a.output_hz) or not 1<=a.output_hz<=50: pa.error("--output-hz must be 1–50")
    if a.frames<0: pa.error("--frames must be nonnegative")
    if (a.ros or a.drive) and not a.live: pa.error("--ros/--drive requires --live")
    if a.topic in ("/br1/pose","/cmd_vel","cmd_vel","br1/pose"): pa.error("use separate diagnostic topic")
    cfg=load_config(a.config)
    model=a.cnn or (DEFAULT_MODEL if not a.demo and DEFAULT_MODEL.is_file() else None)
    cnn=load_model(model,cfg) if model else (demo_model() if a.demo else None)
    if a.require_cnn and cnn is None: pa.error("--require-cnn needs a trained --cnn checkpoint (or --demo)")
    provider=StateProvider(cfg,cnn,a.require_cnn)
    print("BR1 UKF + CNN STATE | CNN:", "DEMO FIXTURE" if a.demo and not a.cnn else f"LOADED {model}" if cnn else "NO_CHECKPOINT (UKF ONLY)",flush=True)
    print("Diagnostic only; state estimation, no MPPI or motor commands.",flush=True)
    child=sock=node=pub=rclpy=None
    count=valid=applied=ready_count=0
    last_print=last_publish=last_file=last_receive=time.monotonic()
    previous=None; result=None
    interval=1/a.output_hz
    def publish(q,force=False):
        nonlocal last_publish,last_file,previous,result
        now=time.monotonic()
        # Invalid/valid or CNN-mode transition goes out immediately.
        key=(q["ready_for_analysis"],q["estimator_mode"])
        changed=key!=previous
        if not (force or changed or now-last_publish>=interval): return
        if pub:
            pub.publish(String(data=json.dumps(q,allow_nan=False)))
        if force or changed or now-last_file>=.1:
            atomic_json(a.output,q)
            last_file=now
        previous=key
        result=q
        last_publish=now
    def handle(row,replay):
        nonlocal count,valid,applied,ready_count,last_print
        q=provider.step(row,replay)
        if q is None: return None
        count+=1; valid+=int(q["candidate_valid"])
        applied+=int(q["cnn_applied"]); ready_count+=int(q["ready_for_analysis"])
        if not replay: publish(q)
        now=time.monotonic()
        if now-last_print>=1:
            print(f"frames={count} UKF={valid} CNN={applied} ready={ready_count} {q['estimator_mode']} {q['reason']} {q['cnn_status']} state={q['mppi_state']}",flush=True)
            last_print=now
        return q
    try:
        if a.ros:
            import rclpy
            from std_msgs.msg import String
            rclpy.init()
            node=rclpy.create_node("br1_ukf_cnn_state")
            pub=node.create_publisher(String,a.topic,10)
        if a.live:
            sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            sock.bind(("127.0.0.1",0)); sock.settimeout(.05)
            cmd=[sys.executable,"-u","-m","ukf_cnn_state.live_dashboard","--port",str(sock.getsockname()[1]),
                 "--","--serial",a.serial]
            if a.drive: cmd+=["--drive"]
            publish(provider.invalid("WAITING_FOR_STM32",False),True)
            child=subprocess.Popen(cmd)
            while child.poll() is None:
                try:
                    raw,_=sock.recvfrom(65535)
                    row=json.loads(raw)
                    if isinstance(row,dict):
                        q=handle(row,False)
                        if q is not None: last_receive=time.monotonic()
                except (socket.timeout,json.JSONDecodeError,UnicodeError):
                    pass
                if time.monotonic()-last_receive>.15 and time.monotonic()-last_publish>=interval:
                    publish(provider.invalid("TELEMETRY_TIMEOUT",False))
                if a.frames and count>=a.frames: break
            if child.poll() not in (None,0): raise RuntimeError("V2 dashboard exited; check serial/ROS/port")
        else:
            rows=synthetic(a.frames or 400) if a.demo else read_rows(a.csv)
            last=None
            for row in rows:
                q=handle(row,True)
                if q is not None: last=q
                if a.frames and count>=a.frames: break
            publish(last if last is not None else provider.invalid("NO_SAMPLES"),True)
    except KeyboardInterrupt:
        pass
    finally:
        if child and child.poll() is None:
            child.terminate()
            try: child.wait(5)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        if sock: sock.close()
        if a.live:
            publish(provider.invalid("CLOSED",False),True)
        if node: node.destroy_node()
        if rclpy and rclpy.ok(): rclpy.shutdown()
    print(f"Processed={count} UKF={valid} CNN applied={applied} research ready={ready_count} output={a.output}",flush=True)
    return 0 if ready_count else 2

if __name__=="__main__": sys.exit(main())
