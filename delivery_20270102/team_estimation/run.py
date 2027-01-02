"""Independent read-only bridge of the team's December 12-state UKF+H16 CNN.
Never opens a serial port, publishes a control topic, or changes the balancing loop.
"""
import bootstrap
import sys
sys.path.insert(0,str(bootstrap.ROOT.parent / "integration"))
from common import Common
import argparse
import csv
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from collections import deque, Counter

import numpy as np
import est2
import frozen_stream as FS
import loader
import phys
import slope_live
import zero8
from hardware_logging.br25_live import unwrapped_time
from estimation.state_conventions import STATE_NAMES
from odom_position import OdomPosition
from h16 import create_model, check_parity

ROOT=bootstrap.ROOT.parent
CONFIG=bootstrap.R/"br1_ukf_cnn_roll010_20261214/scripts/configs_test.json"
FILE_RE=re.compile(r"wasd_(\d+)(?:_(\d+))?\.csv$")
MAX_ROW_AGE_NS=800_000_000
REQUIRED=set("""host_time_s sequence time_ms frame_time_us control_state odrive_status left_axis_error right_axis_error estimation_flags can_event_drops track_width_m imu_data_valid imu_sample_count imu_complete_us gx_dps gy_dps gz_dps ax_g ay_g az_g corrected_pitch_deg corrected_pitch_rate_dps filtered_pitch_deg pitch_zero_deg left_encoder_rx_us right_encoder_rx_us left_encoder_sequence right_encoder_sequence left_wheel_rate_rad_s right_wheel_rate_rad_s left_held_tx_us right_held_tx_us held_tau_left_nm held_tau_right_nm command_tau_left_nm command_tau_right_nm inner_q_w_dot_rad_s q_w_dot_ref_rad_s psi_dot_ref_rad_s""".split())

def epoch():
    return uuid.uuid4().int & 0x7fffffff

class Estimator:
    def __init__(self, backend):
        self.model=create_model(backend)
        print("H16 parity PASS, max abs error:",check_parity(self.model),flush=True)
        self.cfg=json.loads(CONFIG.read_text())["ukfcnn"]
        self.rw=phys.base_params().wheel_radius
        self.backend=backend
        self.sequence=0
        self.restarts=0
        self.reset("START")
    def reset(self, reason):
        self.F=None
        self.rs=FS.RowStream(7000)
        self.slope=slope_live.LiveSlope()
        slope_live.install_level(self.slope.at,self.cfg["model"]["com"])
        self.travel=est2.Travel(self.rw)
        self.buffer=deque(maxlen=3000)
        self.first=None
        self.last=None
        self.seg=None
        self.frame_epoch=epoch()
        self.restarts+=1
        self.reason=reason
        self.zero=None
        self.previous_calls=self.model.calls
        self.latest_model_mcu=None
    def base(self,reason,stamp=0):
        self.sequence+=1
        return dict(schema_version=1,source="br1_team_dec26_h16_shadow",sequence=self.sequence,
            frame_id="team_shadow_odom",frame_epoch=self.frame_epoch,filter_segment=self.seg,
            stamp_ns=stamp,clock="host_receive_estimate",clock_synchronized=False,
            diagnostic_only=True,replay=False,valid=False,control_ready=False,
            pose_transform_valid=False,estimate_valid=False,candidate_valid=False,
            reason=reason,cnn_status="WAIT",cnn_calls=self.model.calls,
            mppi_state=None,calibration_status="TEAM_FRAME_AND_CURRENT_ROBOT_UNVERIFIED",
            backend=self.backend,restarts=self.restarts)
    def update(self,row):
        if not REQUIRED.issubset(row):
            raise ValueError("CSV missing: "+", ".join(sorted(REQUIRED-row.keys())))
        host=int(float(row["host_time_s"])*1e9)
        now=time.time_ns()
        if not 0<=now-host<=MAX_ROW_AGE_NS:
            self.reason="CSV_STALE"
            return None
        t=unwrapped_time(row)
        # An inactive MCU or a real discontinuity invalidates the filter. Never
        # invent missing rows or use stale pose as a fresh output.
        if int(row["control_state"])!=3:
            if self.first is not None: self.reset("NOT_ACTIVE")
            self.reason="NOT_ACTIVE"
            return None
        if row.get("state_valid",1)!=1 or row.get("airborne_detected",0) or row.get("landing_recovery_active",0):
            if self.first is not None: self.reset("MCU_STATE_INVALID")
            self.reason="MCU_STATE_INVALID"
            return None
        if self.last is not None and not 0<t-self.last<=50000:
            self.reset("MCU_TIME_GAP")
        self.last=t
        self.first=t if self.first is None else self.first
        row=self.rs.convert(row)
        self.slope.row(row,t)
        self.travel.row(row,t)
        if self.F is None:
            self.buffer.append(row)
            # Team calibration: up to 10 s of ACTIVE standstill, or first
            # command with team's short-zero fallback. Prefer stationary start.
            if not self.slope.cmd and t-self.first<10_000_000:
                self.reason="STANDSTILL_ZERO_WAIT"
                return None
            self.zero=zero8.standstill_zero(list(self.buffer),self.rw)
            self.F=est2.New(self.cfg,self.zero["zero"],self.slope,self.model,fast=True)
            self.F.shadow.retain_covariance=True
            # Don't replay the entire 10s buffer into the live filter.
            warm=[b for b in self.buffer if unwrapped_time(b)>=t-300_000]
            self.buffer.clear()
        else:
            warm=[row]
        result=None
        for b in warm:
            before=self.F.shadow.counts["invalidated_segments"]
            old_calls=self.model.calls
            out=self.F.push(b)
            if self.F.shadow.counts["invalidated_segments"]!=before:
                self.reason=str(self.F.shadow.last_fault)
                self.F.residual_used=None
                self.latest_model_mcu=None
                result=None
                continue
            if self.model.calls>old_calls:
                self.latest_model_mcu=unwrapped_time(b)
            for o in out:
                if o["segment"]!=self.seg:
                    self.seg=o["segment"]
                    self.frame_epoch=epoch()
                    self.F.position=OdomPosition(self.rw)
                x=np.fromiter(o["state"].values(),float)
                px,py=self.F.xy(x,self.travel.at(o["time_mcu_us"]))
                lag=int(unwrapped_time(b)-o["time_mcu_us"])
                stamp=int(float(b["host_time_s"])*1e9)-lag*1000
                residual=self.F.residual_used
                # The team model's residual enters the numerical prediction;
                # require a recent actual inference, not merely loaded weights.
                cnn_live=(residual is not None and self.latest_model_mcu is not None
                          and 0<=unwrapped_time(b)-self.latest_model_mcu<=100000
                          and np.isfinite(residual).all())
                candidate=[float(px),float(py),float(x[7]),float(x[2]),float(x[8])]
                result=self.base("OK_SHADOW_CNN" if cnn_live else "UKF_ONLY_HISTORY_WAIT",stamp)
                result.update(estimate_valid=True,candidate_valid=bool(cnn_live),
                    cnn_status="APPLIED" if cnn_live else "HISTORY_WAIT",
                    cnn_residual_accel=np.asarray(residual).tolist() if cnn_live else None,
                    source_lag_us=lag,mc_stamp_us=int(o["time_mcu_us"]),
                    source_sequence=int(b["sequence"]),state_12=dict(zip(STATE_NAMES,x.tolist())),
                    covariance_diag=o["P_diag"],covariance_12=o.get("P"),
                    team_xy_m=[float(px),float(py)],x=float(px),y=float(py),
                    yaw=float(x[7]),v=float(x[2]),omega=float(x[8]),
                    pitch_gravity_rad=float(x[5]-x[3]*math.cos(x[7])),
                    slope_deg=float(self.slope.at(o["time_mcu_us"])),
                    candidate_mppi_state=candidate if cnn_live else None,
                    zero_source=str(self.zero.get("source")),zero_deg=float(self.zero["zero"]))
            if not out:
                self.reason=str(self.F.shadow.last_fault or "WAITING_FILTER_OUTPUT")
        if result:
            self.reason=result["reason"]
        return result

class Tail:
    """Read only current-session append rows, follow the recorder's rotation.
    Start at EOF, not old logs. A recorder restart is a new estimation epoch."""
    def __init__(self, path):
        self.request=path
        self.file=None
        self.path=None
        self.header=None
        self.session=None
    def newest(self):
        if self.request!="auto":
            return Path(self.request)
        items=[]
        for p in (ROOT/"runs").glob("wasd_*.csv"):
            m=FILE_RE.fullmatch(p.name)
            if m: items.append((int(m[1]),int(m[2] or 0),p))
        return max(items)[2] if items else None
    def switch(self,p):
        if self.file:self.file.close()
        m=FILE_RE.fullmatch(p.name)
        session=m[1] if m else str(p.resolve())
        rotation=self.session==session
        self.session=session; self.path=p
        self.file=p.open("r",encoding="utf-8",newline="")
        line=self.file.readline()
        if not line.endswith("\n"):
            self.file.close();self.file=None; self.path=None
            return False
        self.header=next(csv.reader([line]))
        if not REQUIRED.issubset(self.header):
            raise ValueError("CSV missing columns: "+", ".join(sorted(REQUIRED-set(self.header))))
        if not rotation:self.file.seek(0,os.SEEK_END)
        print("Following:",p, "(rotation)" if rotation else "(new session, from EOF)",flush=True)
        return not rotation
    def pump(self):
        p=self.newest()
        reset=False
        if p is None or not p.is_file():return False,[]
        # Drain unread data from existing file first, then follow newest rotation.
        if self.file is None: reset=self.switch(p)
        rows=[]
        if self.file:
            for _ in range(400):
                pos=self.file.tell(); line=self.file.readline()
                if not line.endswith("\n"):
                    self.file.seek(pos)
                    break
                values=next(csv.reader([line]))
                if len(values)!=len(self.header): raise ValueError("incomplete CSV schema row")
                rows.append({k:loader._num(v) for k,v in zip(self.header,values)})
            if not rows and p!=self.path: reset=self.switch(p)
        return reset,rows
    def close(self):
        if self.file:self.file.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",default="auto",help="auto follows newest wasd session and rotations; explicit file follows only that file")
    p.add_argument("--backend",choices=["tensorrt","numpy"],default="tensorrt")
    p.add_argument("--ros",action="store_true");p.add_argument("--topic",default="/br1/pose_ukf_cnn_team")
    p.add_argument("--output",type=Path,default=ROOT/"runs/team_ukf_cnn_latest.json")
    a=p.parse_args(); a.output.parent.mkdir(parents=True,exist_ok=True)
    est=Estimator(a.backend);tail=Tail(a.csv); common=Common()
    node=ctx=pub=common_pub=None
    if a.ros:
        import rclpy
        from std_msgs.msg import String
        rclpy.init();node=rclpy.create_node("br1_team_ukf_cnn_shadow")
        if a.topic in ("/br1/pose","/cmd_vel","/br1/pose_ukf"):raise ValueError("use independent diagnostic topic")
        pub=node.create_publisher(String,a.topic,50)
        common_pub=node.create_publisher(String,"/br1/pose_common_diagnostic",50)
    last_rx=last_publish=last_print=0.; latest=None; counts=Counter(); times=deque(maxlen=400)
    def emit(d):
        s=json.dumps(d,allow_nan=False)
        tmp=a.output.with_name(a.output.name+"."+str(os.getpid())+".tmp")
        tmp.write_text(s+"\n",encoding="utf-8");os.replace(tmp,a.output)
        if pub:
            pub.publish(String(data=s));rclpy.spin_once(node,timeout_sec=0)
    try:
        while True:
            new,rows=tail.pump()
            if new:
                est.reset("NEW_CSV_SESSION");latest=None;common.reset()
            for row in rows:
                start=time.perf_counter()
                if not 0<=time.time_ns()-int(float(row["host_time_s"])*1e9)<=MAX_ROW_AGE_NS:
                    counts["stale_rows"]+=1;continue
                last_rx=time.monotonic()
                common.add(row)
                result=est.update(row)
                times.append((time.perf_counter()-start)*1000)
                counts["rows"]+=1
                if result:
                    latest=result;counts["outputs"]+=1;counts["cnn_outputs"]+=int(result["candidate_valid"])
                    if common_pub:
                        common_pub.publish(String(data=json.dumps(common.convert(result,time.time_ns()),allow_nan=False)))
                elif est.reason not in ("WAITING_FILTER_OUTPUT",) and est.reason not in ("OK_SHADOW_CNN","UKF_ONLY_HISTORY_WAIT"):
                    latest=None
                    if common_pub: common_pub.publish(String(data=json.dumps(est.base(est.reason),allow_nan=False)))
            now=time.monotonic()
            if now-last_rx>.8:
                if est.first is not None:
                    est.reset("CSV_TIMEOUT")
                latest=None;est.reason="CSV_TIMEOUT"
            if now-last_publish>=.1:
                last_publish=now
                fresh=latest is not None and 0<=time.time_ns()-latest["stamp_ns"]<=MAX_ROW_AGE_NS
                d=dict(latest) if fresh else est.base("CSV_STALE" if latest else est.reason)
                d.update(rows=counts["rows"],outputs=counts["outputs"],cnn_outputs=counts["cnn_outputs"],stale_rows=counts["stale_rows"],
                         processing_p95_ms=float(np.percentile(times,95)) if times else None,
                         age_ms=(time.time_ns()-d["stamp_ns"])/1e6 if d["stamp_ns"] else None)
                emit(d)
                if common_pub and (not fresh or time.time_ns()-d["stamp_ns"]>300_000_000): common_pub.publish(String(data=json.dumps(est.base("COMMON_STALE"),allow_nan=False)))
            if now-last_print>=1:
                last_print=now
                print(est.reason,"rows",counts["rows"],"outputs",counts["outputs"],"CNN",counts["cnn_outputs"],"calls",est.model.calls,
                      "age_ms",round((time.time_ns()-latest["stamp_ns"])/1e6) if latest else "-",flush=True)
            if not rows:time.sleep(.002)
    except KeyboardInterrupt:pass
    finally:
        emit(est.base("CLOSED"));tail.close()
        if node:node.destroy_node();rclpy.shutdown()

if __name__=="__main__": main()
