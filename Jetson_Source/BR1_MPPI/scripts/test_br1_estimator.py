import csv
import json
import math
import socket
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from br1_estimator import Estimator,batch_stamps
from br1_state_fixture import synthetic,encode,DemoPort
from br1_state_io import Recorder,Output
from br1_dashboard import Panel,run,build_frame,protocol_self_test
from br1_wire_v4 import extract,row,CSV_COLUMNS

T=1_790_000_000_000_000_000

def step(e,i,**kw):
    return e.feed(synthetic(i,**kw),T+i*5_000_000)

class TestState(unittest.TestCase):
    def test_crc_resync(self):
        b=encode(synthetic(3))
        c=bytearray(b"noise"+b[:-1]+bytes([b[-1]^1])+b[:20])
        self.assertEqual(list(extract(c)),[])
        c.extend(b[20:]); p,=extract(c)
        d=dict(zip(CSV_COLUMNS,row(p,0)))
        self.assertEqual(d["sequence"],3)
        self.assertEqual(d["imu_init_stage"],4)
        self.assertEqual(d["odrive_status"],8)
        self.assertEqual(d["left_encoder_fresh"],1)
        self.assertAlmostEqual(d["corrected_pitch_deg"],1)
    def test_state_arc_wrap(self):
        e=Estimator()
        self.assertFalse(step(e,0)["valid"])
        for i in range(1,201): p=step(e,i)
        self.assertTrue(p["valid"])
        self.assertAlmostEqual(p["x"],.15*math.sin(.2),places=6)
        self.assertAlmostEqual(p["y"],.15*(1-math.cos(.2)),places=6)
        self.assertAlmostEqual(p["yaw"],.2)
        self.assertAlmostEqual(p["roll"],math.radians(2))
        self.assertAlmostEqual(p["pitch"],math.radians(1))
        self.assertAlmostEqual(p["v"],.03)
        self.assertAlmostEqual(p["omega"],.2)
        self.assertEqual(p["mcu_stamp_ns"],(2**32+900000)*1000)
        self.assertEqual(p["stamp_ns"],T+1000000000)
    def test_duplicate(self):
        e=Estimator();step(e,0);p=step(e,1)
        self.assertIsNone(step(e,1))
        self.assertEqual(step(e,2)["frame_epoch"],p["frame_epoch"])
    def test_invalid_hardware(self):
        for bad in (dict(control_state=1),dict(imu_data_valid=0),
                    dict(state_valid=0),dict(left_encoder_fresh=0),
                    dict(right_axis_error=1),dict(stop_reason=12),
                    dict(airborne_detected=1),dict(odrive_status=12),
                    dict(corrected_pitch_deg=float("nan"))):
            e=Estimator();step(e,0);p=step(e,1)
            q=step(e,2,**bad);self.assertFalse(q["valid"])
            self.assertNotEqual(q["frame_epoch"],p["frame_epoch"])
            self.assertIsNone(q["mppi_state"])
            self.assertFalse(step(e,3)["valid"])
            self.assertTrue(step(e,4)["valid"])
    def test_gap_and_jump(self):
        e=Estimator();step(e,0);p=step(e,1)
        self.assertFalse(step(e,20)["valid"])
        self.assertFalse(step(e,21)["valid"])
        self.assertTrue(step(e,22)["valid"])
        self.assertFalse(step(e,23,inner_q_w_rad=99)["valid"])
    def test_stale_roll(self):
        e=Estimator();step(e,0);step(e,1)
        for i in range(2,60): p=step(e,i,ax_g=2,az_g=1)
        self.assertTrue(p["estimate_valid"])
        self.assertFalse(p["valid"])
        self.assertIsNone(p["roll"])
        self.assertTrue(step(e,60)["valid"])
    def test_batch(self):
        e=Estimator(); rows=[synthetic(i) for i in range(10)]
        stamps=batch_stamps(rows,T+45_000_000)
        self.assertEqual(stamps,[T+i*5_000_000 for i in range(10)])
        for d,t in zip(rows,stamps): p=e.feed(d,t,T+45_000_000)
        self.assertTrue(p["valid"])
        self.assertEqual(p["stamp_ns"],T+45_000_000)
    def test_backlog(self):
        e=Estimator();step(e,0);step(e,1)
        p=e.feed(synthetic(2),T+10_000_000,T+200_000_000)
        self.assertFalse(p["valid"])
        self.assertIn("backlog",p["reason"])
    def test_csv(self):
        e=Estimator()
        with tempfile.TemporaryDirectory() as td:
            r=Recorder(td)
            for i in range(20):
                p=step(e,i);r.add(synthetic(i),p,"-","-","-",i*.005)
            r.close()
            with r.path.open() as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),20)
            self.assertEqual(rows[-1]["pose_valid"],"1")
            self.assertIn("odrive_left_torque_estimate_nm",rows[-1])
    def test_udp_and_stale(self):
        e=Estimator()
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1",0));s.settimeout(1)
            out=Output(ros=False,udp_port=s.getsockname()[1])
            try:
                t=time.time_ns()
                e.feed(synthetic(0),t-5_000_000)
                p=e.feed(synthetic(1),t)
                out.set(p,synthetic(1))
                d=json.loads(s.recv(65535))
                self.assertTrue(d["valid"])
                self.assertEqual(d["clock"],"br1_mcu_unwrapped")
                self.assertEqual(len(d["mppi_state"]),5)
                d=json.loads(s.recv(65535))
                self.assertFalse(d["valid"])
            finally:out.close()
    def test_readonly_loop(self):
        class Capture:
            error=None
            def __init__(self):self.items=[]
            def set(self,p,d=None):self.items.append(p)
        out=Capture();r=Recorder(".",enabled=False)
        run(DemoPort(),Panel(False),Estimator(),out,r,.2)
        self.assertTrue(any(p["valid"] for p in out.items))
        self.assertFalse(out.items[-1]["valid"])
    def test_wasd_protocol_and_deadlines(self):
        protocol_self_test()
        self.assertEqual(build_frame(0,0).hex(),"a50000a3")
        p=Panel(True)
        p.ready=p.live=True;p.key="W";p.updated=10.;p.deadline=10.16
        self.assertEqual(p.command(10.01),1)
        self.assertEqual(p.command(10.10),0)
        self.assertFalse(p.live)
        p.ready=p.live=True;p.key="W";p.updated=11.;p.deadline=11.16
        p.ready=False
        self.assertEqual(p.command(11.01),0)

if __name__=="__main__": unittest.main(verbosity=2)
