"""Bounded, non-actuating output workers. No CSV reads in the live pose route."""
import csv
import json
import math
import queue
import shutil
import socket
import threading
import time
from pathlib import Path
from br1_wire_v4 import CSV_COLUMNS

EXTRA = ["tx_key","rx_key","applied_key","valid_odom","segment",
         "x_m","y_m","yaw_rad","v_m_s","omega_rad_s",
         "pose_stamp_ns","frame_epoch","roll_rad","pose_valid","pose_reason"]
FIELDS = EXTRA + CSV_COLUMNS


class Recorder:
    """Asynchronous full raw CSV. Drop/count records on backlog, never block serial."""
    def __init__(self, directory, enabled=True, log_hz=200, rotate_mib=64):
        self.enabled = enabled
        self.period = 0 if log_hz >= 200 else 1/log_hz
        self.max_size = rotate_mib*1024*1024
        self.root = Path(directory)
        self.base = f"wasd_{time.time_ns()}"
        self.q = queue.Queue(maxsize=2000)
        self.stop = threading.Event()
        self.dropped = 0
        self.error = None
        self.last = -1.0
        self.path = self.root/(self.base+".csv")
        self.thread = None
        if enabled:
            self.root.mkdir(parents=True,exist_ok=True)
            self.thread = threading.Thread(target=self._work,daemon=True)
            self.thread.start()

    def add(self, d, p, tx, rx, applied, now):
        if not self.enabled or self.error or now-self.last < self.period*.9:
            return
        self.last = now
        x = p["mppi_state"] or [None]*5
        values = [tx,rx,applied,int(p["estimate_valid"]),p["segment"],*x,
                  p["stamp_ns"],p["frame_epoch"],p["roll"],int(p["valid"]),p["reason"]]
        try:
            self.q.put_nowait(values + [d[k] for k in CSV_COLUMNS])
        except queue.Full:
            self.dropped += 1

    def _work(self):
        index = 0
        try:
            while True:
                self.path = self.root/(self.base+(f"_{index:03d}" if index else "")+".csv")
                if shutil.disk_usage(self.root).free < 256*1024*1024:
                    raise OSError("less than 256 MiB free; CSV recording stopped")
                with self.path.open("x",newline="",encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(FIELDS); f.flush()
                    check = time.monotonic()
                    while True:
                        try:
                            record = self.q.get(timeout=.01)
                            w.writerow(record)
                        except queue.Empty:
                            pass
                        if self.stop.is_set() and self.q.empty():
                            return
                        if time.monotonic()-check >= .02:
                            f.flush()
                            check = time.monotonic()
                            if f.tell() >= self.max_size:
                                break
                            if shutil.disk_usage(self.root).free < 256*1024*1024:
                                raise OSError("low disk space; CSV recording stopped")
                index += 1
        except Exception as e:
            self.error = str(e)
            print("CSV ERROR:", e, flush=True)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(3)
            if self.thread.is_alive():
                print("CSV flush timed out; pending rows may be lost",flush=True)


class Output:
    """Latest-only mailbox. DDS, UDP and terminal I/O cannot stall the serial loop."""
    def __init__(self, *, ros=True, udp_port=15001, text=False, demo=False, text_interval=1.0, topic="/br1/pose"):
        self.ros = ros
        self.udp_port = udp_port
        self.text = text
        self.text_interval = text_interval
        self.demo = demo
        self.topic = topic
        self.lock = threading.Lock()
        self.value = None
        self.version = 0
        self.error = None
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._work,daemon=True)
        self.thread.start()
        if not self.ready.wait(8):
            self.stop.set()
            raise RuntimeError("output initialization timed out")
        if self.error:
            raise RuntimeError(self.error)

    def set(self,p,d=None):
        with self.lock:
            self.value = (dict(p),dict(d) if d else None,time.monotonic())
            self.version += 1

    def _work(self):
        node = ctx = sock = executor = None
        try:
            if self.ros:
                import rclpy
                from rclpy.context import Context
                from rclpy.executors import SingleThreadedExecutor
                from rclpy.signals import SignalHandlerOptions
                from std_msgs.msg import String
                ctx=Context()
                rclpy.init(context=ctx,signal_handler_options=SignalHandlerOptions.NO)
                node=rclpy.create_node("br1_state_estimator",context=ctx)
                pub=node.create_publisher(String,self.topic,20)
                executor=SingleThreadedExecutor(context=ctx)
                executor.add_node(node)
            if self.udp_port:
                sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
                sock.setblocking(False)
            self.ready.set()
            last_version=-1
            last_send=last_text=0.0
            last_udp=0.
            while not self.stop.is_set():
                with self.lock:
                    value,version=self.value,self.version
                now=time.monotonic()
                if value and now-last_send>=.009:
                    p,d,received=value
                    age_ns=time.time_ns()-p["stamp_ns"]
                    stale = now-received>.1 or not 0<=age_ns<=150_000_000
                    if stale:
                        p=dict(p,valid=False,estimate_valid=False,pose_transform_valid=False,
                               reason="output stale",mppi_state=None)
                    if version!=last_version or (stale and now-last_send>.1):
                        payload=dict(p)
                        if self.demo:
                            payload.update(valid=False,estimate_valid=False,pose_transform_valid=False,
                                           replay=True,reason="synthetic demo; not live")
                        if node:
                            pub.publish(String(data=json.dumps(payload,allow_nan=False)))
                        if sock and now-last_udp>=.018:
                            # Preserve legacy odom vector ordering and MCU clock on the UDP monitor.
                            udp=dict(payload)
                            udp.update(valid=bool(payload["estimate_valid"]),
                                       stamp_ns=payload["mcu_stamp_ns"] or 0,
                                       host_stamp_ns=payload["stamp_ns"],
                                       clock="br1_mcu_unwrapped",
                                       sensors={k:v if math.isfinite(v) else None for k,v in d.items()} if d else {},
                                       tx_key=payload.get("tx_key"),applied_key=payload.get("applied_key"))
                            try:
                                sock.sendto(json.dumps(udp,allow_nan=False).encode(),("127.0.0.1",self.udp_port))
                            except (BlockingIOError,ConnectionResetError):
                                pass
                            last_udp=now
                        last_version=version
                        last_send=now
                    if now-last_text>=self.text_interval:
                        if self.text:
                            raw={k:v if math.isfinite(v) else None for k,v in d.items()} if d else {}
                            print(json.dumps(dict(p,raw=raw),allow_nan=False),flush=True)
                        else:
                            vals=p["mppi_state"]
                            print("POSE", "VALID" if p["valid"] else "INVALID",
                                  f"epoch={p['frame_epoch']} seq={p['sequence']} age={age_ns/1e6:.1f}ms",
                                  "x/y/yaw/v/w="+str([round(x,4) for x in vals] if vals else None),
                                  p["reason"],"Hz="+str(round(p.get("rx_hz",0),1)),
                                  "ctrl/ODrive/IMU="+str([p.get("sensor_health",{}).get(k) for k in ("control_state","odrive_status","imu_data_valid")]),
                                  "pitch="+str(round(math.degrees(p["pitch"]),3) if p.get("pitch") is not None else None),flush=True)
                        last_text=now
                if node:
                    executor.spin_once(timeout_sec=0)
                self.stop.wait(.002)
        except Exception as e:
            self.error=f"state output: {type(e).__name__}: {e}"
            print(self.error,flush=True)
        finally:
            self.ready.set()
            if sock: sock.close()
            if executor: executor.shutdown()
            if node: node.destroy_node()
            if ctx and ctx.ok(): ctx.shutdown()

    def close(self):
        # Give the subscriber a final invalid marker, if possible.
        with self.lock:
            value=self.value
        if value:
            self.set(dict(value[0],valid=False,estimate_valid=False,pose_transform_valid=False,
                          mppi_state=None,reason="closed"))
            time.sleep(.055)
        self.stop.set()
        self.thread.join(2)
