"""Wrap the existing V2 dashboard without editing its source or control logic.
A bounded asynchronous telemetry tap sends all raw rows directly to localhost
for the separate estimation process. The estimation process cannot write to serial.
"""
import argparse
import json
import math
from pathlib import Path
import queue
import socket
import sys
import threading

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("--port",type=int,required=True)
    pa.add_argument("dashboard_args",nargs=argparse.REMAINDER)
    a=pa.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    import br1_dashboard as dash
    if not hasattr(dash,"Output") or not hasattr(dash,"Estimator"):
        raise RuntimeError("Require BR1 state-estimation V2 dashboard (Output, Estimator)")
    class TappedOutput(dash.Output):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.tap=queue.Queue(maxsize=64)
            self.tap_stop=threading.Event()
            self.tap_thread=threading.Thread(target=self._tap,daemon=True)
            self.tap_thread.start()

        def set(self,p,d=None):
            super().set(p,d)
            try: self.tap.put_nowait((p,d))
            except queue.Full:
                # Drop oldest rather than delay the serial loop.
                try: self.tap.get_nowait()
                except queue.Empty: pass
                try: self.tap.put_nowait((p,d))
                except queue.Full: pass

        def _tap(self):
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                sock.setblocking(False)
                while not self.tap_stop.is_set():
                    try: p,d=self.tap.get(timeout=.04)
                    except queue.Empty: continue
                    if d is None:
                        row={"invalid":p["reason"]}
                    else:
                        row={k:v if v is not None and math.isfinite(v) else None for k,v in d.items()}
                        x=p["mppi_state"] or [None]*5
                        row.update(dict(zip(("x_m","y_m","yaw_rad","v_m_s","omega_rad_s"),x)))
                        row.update(valid_odom=int(p["estimate_valid"]),pose_valid=int(p["valid"]),
                                   pose_stamp_ns=p["stamp_ns"],frame_epoch=p["frame_epoch"],roll_rad=p["roll"])
                    try:
                        sock.sendto(json.dumps(row,allow_nan=False,separators=(",",":")).encode(),
                                    ("127.0.0.1",a.port))
                    except (OSError,ValueError): pass

        def close(self):
            super().close()
            self.tap_stop.set()
            self.tap_thread.join(.3)

    dash.Output=TappedOutput
    sys.argv=[str(dash.__file__)]+(a.dashboard_args[1:] if a.dashboard_args[:1]==["--"] else a.dashboard_args)
    dash.main()

if __name__=="__main__": main()
