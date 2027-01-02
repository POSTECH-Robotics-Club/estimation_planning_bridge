"""Text-only state display. Default owns STM32 and publishes live pose.
--dashboard: inspect existing dashboard's UDP stream, without opening STM32.
"""
import argparse
import json
import math
import socket
import sys
import time


def main():
    if "--dashboard" not in sys.argv[1:]:
        from br1_dashboard import main as dashboard
        # Read-only mode, never enable the keyboard or open a browser.
        if "--drive" in sys.argv:
            raise SystemExit("br1_text.py is read-only")
        sys.argv.extend(["--text","--no-web"])
        if "--once" in sys.argv:
            sys.argv.remove("--once")
            sys.argv.extend(["--duration","1"])
        if "--all" in sys.argv: sys.argv.remove("--all")
        if "--no-camera" in sys.argv: sys.argv.remove("--no-camera")
        dashboard()
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dashboard",action="store_true")
    p.add_argument("--interval",type=float,default=1.)
    p.add_argument("--state-port",type=int,default=15001)
    p.add_argument("--once",action="store_true")
    p.add_argument("--all",action="store_true",help="all fields are always displayed")
    p.add_argument("--no-camera",action="store_true",help="no camera is used")
    a=p.parse_args()
    if not math.isfinite(a.interval) or a.interval<.1:
        p.error("interval must be at least .1s")
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1",a.state_port))
        s.settimeout(.3)
        last=0.
        while True:
            try:
                data=json.loads(s.recv(65535))
                if time.monotonic()-last>=a.interval:
                    age=time.time_ns()-int(data["host_stamp_ns"])
                    if not 0<=age<=150_000_000:
                        data.update(valid=False,estimate_valid=False,pose_transform_valid=False,
                                    mppi_state=None,reason="stale UDP packet")
                    print(json.dumps(data,ensure_ascii=False,indent=2),flush=True)
                    last=time.monotonic()
                    if a.once:return
            except socket.timeout:
                print("No fresh UDP state — dashboard running?",flush=True)
                if a.once:return
            except (ValueError,KeyError,TypeError):
                continue


if __name__=="__main__":
    try: main()
    except KeyboardInterrupt: pass
