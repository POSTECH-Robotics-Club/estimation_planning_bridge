"""Generate an instrumented sibling of team's live.py; leave the original intact."""

from pathlib import Path
import argparse

p = argparse.ArgumentParser()
p.add_argument("live", type=Path)
p.add_argument("--port", type=int, default=47218)
a = p.parse_args()
if not 1024 <= a.port < 65536:
    p.error("invalid port")
s = a.live.read_text(encoding="utf-8")
anchor = "def log_out(o, row, done):"
end = "    io_ += 1"
if s.count(anchor) != 1 or s.count(end) != 1 or 'O["px"][io_]' not in s:
    raise SystemExit("Unknown live.py revision; no file generated")
s = s.replace(
    anchor,
    """_mppi_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_mppi_socket.setblocking(False)
""" + anchor,
)
s = s.replace(
    end,
    """    try:
        _m = {k:float(O[k][io_]) for k in ("t_us","seg","px","py","x7","x8","u_p","u_v")}
        _m["seg"] = (int(restarts) << 32) + int(_m["seg"])
        _m["arm"] = A.arm
        _m["active"] = bool(row["control_state"] == 3 and row.get("state_valid",0)==1
                            and not row.get("airborne_detected",1))
        _mppi_socket.sendto(json.dumps(_m,allow_nan=False).encode(),("127.0.0.1",PORT_NUMBER))
    except (KeyError, ValueError, TypeError, OverflowError, OSError):
        pass
""".replace("PORT_NUMBER", str(a.port)) + end,
)
dst = a.live.with_name("live_mppi.py")
compile(s, str(dst), "exec")
with dst.open("x", encoding="utf8") as f:
    f.write(s)
print(dst)
