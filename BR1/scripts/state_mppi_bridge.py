"""Local state sender and command validator for simulation and non-actuating previews."""

import json, math, socket, time, uuid


class Bridge:
    def __init__(self, state_port=15001, command_port=15002):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", command_port))
        self.sock.setblocking(False)
        self.target = ("127.0.0.1", state_port)
        self.reset()

    def reset(self):
        self.epoch = uuid.uuid4().int & 0xFFFFFFFF
        self.seq = 0
        self.last_command = -1
        self.last_stamp = -1
        self.command = None
        self.clock = None
        self.sent = {}

    def receive(self, stamp):
        for _ in range(128):
            try:
                raw, _ = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
            except ConnectionResetError:
                continue
            try:
                m = json.loads(raw)
                if m["schema_version"] != 1 or m["frame_epoch"] != self.epoch:
                    continue
                if m.get("clock", "mujoco_sim") != self.clock:
                    continue
                t, n = m["stamp_ns"], m["sequence"]
                if (
                    type(t) != int
                    or type(n) != int
                    or n <= self.last_command
                    or t <= self.last_stamp
                ):
                    continue
                if t not in self.sent or not 0 <= stamp - t <= 300000000:
                    continue
                if time.monotonic() - self.sent[t] > 0.3:
                    continue
                v, w = m["v_cmd"], m["omega_cmd"]
                if not all(
                    type(x) in (float, int) and math.isfinite(x) for x in [v, w]
                ):
                    continue
                self.last_command = n
                self.last_stamp = t
                self.command = (max(-0.06, min(0.06, v)), max(-0.45, min(0.45, w)))
            except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
                continue
        if (
            self.command
            and self.last_stamp in self.sent
            and 0 <= stamp - self.last_stamp <= 300000000
            and time.monotonic() - self.sent[self.last_stamp] <= 0.3
        ):
            return self.command
        return 0.0, 0.0

    def publish(self, stamp, state, valid=True):
        self.clock = state.get("clock", "mujoco_sim")
        header = dict(
            schema_version=1,
            stamp_ns=stamp,
            sequence=self.seq,
            frame_id="odom",
            frame_epoch=self.epoch,
            clock=self.clock,
            valid=bool(valid),
        )
        msg = dict(state, **header)
        try:
            raw = json.dumps(msg, allow_nan=False).encode()
        except (TypeError, ValueError):
            msg = dict(header, valid=False, reason="bad state")
            raw = json.dumps(msg).encode()
        if msg["valid"]:
            self.sent[stamp] = time.monotonic()
            if len(self.sent) > 40:
                del self.sent[next(iter(self.sent))]
        else:
            self.sent.clear()
            self.command = None
        try:
            self.sock.sendto(raw, self.target)
        except (BlockingIOError, ConnectionResetError):
            pass
        self.seq += 1
        return msg

    def close(self):
        self.sock.close()
