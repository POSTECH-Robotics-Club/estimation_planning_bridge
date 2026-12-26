"""Simulation-only UDP state/command bridge; standard library only."""
import json, math, socket, time, uuid

class Bridge:
    def __init__(self, state_port=15001, command_port=15002):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(('127.0.0.1', command_port))
        self.sock.setblocking(False)
        self.target = ('127.0.0.1', state_port)
        self.epoch = uuid.uuid4().int & 0xffffffff
        self.seq = 0
        self.last_command = -1
        self.command = None
        self.received = 0
        self.latest_stamp = -1

    def receive(self, stamp):
        # Drain bounded queue; reject old, future, malformed and wrong-epoch commands.
        for _ in range(128):
            try:
                raw, _ = self.sock.recvfrom(8192)
            except BlockingIOError:
                break
            try:
                m = json.loads(raw)
                if m['schema_version'] != 1 or m['frame_epoch'] != self.epoch:
                    continue
                s, n = m['stamp_ns'], m['sequence']
                if type(s) is not int or type(n) is not int or n <= self.last_command:
                    continue
                if not 0 <= stamp-s <= 300_000_000:
                    continue
                v, w = float(m['v_cmd']), float(m['omega_cmd'])
                if not (math.isfinite(v) and math.isfinite(w)):
                    continue
                self.command = (s, max(-.06,min(.06,v)), max(-.45,min(.45,w)))
                self.last_command = n
                self.received = time.monotonic()
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
        if self.command and 0 <= stamp-self.command[0] <= 300_000_000 and time.monotonic()-self.received <= .3:
            return self.command[1:]
        return 0., 0.

    def publish(self, stamp, state, valid=True):
        packet = dict(schema_version=1, stamp_ns=stamp, sequence=self.seq,
                      frame_id='odom', frame_epoch=self.epoch, valid=valid,
                      clock='mujoco_sim', source='simulation_ground_truth', **state)
        try:
            raw = json.dumps(packet, allow_nan=False).encode()
        except (ValueError, TypeError):
            packet = {k:packet[k] for k in ('schema_version','stamp_ns','sequence','frame_id','frame_epoch','clock','source')}
            packet['valid'] = False
            raw = json.dumps(packet).encode()
        self.sock.sendto(raw, self.target)
        self.seq += 1

    def close(self):
        self.sock.close()
