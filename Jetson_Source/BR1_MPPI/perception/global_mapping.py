import time
import threading
import numpy as np

class GlobalMap:

    def __init__(self):
        self.res = 0.05
        self.size = 400
        self.ox = -10.0
        self.oy = -10.0

        self.grid = np.full(
            (self.size, self.size),
            -1, dtype=np.int8
        )

        self.path = []
        self.pose = None
        self.local_bounds = None
        self.epoch = None
        self.last_key = None
        self.stamp = 0
        self.lock = threading.Lock()

    def update(self, d):

        stamp = int(d["stamp_ns"].item())
        epoch = int(d["frame_epoch"].item())
        seq = int(d["sequence"].item())

        age = (time.time_ns() - stamp) / 1e6

        if not 0 <= age <= 300:
            return

        key = (epoch, seq, stamp)

        if key == self.last_key:
            return

        x = float(d["robot_x"].item())
        y = float(d["robot_y"].item())
        yaw = float(d["robot_yaw"].item())

        ox = float(d["origin_x"].item())
        oy = float(d["origin_y"].item())
        res = float(d["resolution"].item())

        occ = d["occupancy"]

        j, i = np.where(occ == 100)

        wx = ox + (i + 0.5) * res
        wy = oy + (j + 0.5) * res

        gx = np.floor(
            (wx-self.ox)/self.res
        ).astype(int)

        gy = np.floor(
            (wy-self.oy)/self.res
        ).astype(int)

        inside = (
            (gx >= 0) & (gx < self.size) &
            (gy >= 0) & (gy < self.size)
        )

        with self.lock:

            if epoch != self.epoch:
                self.grid.fill(-1)
                self.path.clear()
                self.epoch = epoch

            self.grid[gy[inside], gx[inside]] = 100

            self.pose = [x, y, yaw]

            self.local_bounds = [
                ox, oy,
                occ.shape[1]*res,
                occ.shape[0]*res
            ]

            if not self.path or np.hypot(
                x-self.path[-1][0],
                y-self.path[-1][1]
            ) >= 0.03:

                self.path.append([x,y])

                if len(self.path) > 20000:
                    self.path = self.path[-20000:]

            self.last_key = key
            self.stamp = stamp

    def snapshot(self):

        with self.lock:

            j,i = np.where(self.grid == 100)

            return {
                "size": self.size,
                "resolution": self.res,
                "origin_x": self.ox,
                "origin_y": self.oy,
                "occupied_x": i.tolist(),
                "occupied_y": j.tolist(),
                "path": self.path.copy(),
                "pose": self.pose,
                "local_bounds": self.local_bounds,
                "epoch": self.epoch,
                "age_ms": (
                    time.time_ns()-self.stamp
                )/1e6 if self.stamp else None
            }

    def run(self, source):

        while True:

            try:
                with np.load(
                    source, allow_pickle=False
                ) as f:
                    self.update(f)

            except (OSError, ValueError, KeyError):
                pass

            time.sleep(0.1)
