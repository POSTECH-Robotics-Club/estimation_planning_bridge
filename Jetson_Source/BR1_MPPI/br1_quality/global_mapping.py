"""Odom hit history only. A new frame epoch starts a new map."""
import numpy as np

CELL = .05
SIZE = 400


class History:
    def __init__(self, limit=None):
        self.limit = limit
        self.epoch = None
        self.seq = self.stamp = -1
        self.path = []
        self.hits = np.zeros((SIZE, SIZE), bool)

    def update(self, s, now=None):
        epoch, seq, stamp = (int(s[k]) for k in ('frame_epoch', 'sequence', 'stamp_ns'))
        if now is not None and not 0 <= now-stamp <= 300_000_000:
            raise ValueError('stale or future timestamp')
        if stamp <= self.stamp or (epoch == self.epoch and seq <= self.seq):
            raise ValueError('duplicate or out-of-order frame')
        x, y, yaw, ox, oy = (float(s[k]) for k in
                              ('robot_x','robot_y','robot_yaw','origin_x','origin_y'))
        a = s['occupancy']
        if (str(s['frame_id']) != 'odom' or float(s['origin_yaw']) != 0
                or not np.isclose(float(s['resolution']), .02)
                or not np.isfinite([x,y,yaw,ox,oy]).all()
                or a.shape != (200,200) or not np.isin(a, [-1,0,100]).all()):
            raise ValueError('unsupported map')
        if epoch != self.epoch:
            self.hits.fill(False)
            self.path.clear()
            self.epoch = epoch
        self.seq, self.stamp = seq, stamp
        self.path.append((x,y))
        if self.limit and len(self.path)>self.limit: del self.path[:-self.limit]
        # Snapshot already uses odom. Avoid applying yaw a second time.
        r,c = np.nonzero(a == 100)
        i = np.floor((ox+(c+.5)*.02)/CELL + SIZE/2 + 1e-8).astype(int)
        j = np.floor((oy+(r+.5)*.02)/CELL + SIZE/2 + 1e-8).astype(int)
        inside = (i>=0)&(i<SIZE)&(j>=0)&(j<SIZE)
        self.hits[j[inside],i[inside]] = True
        return int((~inside).sum())


