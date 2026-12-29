"""Read-only odom map review. No ROS, drive command, or planning output."""
import argparse
from pathlib import Path
import time
import numpy as np
from scipy.ndimage import distance_transform_edt

RADIUS = np.hypot(.15, .15) + .05
OUTER = RADIUS + (.50 - RADIUS) / 2
CELL = .05
SIZE = 400


class History:
    def __init__(self):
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
        # Snapshot already uses odom. Avoid applying yaw a second time.
        r,c = np.nonzero(a == 100)
        i = np.floor((ox+(c+.5)*.02)/CELL + SIZE/2 + 1e-8).astype(int)
        j = np.floor((oy+(r+.5)*.02)/CELL + SIZE/2 + 1e-8).astype(int)
        inside = (i>=0)&(i<SIZE)&(j>=0)&(j<SIZE)
        self.hits[j[inside],i[inside]] = True
        return int((~inside).sum())


def local(a):
    b = np.where(a == 0, 1, 0)
    if (a == 100).any():
        dist = distance_transform_edt(a != 100)*.02
        b[dist <= OUTER] = 2
        b[dist <= RADIUS] = 3
        b[a == 100] = 4
    return b


def draw(fig,h,s,clipped):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    fig.clear()
    colors = ['#374555','#eef2f6','#ffcf65','#df7845','#e23243']
    labels = ['Unknown','Free','Margin','Collision','Hit / history']
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)],
               loc='lower center', ncol=5)
    x,y,yaw = (float(s[k]) for k in ('robot_x','robot_y','robot_yaw'))
    ox,oy = float(s['origin_x']),float(s['origin_y'])
    for ax,b,ext,title in zip(fig.subplots(1,2),[local(s['occupancy']),h.hits*4],
            [[oy,oy+4,ox,ox+4],[-10,10,-10,10]],
            ['Local 4 m | 0.02 m/cell','Hit history 20 m | 0.05 m/cell']):
        ax.imshow(b.T,origin='lower',extent=ext,vmin=0,vmax=4,
                  cmap=ListedColormap(colors),interpolation='nearest')
        if title.startswith('Hit'):
            px,py = np.asarray(h.path).T
            ax.plot(py,px,color='#00e6dc',lw=1.6)
        length=(ext[1]-ext[0])*.055
        ax.arrow(y,x,length*np.sin(yaw),length*np.cos(yaw),color='#00e6dc',
                 width=length*.13,head_width=length*.6)
        ax.set(xlim=(ext[1],ext[0]),ylim=ext[2:],title=title,
               xlabel='Y left (m)',ylabel='X forward (m)')
        ax.grid(alpha=.15)
    fig.suptitle(f'DIAGNOSTIC ONLY   epoch {h.epoch}   seq {h.seq}   clipped hits {clipped}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs='*',type=Path)
    p.add_argument('--demo',action='store_true')
    p.add_argument('--live',type=Path)
    p.add_argument('--out',type=Path,default=Path('runs/review'))
    a=p.parse_args()
    if sum(map(bool,(a.demo,a.live,a.files))) != 1:
        p.error('choose --demo, --live FILE or chronological NPZ files')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a.out.mkdir(exist_ok=True,parents=True)
    fig=plt.figure(figsize=(11,6))
    h=History()
    def frames():
        if a.demo:
            from stage3 import step
            from tracking_demo import EvidenceGrid,Tracker
            g,tr=EvidenceGrid(),Tracker()
            for k in range(15):
                s,_,_,pose=step(g,tr,k,1_000_000_000)
                s.update(zip(('robot_x','robot_y','robot_yaw'),pose))
                yield s
        elif a.live:
            while True:
                with np.load(a.live, allow_pickle=False) as f:
                    if int(f['stamp_ns'])==h.stamp:
                        if time.time_ns()-h.stamp>300_000_000:
                            raise ValueError('stream stopped or stale')
                    else:
                        yield dict(f)
                time.sleep(.05)
        else:
            for path in a.files:
                with np.load(path,allow_pickle=False) as f:
                    yield dict(f)
    for s in frames():
        n=h.update(s,time.time_ns() if a.live else None)
        if a.live:
            draw(fig,h,s,n)
            fig.savefig(a.out/'temp.png')
            (a.out/'temp.png').replace(a.out/'map.png')
            print('seq',h.seq,'history cells',h.hits.sum(),flush=True)
    if not a.live:
        draw(fig,h,s,n)
        fig.savefig(a.out/'map.png')
        np.savez_compressed(a.out/'history.npz',hits=h.hits,path_xy=h.path,
                            resolution=CELL,origin_x=-10.,origin_y=-10.,
                            frame_epoch=h.epoch,sequence=h.seq,valid=False)
        print(a.out/'map.png',h.seq,h.hits.sum())


if __name__=='__main__':
    main()
