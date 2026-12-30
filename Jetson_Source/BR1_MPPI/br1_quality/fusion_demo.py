"""Offline P1/P2 prototype. No motor or hardware access. SI, odom axes."""
import numpy as np
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import time
RES=.02; N=200; WHEEL=.05855
LIDAR=np.array([.0009,-.0016,.265]); DEPTH=np.array([.0255,.0175,.0205])
OPT=np.array([[0,0,1],[-1,0,0],[0,-1,0]])
def rot(r,p,y):
    a,b=np.cos(r),np.sin(r); c,d=np.cos(p),np.sin(p); e,f=np.cos(y),np.sin(y)
    return np.array([[e,-f,0],[f,e,0],[0,0,1]])@np.array([[c,0,d],[0,1,0],[-d,0,c]])@np.array([[1,0,0],[0,a,-b],[0,b,a]])
def transform(points,translation,pose):
    x,y,yaw,roll,pitch=pose
    return (points+translation)@rot(roll,pitch,yaw).T+[x,y,WHEEL]
def depth_points(image,fx,fy,cx,cy):
    stride = 2
    z = image[::stride, ::stride]
    v, u = np.indices(z.shape)
    v = v * stride
    u = u * stride
    m = np.isfinite(z)&(z>=.3)&(z<=3)
    return np.column_stack(((u[m]-cx)*z[m]/fx,(v[m]-cy)*z[m]/fy,z[m]))@OPT.T
def raycast(origin,directions,boxes):
    # Ray/AABB intersections, plus ground plane; directions need not be normalized.
    best=np.full(len(directions),np.inf)
    for lo,hi in boxes:
        with np.errstate(divide='ignore',invalid='ignore'):
            a=(lo-origin)/directions; b=(hi-origin)/directions
        parallel=np.abs(directions)<1e-12
        outside=np.any(parallel&((origin<lo)|(origin>hi)),axis=1)
        near=np.max(np.where(parallel,-np.inf,np.minimum(a,b)),axis=1)
        far=np.min(np.where(parallel,np.inf,np.maximum(a,b)),axis=1)
        good=(far>=np.maximum(near,0))&(near>0)&~outside
        best=np.minimum(best,np.where(good,near,np.inf))
    with np.errstate(divide='ignore',invalid='ignore'): ground=-origin[2]/directions[:,2]
    return np.minimum(best,np.where((directions[:,2]<0)&(ground>0),ground,np.inf))
class Grid:
    def __init__(self):
        self.origin=None; self.occ=np.full((N,N),-1,np.int8); self.seen=np.full((N,N),-1,np.int64); self.mask=np.zeros((N,N),np.uint8)
    def move(self,x,y):
        origin=np.floor(np.array([x,y])/RES).astype(int)-N//2
        if self.origin is not None:
            dx,dy=origin-self.origin
            for a,fill in [(self.occ,-1),(self.seen,-1),(self.mask,0)]:
                old=a.copy(); a.fill(fill)
                if abs(dx)<N and abs(dy)<N:
                    x0,x1=max(0,-dx),min(N,N-dx); y0,y1=max(0,-dy),min(N,N-dy)
                    a[y0:y1,x0:x1]=old[y0+dy:y1+dy,x0+dx:x1+dx]
        self.origin=origin
    def add(self,points,bit,stamp):
        m=np.isfinite(points).all(axis=1)&(points[:,2]>=.04)&(points[:,2]<=.4)
        p=points[m]; ij=np.floor(p[:,:2]/RES).astype(int)-self.origin
        ij=ij[((ij>=0)&(ij<N)).all(axis=1)]; i,j=ij.T
        self.occ[j,i]=100; self.seen[j,i]=stamp; self.mask[j,i]|=bit
    def snapshot(self,stamp,seq):
        age=np.where((self.seen<0)|((stamp-self.seen)//1000000>65534),65535,np.clip((stamp-self.seen)//1000000,0,65534)).astype(np.uint16)
        mask=self.mask.copy(); mask[(self.seen>=0)&(self.seen<stamp)]|=8
        return dict(occupancy=self.occ.copy(),age_ms=age,observation_mask=mask,origin_x=self.origin[0]*RES,origin_y=self.origin[1]*RES,resolution=RES,width=N,height=N,origin_yaw=0.,schema_version=1,stamp_ns=stamp,sequence=seq,frame_id='odom',frame_epoch=0,valid=True)
def simulate(pose,boxes):
    x,y,yaw,r,p=pose; R=rot(r,p,yaw); base=np.array([x,y,WHEEL]); a=np.linspace(-np.pi,np.pi,610,endpoint=False); raw=np.column_stack((np.cos(a),np.sin(a),np.zeros(len(a))))
    # physical mounting -90 degrees; same correction applied to raw rays on reception
    mount=rot(0,0,-np.pi/2); dirs=raw@mount.T
    ranges=raycast(base+R@LIDAR,dirs@R.T,boxes); good=np.isfinite(ranges)&(ranges>=.1)&(ranges<=5)
    lp=transform(dirs[good]*ranges[good,None],LIDAR,pose)
    h,w=120,160; fx=fy=85.; cx=(w-1)/2; cy=(h-1)/2; v,u=np.indices((h,w)); optical=np.stack(((u-cx)/fx,(v-cy)/fy,np.ones_like(u)),axis=-1)
    z=raycast(base+R@DEPTH,optical.reshape(-1,3)@OPT.T@R.T,boxes).reshape(h,w)
    dp=transform(depth_points(z,fx,fy,cx,cy),DEPTH,pose)
    return lp,dp,z

def main():
    rng=np.random.default_rng(42); grid=Grid(); seq=0
    def scene():
        return [(np.array([.7,-.15,0]),np.array([.95,.15,.10])),(np.array([1.25,.35,0]),np.array([1.5,.65,.4]))]+[(np.array([x,y,0]),np.array([x+.18,y+.18,h])) for x,y,h in zip(rng.uniform(-1.8,1.5,8),rng.uniform(-1.8,1.5,8),rng.choice([.05,.15,.4],8)) if np.hypot(x,y)>.5]
    boxes=scene(); fig,axes=plt.subplots(1,3,figsize=(13,5)); fig.subplots_adjust(bottom=.24)
    sliders=[Slider(fig.add_axes([.15,.16-i*.045,.65,.025]),label,lo,hi,valinit=0) for i,(label,lo,hi) in enumerate([('X (m)',-.8,.8),('Yaw (deg)',-180,180),('Pitch (deg)',-20,20)])]
    def draw(_=None):
        nonlocal seq
        pose=(sliders[0].val,0,np.deg2rad(sliders[1].val),0,np.deg2rad(sliders[2].val)); lp,dp,z=simulate(pose,boxes); stamp=time.monotonic_ns(); grid.move(*pose[:2]); grid.add(lp,1,stamp); grid.add(dp,2,stamp); seq+=1; s=grid.snapshot(stamp,seq)
        for ax in axes: ax.clear()
        for ax,pts,title in [(axes[0],lp,'LiDAR hits'),(axes[1],dp,'Depth hits')]:
            p=pts[(pts[:,2]>=.04)&(pts[:,2]<=.4)]; ax.scatter(p[:,1],p[:,0],s=3); ax.set_title(title)
        occ=s['occupancy']==100; d=distance_transform_edt(~occ)*RES if occ.any() else np.full(occ.shape,np.inf); cost=np.where(d<=.262132,254,np.where(d<.5,253*np.exp(-8*(d-.262132)),0)); cost=np.where(occ,254,cost); ox,oy=s['origin_x'],s['origin_y']; axes[2].imshow(cost.T,origin='lower',extent=[oy,oy+4,ox,ox+4],cmap='inferno',vmin=0,vmax=254); axes[2].set_title('Diagnostic inflation (not MPPI input)')
        for ax in axes:
            ax.set_xlim(oy+4,oy); ax.set_ylim(ox,ox+4); ax.set_aspect('equal'); ax.set_xlabel('odom Y (m)'); ax.set_ylabel('odom X (m)'); ax.set_xticks(np.arange(np.ceil(oy*2)/2,oy+4,.5)); ax.set_yticks(np.arange(np.ceil(ox*2)/2,ox+4,.5)); ax.grid(alpha=.2); ax.plot(pose[1],pose[0],'c^')
        fig.canvas.draw_idle(); np.savez_compressed('perception_latest.npz',**s)
    def reset(_):
        nonlocal boxes,grid
        boxes=scene(); grid=Grid(); draw()
    button=Button(fig.add_axes([.83,.08,.13,.06]),'New scene'); button.on_clicked(reset)
    for s in sliders:s.on_changed(draw)
    draw(); plt.show()
if __name__=='__main__': main()
