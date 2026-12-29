import argparse, zipfile, io
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

def load(path):
    with zipfile.ZipFile(path) as z:
        def read(name): return z.read(next(n for n in z.namelist() if n.replace('\\','/').split('/')[-1]==name))
        s=pd.read_csv(io.BytesIO(read('lidar_scans.csv'))); a=pd.read_csv(io.BytesIO(read('stm32_telemetry.csv'))); r=np.load(io.BytesIO(read('lidar_ranges.npy')))
    return s,a,r

def attitude(a,base):
    t=(a.recv_wall_ns.to_numpy(dtype=np.int64)-base)*1e-9
    ax,ay,az=a[['ax_g','ay_g','az_g']].to_numpy().T
    gx,gy=np.deg2rad(a[['gx_dps','gy_dps']].to_numpy()).T
    acc=np.column_stack((np.arctan2(ay,az),np.arctan2(-ax,np.hypot(ay,az))))
    q=acc.copy()
    for i in range(1,len(t)):
        dt=t[i]-t[i-1]
        if 0<dt<.1:
            w=np.exp(-dt/.5) if abs(np.linalg.norm([ax[i],ay[i],az[i]])-1)<.15 else 1.
            q[i]=w*(q[i-1]+dt*np.array([gx[i],gy[i]]))+(1-w)*acc[i]
    return t,q

def frame(s,r,t,q,base):
    ang=s.angle_min+np.arange(len(r))*s.angle_increment
    ts=(int(s.stamp_ns)-base)*1e-9+np.arange(len(r))*s.time_increment
    ok=np.isfinite(r)&(r>=s.range_min)&(r<=min(s.range_max,5))&(ts>=t[0])&(ts<=t[-1])
    r=r[ok]; ang=ang[ok]; ts=ts[ok]
    roll,pitch=[np.interp(ts,t,q[:,i]) for i in range(2)]
    raw=np.column_stack((r*np.cos(ang),r*np.sin(ang)))
    x,y,z=raw[:,0]+.0009,raw[:,1]-.0016,.265
    y1=np.cos(roll)*y-np.sin(roll)*z; z1=np.sin(roll)*y+np.cos(roll)*z
    x1=np.cos(pitch)*x+np.sin(pitch)*z1; z2=-np.sin(pitch)*x+np.cos(pitch)*z1+.05855
    pts=np.column_stack((x1,y1,z2)); hit=pts[(z2>=.04)&(z2<=.4)]
    # Conservative endpoint-only local map: unobserved cells remain unknown.
    occ=np.full((200,200),-1,np.int8)
    ij=np.floor((hit[:,:2]+2)/.02).astype(int); ij=ij[((ij>=0)&(ij<200)).all(axis=1)]
    occ[ij[:,1],ij[:,0]]=100
    cost=np.full(occ.shape,255,np.uint8)
    if len(ij):
        d=distance_transform_edt(occ!=100)*.02
        cost[d<=.2465]=254
        m=(d>.2465)&(d<=.4);cost[m]=np.maximum(1,np.rint(253*np.exp(-10*(d[m]-.2465)))).astype(np.uint8)
    return raw,pts,hit,occ,cost

def main():
    p=argparse.ArgumentParser();p.add_argument('zip');p.add_argument('--save');args=p.parse_args()
    s,a,r=load(args.zip);base=int(a.recv_wall_ns.iloc[0]);t,q=attitude(a,base)
    fig,ax=plt.subplots(1,3,figsize=(14,5));fig.subplots_adjust(bottom=.2)
    def draw(i):
        i=int(i); raw,pts,hit,occ,cost=frame(s.iloc[i],r[i],t,q,base)
        for x in ax:x.clear();x.set_aspect('equal');x.set_xlim(-2,2);x.set_ylim(-2,2)
        ax[0].scatter(*raw.T,s=2);ax[0].set_title('Raw scan')
        ax[1].scatter(pts[:,0],pts[:,1],s=2,c='gray');ax[1].scatter(hit[:,0],hit[:,1],s=3,c='tab:red');ax[1].set_title('Tilt corrected / obstacle band')
        from matplotlib.colors import ListedColormap, BoundaryNorm
        ax[2].imshow(cost,origin='lower',extent=(-2,2,-2,2),cmap=ListedColormap(['gold','red','gray']),norm=BoundaryNorm([0,254,255,256],3));ax[2].set_title('Local cost / unknown gray')
        for x in ax:x.plot(0,0,'b+');x.set_xlabel('x [m]');x.set_ylabel('y [m]')
        fig.suptitle(f'Scan {i+1}/{len(s)} | obstacle returns {len(hit)} | provisional time alignment');fig.canvas.draw_idle()
    slider=Slider(fig.add_axes([.2,.06,.6,.04]),'Scan',0,len(s)-1,valinit=0,valstep=1);slider.on_changed(draw);draw(0)
    if args.save:fig.savefig(args.save,dpi=140)
    else:plt.show()
if __name__=='__main__':main()
