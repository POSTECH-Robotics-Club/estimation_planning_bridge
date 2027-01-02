"""Offline interface prototype. No motor commands. Synthetic evidence only."""
import argparse,json,time,os
from pathlib import Path
import numpy as np
from fusion_demo import simulate, RES,N
from tracking_demo import EvidenceGrid,Tracker,cluster

def header(stamp,seq,valid=True,epoch=0):
    return dict(schema_version=1,stamp_ns=int(stamp),sequence=int(seq),frame_id='odom',frame_epoch=epoch,valid=valid)

def cells(grid):
    x=(grid.origin[0]+np.arange(N)+.5)*RES; y=(grid.origin[1]+np.arange(N)+.5)*RES
    return np.meshgrid(x,y)

def synthetic_free(grid,pose,boxes,depth):
    # Oracle-assisted simulation: require observed ground and known empty vertical column.
    # Never use this with real sensor data: ground visibility alone is insufficient.
    free=np.zeros((N,N),bool); p=depth[np.isfinite(depth).all(axis=1)&(abs(depth[:,2])<.005)]
    ij=np.floor(p[:,:2]/RES).astype(int)-grid.origin; ij=ij[((ij>=0)&(ij<N)).all(axis=1)]; free[ij[:,1],ij[:,0]]=True
    X,Y=cells(grid)
    for lo,hi in boxes:
        free &= ~((X>=lo[0]-RES)&(X<=hi[0]+RES)&(Y>=lo[1]-RES)&(Y<=hi[1]+RES))
    return free

def dynamic_labels(grid,tracks,points,static_boxes,stamp):
    # Synthetic static geometry is used as an exclusion oracle. Only fresh hits labeled.
    out=np.full((N,N),-1,np.int32); X,Y=cells(grid); protected=np.zeros_like(out,bool)
    for lo,hi in static_boxes:
        protected |= (X>=lo[0]-.08)&(X<=hi[0]+.08)&(Y>=lo[1]-.08)&(Y<=hi[1]+.08)
    for t in tracks:
        if not t['velocity_valid'] or t['tracking_state']!='confirmed' or np.hypot(t['vx'],t['vy'])<.08: continue
        m=(grid.occ==100)&(grid.seen==stamp)&~protected&((X-t['x'])**2+(Y-t['y'])**2<=t['radius']**2)
        out[m&(out==-1)]=t['id']; protected |= m
    return out

def validate(s,tracks,health,now):
    for k,dtype in [('occupancy','int8'),('age_ms','uint16'),('observation_mask','uint8'),('dynamic_id','int32')]:
        a=s[k]; assert a.shape==(N,N) and a.dtype==np.dtype(dtype) and a.flags.c_contiguous,k
    assert np.isin(s['occupancy'],[-1,0,100]).all()
    assert s['frame_id']==tracks['frame_id']=='odom' and s['frame_epoch']==tracks['frame_epoch']==health['frame_epoch']
    assert s['schema_version']==tracks['schema_version']==1 and s['width']==s['height']==N and abs(s['resolution']-RES)<1e-8
    assert np.isfinite([s['origin_x'],s['origin_y']]).all() and s['origin_yaw']==0
    assert all(0<=now-int(a['stamp_ns'])<=300_000_000 for a in (s,tracks,health))
    ids={t['id'] for t in tracks['obstacles']}; assert set(np.unique(s['dynamic_id']))-{-1}<=ids
    assert np.all(s['occupancy'][s['dynamic_id']>=0]==100)
    assert not s['valid'] and not tracks['valid'] and not health['valid'] # offline only
    return True

def step(g,tr,k,start):
    t=k*.1; stamp=start+k*100_000_000; pose=(.2*np.sin(t*.3),0,.2*np.sin(t*.4),0,.06*np.sin(t)); y=.65*np.sin(t*.6)
    static=[(np.array([1.5,-.8,0]),np.array([1.65,.8,.4])),(np.array([.5,-.5,0]),np.array([.65,-.3,.1]))]; moving=(np.array([.8,y-.12,0]),np.array([1.04,y+.12,.4])); boxes=static+[moving]
    lp,dp,_=simulate(pose,boxes); g.move(*pose[:2]); free=synthetic_free(g,pose,boxes,dp); g.update([(lp,1),(dp,2)],free,stamp)
    points=np.vstack([lp,dp]); tracks=tr.update(cluster(points),stamp); s=g.snapshot(stamp,k); s.update(header(stamp,k,False)); s['dynamic_id']=dynamic_labels(g,tracks,points,static,stamp)
    msg=dict(header(stamp,k,False),obstacles=tracks); health=dict(header(stamp,k,False),lidar_valid=True,depth_valid=True,pose_transform_valid=True,tracking_valid=True,lidar_last_measurement_ns=stamp,depth_last_measurement_ns=stamp,error_code=1,simulation=True)
    validate(s,msg,health,stamp); return s,msg,health,pose

def publish(path,s,t,h):
    # Single atomic snapshot avoids mixed sequence across files. NPZ is offline IPC only.
    tmp=path.with_suffix('.tmp'); path.parent.mkdir(parents=True,exist_ok=True)
    with tmp.open('wb') as f: np.savez_compressed(f,**s,tracks_json=json.dumps(t),health_json=json.dumps(h))
    os.replace(tmp,path)

def receive(path):
    with np.load(path,allow_pickle=False) as f:
        s={k:f[k].item() if f[k].ndim==0 else f[k] for k in f.files if k not in ('tracks_json','health_json')}; t=json.loads(f['tracks_json'].item()); h=json.loads(f['health_json'].item())
    validate(s,t,h,s['stamp_ns']); return s,t,h

def main():
    p=argparse.ArgumentParser(); p.add_argument('--frames',type=int,default=100); p.add_argument('--gui',action='store_true'); p.add_argument('--output',type=Path,default=Path('runs/perception_stage3.npz')); a=p.parse_args(); g=EvidenceGrid(); tr=Tracker(); start=time.monotonic_ns()
    if a.gui:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from matplotlib.colors import ListedColormap
        fig,ax=plt.subplots(figsize=(7,7))
        def draw(k):
            s,t,h,pose=step(g,tr,k,start); publish(a.output,s,t,h); ax.clear(); ox,oy=s['origin_x'],s['origin_y']; ax.imshow(np.where(s['dynamic_id']>=0,3,np.where(s['occupancy']==100,2,np.where(s['occupancy']==0,1,0))).T,origin='lower',extent=[oy,oy+4,ox,ox+4],cmap=ListedColormap(['#777777','#eeeeee','#bb2222','#ffaa00']),vmin=0,vmax=3); ax.plot(pose[1],pose[0],'c^'); ax.set_xlim(oy+4,oy); ax.set_ylim(ox,ox+4); ax.set_title('Synthetic only: gray unknown / white free / red occupied / orange dynamic')
            for q in t['obstacles']: ax.text(q['y'],q['x'],str(q['id']),color='cyan')
        anim=FuncAnimation(fig,draw,frames=iter(range(a.frames)),init_func=lambda:None,interval=100,repeat=False,cache_frame_data=False); plt.show()
    else:
        for k in range(a.frames):
            s,t,h,_=step(g,tr,k,start); publish(a.output,s,t,h)
        s,t,h=receive(a.output); print('Validated offline snapshot:',s['sequence'], 'tracks:',len(t['obstacles']),'free:',np.sum(s['occupancy']==0),'dynamic:',np.sum(s['dynamic_id']>=0),'valid:',s['valid'])
if __name__=='__main__': main()
