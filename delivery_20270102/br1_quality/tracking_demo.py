"""Offline P2/P3 prototype; no hardware or motor commands."""
import numpy as np
from scipy.ndimage import label, binary_dilation
from scipy.optimize import linear_sum_assignment
from fusion_demo import Grid, simulate, RES, N
import time

class EvidenceGrid(Grid):
    def update(self, hits, free_cells, stamp, free_stamp=None):
        # free_cells must be independently certified full-height observations.
        free=np.asarray(free_cells,dtype=bool)
        if free.shape!=self.occ.shape: raise ValueError('free shape')
        self.occ[free]=0; self.seen[free]=stamp if free_stamp is None else free_stamp; self.mask[free]=6
        for points,bit in hits:
            self.add(points,bit,stamp)
            # Occupied evidence supersedes prior full-height free evidence.
            m=(self.occ==100)&(self.seen==stamp)&((self.mask&4)!=0)
            self.mask[m]=bit
        expired=(self.occ==0)&(stamp-self.seen>500_000_000)
        self.occ[expired]=-1; self.seen[expired]=-1; self.mask[expired]=0

class Tracker:
    def __init__(self): self.tracks={}; self.next_id=0; self.last=None
    def update(self, detections, stamp):
        dt=0 if self.last is None else (stamp-self.last)/1e9
        if self.last is not None and dt<=0: raise ValueError('nonmonotonic stamp')
        self.last=stamp; F=np.eye(4); F[0,2]=F[1,3]=dt; H=np.eye(4)[:2]; R=np.eye(2)*.02**2
        ids=list(self.tracks)
        for t in self.tracks.values():
            t['s']=F@t['s']; t['P']=F@t['P']@F.T+np.eye(4)*.01*dt
        matched=set()
        if ids and len(detections):
            D=np.linalg.norm(np.array([self.tracks[i]['s'][:2] for i in ids])[:,None,:]-np.array([d[:2] for d in detections])[None,:,:],axis=2)
            rows,cols=linear_sum_assignment(np.where(D<.35,D,1e6))
            for a,b in zip(rows,cols):
                if D[a,b]>=.35: continue
                t=self.tracks[ids[a]]; P=t['P']; K=P@H.T@np.linalg.inv(H@P@H.T+R); t['s']+=K@(np.array(detections[b][:2])-H@t['s']); A=np.eye(4)-K@H; t['P']=A@P@A.T+K@R@K.T; t['radius']=max(t['radius'],detections[b][2]); t['seen']=stamp; t['count']+=1; matched.add(b)
        for j,d in enumerate(detections):
            if j in matched: continue
            self.tracks[self.next_id]=dict(s=np.array([*d[:2],0.,0.]),P=np.diag([.04,.04,1.,1.]),radius=d[2],seen=stamp,count=1); self.next_id+=1
        self.tracks={i:t for i,t in self.tracks.items() if stamp-t['seen']<=700_000_000}
        return [dict(id=i,stamp_ns=stamp,last_observed_ns=t['seen'],x=t['s'][0],y=t['s'][1],vx=t['s'][2],vy=t['s'][3],radius=t['radius'],velocity_valid=t['count']>=3,tracking_state='coasting' if t['seen']<stamp else 'confirmed' if t['count']>=3 else 'tentative',covariance=t['P'].tolist()) for i,t in self.tracks.items()]

def cluster(points):
    p=points[np.isfinite(points).all(axis=1)&(points[:,2]>=.04)&(points[:,2]<=.4),:2]
    if not len(p): return []
    origin=np.floor(p.min(axis=0)/RES).astype(int)-2; ij=np.floor(p/RES).astype(int)-origin; shape=ij.max(axis=0)+3
    if np.prod(shape)>2_000_000: raise ValueError('cluster bounds')
    a=np.zeros(tuple(shape[::-1]),bool); a[ij[:,1],ij[:,0]]=True
    labels,n=label(binary_dilation(a,iterations=2)); ids=labels[ij[:,1],ij[:,0]]; out=[]
    for k in range(1,n+1):
        q=p[ids==k]
        if len(q)<3: continue
        c=(q.min(axis=0)+q.max(axis=0))/2; out.append((*c,max(.03,np.linalg.norm(q-c,axis=1).max()+RES)))
    return out

def main():
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from scipy.ndimage import distance_transform_edt
    import json
    g=EvidenceGrid(); tracker=Tracker(); fig,ax=plt.subplots(figsize=(7,7)); start=time.monotonic_ns()
    def draw(k):
        t=k*.1; stamp=start+k*100_000_000; pose=(.2*np.sin(t*.3),0,.2*np.sin(t*.4),0,.06*np.sin(t)); y=.65*np.sin(t*.6)
        boxes=[(np.array([.8,y-.12,0]),np.array([1.04,y+.12,.4])),(np.array([1.5,-.8,0]),np.array([1.65,.8,.4])),(np.array([.5,-.5,0]),np.array([.65,-.3,.1]))]
        lp,dp,_=simulate(pose,boxes); g.move(*pose[:2]); g.update([(lp,1),(dp,2)],np.zeros((N,N),bool),stamp); s=g.snapshot(stamp,k); tracks=tracker.update(cluster(np.vstack([lp,dp])),stamp)
        # No certified full-height free or dynamic-only ownership in this demo.
        s['dynamic_id']=np.full((N,N),-1,np.int32); s['valid']=False
        np.savez_compressed('perception_stage2_latest.npz',**s)
        with open('tracks_stage2.json','w') as f: json.dump(dict(schema_version=1,stamp_ns=stamp,sequence=k,frame_id='odom',frame_epoch=0,valid=False,obstacles=tracks),f,indent=2)
        ax.clear(); ox,oy=s['origin_x'],s['origin_y']; occ=s['occupancy']==100; d=distance_transform_edt(~occ)*RES if occ.any() else np.full(occ.shape,np.inf); cost=np.where(d<=.262132,254,np.where(d<.5,253*np.exp(-8*(d-.262132)),0)); ax.imshow(cost.T,origin='lower',extent=[oy,oy+4,ox,ox+4],cmap='inferno',vmin=0,vmax=254); ax.plot(pose[1],pose[0],'c^'); ax.set_xlim(oy+4,oy); ax.set_ylim(ox,ox+4); ax.set_title('Offline tracking / diagnostic map (not navigation valid)')
        for tr in tracks:
            ax.plot(tr['y'],tr['x'],'go'); ax.text(tr['y'],tr['x'],str(tr['id']),color='white'); ax.arrow(tr['y'],tr['x'],tr['vy']*.5,tr['vx']*.5,color='cyan',width=.005)
    anim=FuncAnimation(fig,draw,frames=iter(range(100000)),interval=100,repeat=False,cache_frame_data=False,init_func=lambda:None); plt.show()
if __name__=='__main__': main()
