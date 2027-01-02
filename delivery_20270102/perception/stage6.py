"""Experimental observation-only evidence. No navigation authorization."""
import numpy as np
from fusion_demo import N,RES,transform,depth_points
from tracking_demo import EvidenceGrid,Tracker,cluster
from stage3 import header,validate

class ObservedGrid(EvidenceGrid):
    def __init__(self):
        super().__init__(); self.previous=None
    def ray_evidence(self, origin, endpoints):
        # Sample interior of measured rays; require coverage in every height bin.
        # A sampled ray is not a certified full cell volume: diagnostic only.
        bits=np.zeros((N,N),np.uint16)
        for end in np.asarray(endpoints)[::2]:
            if not np.isfinite(end).all(): continue
            d=end-origin; length=np.linalg.norm(d)
            if not .3<=length<=4.5: continue
            t=np.arange(.18,length-.04,.01)/length
            p=origin+t[:,None]*d
            ij=np.floor(p[:,:2]/RES).astype(int)-self.origin
            z=np.floor((p[:,2]-.04)/.04).astype(int)
            m=((ij>=0)&(ij<N)).all(axis=1)&(z>=0)&(z<9)
            i,j=ij[m].T; np.bitwise_or.at(bits,(j,i),np.left_shift(np.uint16(1),z[m].astype(np.uint16)))
        return bits==511
    def observe(self, hits, origin, depth, stamp):
        candidate=self.ray_evidence(origin,depth) if origin is not None else np.zeros((N,N),bool)
        # Two successive observations required, only if origin grid unchanged.
        repeated=candidate & self.previous[1] if self.previous is not None and np.array_equal(self.origin,self.previous[0]) else np.zeros_like(candidate)
        self.previous=(self.origin.copy(),candidate)
        # No full-volume calibration: downgrade contradicted occupied to unknown, never free.
        clear=repeated&(self.occ==100)
        self.occ[clear]=-1; self.seen[clear]=-1; self.mask[clear]=0
        super().update(hits,np.zeros_like(candidate),stamp)
        return candidate,clear

def moving_candidates(tracks):
    out=[]
    for t in tracks:
        P=np.asarray(t['covariance']); speed=np.hypot(t['vx'],t['vy']); sigma=np.sqrt(max(0,np.linalg.eigvalsh(P[2:,2:]).max()))
        if t['tracking_state']=='confirmed' and t['velocity_valid'] and t['radius']<.30 and speed-2*sigma>.08: out.append(t['id'])
    return out

class ObservationPipeline:
    def __init__(self): self.grid=ObservedGrid(); self.tracker=Tracker(); self.seq=0; self.epoch=None
    def update(self,stamp,pose,lp,dp,depth_origin=None,epoch=0):
        if self.epoch!=epoch: self.grid=ObservedGrid(); self.tracker=Tracker(); self.epoch=epoch
        self.grid.move(*pose[:2]); candidate,clear=self.grid.observe([(lp,1),(dp,2)],depth_origin,dp,stamp)
        tracks=self.tracker.update(cluster(np.vstack([lp,dp])),stamp); self.seq+=1
        s=self.grid.snapshot(stamp,self.seq); s.update(header(stamp,self.seq,False,epoch)); s['dynamic_id']=np.full((N,N),-1,np.int32)
        t=dict(header(stamp,self.seq,False,epoch),obstacles=tracks)
        h=dict(header(stamp,self.seq,False,epoch),lidar_valid=False,depth_valid=False,pose_transform_valid=False,tracking_valid=False,lidar_last_measurement_ns=None,depth_last_measurement_ns=None,error_code=2,simulation=False)
        validate(s,t,h,stamp)
        return s,t,h,dict(ray_candidate_cells=int(candidate.sum()),cleared_to_unknown=int(clear.sum()),moving_candidate_ids=moving_candidates(tracks))
