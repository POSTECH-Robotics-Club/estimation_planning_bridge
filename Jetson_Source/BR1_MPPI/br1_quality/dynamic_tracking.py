"""Conservative experimental motion candidates in odom; never drives BR1."""
from collections import deque
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import label, binary_dilation
from fusion_demo import RES,N

SPEED_THRESHOLD = .08
ASSOCIATION_M = .35
COAST_NS = 700_000_000
HISTORY_NS = 800_000_000
MAX_GAP_NS = 350_000_000
MAX_MOVING_RADIUS = .60
MIN_DISPLACEMENT = .04

def cluster_cells(points):
    p=points[np.isfinite(points).all(axis=1)&(points[:,2]>=.04)&(points[:,2]<=.4),:2]
    if not len(p): return [],[]
    ij=np.floor(p/RES).astype(int)
    origin=ij.min(axis=0)-2; local=ij-origin; shape=local.max(axis=0)+3
    if np.prod(shape)>2_000_000: raise ValueError('cluster bounds')
    a=np.zeros(tuple(shape[::-1]),bool); a[local[:,1],local[:,0]]=True
    labs,n=label(binary_dilation(a,iterations=2))
    ids=labs[local[:,1],local[:,0]]
    det=[]; cells=[]
    for k in range(1,n+1):
        q=p[ids==k]
        if len(q)<3: continue
        center=(q.min(axis=0)+q.max(axis=0))/2
        det.append((*center,max(.03,np.linalg.norm(q-center,axis=1).max()+RES)))
        cells.append(np.unique(ij[ids==k],axis=0))
    return det,cells

def transition(dt):
    F=np.eye(4); F[0,2]=F[1,3]=dt
    G=np.array([[dt*dt/2,0],[0,dt*dt/2],[dt,0],[0,dt]])
    return F, .8**2*(G@G.T)

def predicted(t,stamp):
    F,Q=transition((stamp-t['stamp'])/1e9)
    return F@t['state'], F@t['P']@F.T+Q

class SensorTracker:
    """One independent observation stream. No repeated held or extrapolated detections."""
    def __init__(self,source,offset):
        self.source=source; self.offset=offset; self.next_id=0
        self.tracks={}; self.last=None; self.observed={}

    def observe(self,points,stamp):
        stamp=int(stamp)
        if self.last is not None and stamp<=self.last: return
        self.last=stamp
        self.tracks={i:t for i,t in self.tracks.items() if stamp-t['stamp']<=COAST_NS}
        detections,cells=cluster_cells(points)
        det=np.asarray(detections,float).reshape(-1,3)
        self.observed={}
        ids=list(self.tracks); matches=set()
        if ids and len(det):
            forecasts=[predicted(self.tracks[i],stamp) for i in ids]
            d=np.linalg.norm(np.array([p[0][:2] for p in forecasts])[:,None]-det[None,:,:2],axis=2)
            oldr=np.array([self.tracks[i]['last_radius'] for i in ids])[:,None]
            shape=np.abs(oldr-det[None,:,2])
            allowed=(d<ASSOCIATION_M)&(shape<np.maximum(.12,.5*np.maximum(oldr,det[None,:,2])))
            rows,cols=linear_sum_assignment(np.where(allowed,d+.25*shape,1e6))
            H=np.eye(4)[:2]; R=np.eye(2)*.035**2
            for a,b in zip(rows,cols):
                if not allowed[a,b]: continue
                t=self.tracks[ids[a]]
                state,P=forecasts[a]
                K=np.linalg.solve(H@P@H.T+R,H@P).T
                A=np.eye(4)-K@H
                if stamp-t['stamp']>MAX_GAP_NS: t['history'].clear()
                t.update(state=state+K@(det[b,:2]-H@state),P=A@P@A.T+K@R@K.T,
                         stamp=stamp,last_radius=float(det[b,2]))
                self.record(t,det[b],stamp)
                self.observed[ids[a]]=cells[b]
                matches.add(b)
        for j,o in enumerate(det):
            if j in matches: continue
            t=dict(state=np.array([*o[:2],0.,0.]),P=np.diag([.035**2,.035**2,.5**2,.5**2]),
                   stamp=stamp,last_radius=float(o[2]),history=deque(),moving=False)
            self.record(t,o,stamp)
            self.tracks[self.offset+self.next_id]=t
            self.observed[self.offset+self.next_id]=cells[j]
            self.next_id+=1

    def record(self,t,obs,stamp):
        hist=t['history']; hist.append((stamp,obs.copy()))
        while hist and stamp-hist[0][0]>HISTORY_NS: hist.popleft()
        t['radius']=max(float(o[2]) for _,o in hist)
        t['velocity_valid']=len(hist)>=3 and stamp-hist[0][0]>=180_000_000
        displacement=obs[:2]-hist[0][1][:2]
        dt=(stamp-hist[0][0])/1e9
        speed=float(np.linalg.norm(t['state'][2:]))
        # Suppress wall/cluster changes and centroid jitter. This is not semantic classification.
        travel=sum(np.linalg.norm(b[1][:2]-a[1][:2]) for a,b in zip(hist,list(hist)[1:]))
        coherent=travel>0 and np.linalg.norm(displacement)>=.65*travel
        t['moving']=bool(t['velocity_valid'] and t['radius']<=MAX_MOVING_RADIUS
            and speed>=SPEED_THRESHOLD and dt>0 and np.linalg.norm(displacement)>=MIN_DISPLACEMENT
            and np.linalg.norm(displacement)/dt>=SPEED_THRESHOLD and coherent
            and np.dot(displacement,t['state'][2:])>0)

    def snapshot(self,stamp):
        self.tracks={i:t for i,t in self.tracks.items() if 0<=stamp-t['stamp']<=COAST_NS}
        output=[]
        for i,t in self.tracks.items():
            age=stamp-t['stamp']; state,P=predicted(t,stamp)
            vv=bool(t['velocity_valid'])
            # Small capture->scan offset is not considered a lost observation.
            coast=self.last!=t['stamp'] or age>120_000_000
            motion='moving' if t['moving'] else 'stationary_or_unresolved' if vv else 'tentative'
            output.append(dict(id=int(i),stamp_ns=int(stamp),last_observed_ns=int(t['stamp']),
               x=float(state[0]),y=float(state[1]),vx=float(state[2]),vy=float(state[3]),
               radius=float(t['radius']),velocity_valid=vv,
               tracking_state='coasting' if coast else 'confirmed' if vv else 'tentative',
               covariance=P.tolist(),source=self.source,motion_candidate=t['moving'],
               motion_class=motion,speed_mps=float(np.linalg.norm(state[2:])) if vv else None,
               observation_count=len(t['history']),
               confidence=float(min(1.,len(t['history'])/6)*max(0.,1-age/COAST_NS))))
        return output

class MotionTracker:
    def __init__(self):
        self.lidar=SensorTracker('LiDAR',0)
        self.depth=SensorTracker('Depth',1_000_000_000)
        self.protected=set()

    def update(self,lp,dp,stamp,depth_stamp=None):
        self.lidar.observe(lp,stamp)
        if depth_stamp is not None: self.depth.observe(dp,depth_stamp)
        return self.lidar.snapshot(stamp)+self.depth.snapshot(stamp)

    def labels(self,s,lp,dp,stamp,depth_stamp,tracks):
        """Fresh exact cluster ownership only; historical/overlapping evidence stays -1."""
        origin=np.rint(np.array([s['origin_x'],s['origin_y']])/RES).astype(int)
        self.protected={q for q in self.protected if origin[0]<=q[0]<origin[0]+N and origin[1]<=q[1]<origin[1]+N}
        unknown_owner=set()
        claims={}
        for sensor,points,when in ((self.lidar,lp,stamp),(self.depth,dp,depth_stamp)):
            if when is None: continue
            p=points[np.isfinite(points).all(axis=1)&(points[:,2]>=.04)&(points[:,2]<=.4)]
            all_cells=set(map(tuple,np.unique(np.floor(p[:,:2]/RES).astype(int),axis=0)))
            moving={t['id'] for t in tracks if t['motion_candidate'] and t['tracking_state']=='confirmed' and t['last_observed_ns']==when}
            # An unassociated cell or stationary/tentative cluster is protected.
            owned=set()
            if sensor.last==when:
                for i,cs in sensor.observed.items():
                    if i not in moving: continue
                    for q in map(tuple,cs):
                        owned.add(q); claims.setdefault(q,set()).add(i)
            unknown_owner.update(all_cells-owned)
        self.protected.update(q for q in unknown_owner if origin[0]<=q[0]<origin[0]+N and origin[1]<=q[1]<origin[1]+N)
        out=np.full((N,N),-1,np.int32)
        held=s.get('depth_held_mask',np.zeros((N,N),bool))
        # Held depth with LiDAR overlap is also an ambiguous claim.
        held_full=s.get('depth_mask',held) if s.get('depth_mode')=='HOLD' else held
        for q,ids in claims.items():
            if len(ids)!=1 or q in self.protected: continue
            i,j=np.array(q)-origin
            if 0<=i<N and 0<=j<N and s['occupancy'][j,i]==100 and not held_full[j,i]:
                out[j,i]=next(iter(ids))
        return out
