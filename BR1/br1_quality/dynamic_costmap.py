"""Time-indexed diagnostic risk. Raw occupancy and unknown are never overwritten."""
import numpy as np
from costmap import COLLISION_RADIUS, INFLATION_RADIUS, DECAY

DT=.05
STEPS=80
TIMES=np.arange(STEPS,dtype=np.float32)*np.float32(DT)

def build_dynamic(s,tracks):
    """risk[k,j,i]: obstacle-associated cost at stamp_ns + k*0.05s.
    Unknown is separate. A zero risk score does not assert known-free space.
    Existing occupancy is kept conservatively even when movement is inferred.
    """
    base=np.asarray(s['obstacle_cost'],dtype=np.uint8)
    unknown=np.asarray(s['unknown_mask'],dtype=bool)
    ny,nx=base.shape
    r=float(s['resolution']); ox=float(s['origin_x']); oy=float(s['origin_y'])
    if (ny,nx)!=(200,200) or unknown.shape!=base.shape or not np.isclose(r,.02):
        raise ValueError('dynamic grid geometry')
    volume=np.zeros((STEPS,ny,nx),np.uint8)
    stamp=int(s['stamp_ns'])
    selected=[]
    for t in tracks:
        if t.get('motion_candidate') is not True or t.get('velocity_valid') is not True: continue
        if not 0<=stamp-int(t['last_observed_ns'])<=700_000_000: continue
        x,y,vx,vy,rad=map(float,(t['x'],t['y'],t['vx'],t['vy'],t['radius']))
        P=np.asarray(t['covariance'],float)
        if P.shape!=(4,4) or not np.isfinite(P).all() or not np.isfinite([x,y,vx,vy,rad]).all() or rad<=0:
            raise ValueError('dynamic track geometry')
        selected.append(t)
        for k,dt in enumerate(TIMES):
            dt=float(dt); cx=x+vx*dt; cy=y+vy*dt
            # 2-sigma isotropic envelope from predicted position covariance + model noise.
            # Model noise: .20 m/s^2 acceleration standard deviation over the horizon.
            Pxy=P[:2,:2]+dt*(P[:2,2:]+P[2:,:2])+dt*dt*P[2:,2:]
            Pxy+=(.20*dt*dt/2)**2*np.eye(2)
            sigma=np.sqrt(max(0.,np.linalg.eigvalsh(Pxy)[-1]))
            physical=rad
            padding=2*sigma+r/np.sqrt(2)
            outer=physical+padding+INFLATION_RADIUS
            i0=max(0,int(np.floor((cx-outer-ox)/r)))
            j0=max(0,int(np.floor((cy-outer-oy)/r)))
            i1=min(nx,int(np.ceil((cx+outer-ox)/r)))
            j1=min(ny,int(np.ceil((cy+outer-oy)/r)))
            if i1<=i0 or j1<=j0: continue
            X=ox+(np.arange(i0,i1)+.5)*r-cx
            Y=oy+(np.arange(j0,j1)+.5)*r-cy
            dist=np.hypot(X[None,:],Y[:,None])
            gap=dist-physical-padding
            cost=np.zeros(gap.shape,np.uint8)
            m=(gap>COLLISION_RADIUS)&(gap<=INFLATION_RADIUS)
            cost[m]=np.rint(252*np.exp(-DECAY*(gap[m]-COLLISION_RADIUS))).astype(np.uint8)
            cost[gap<=COLLISION_RADIUS]=253
            cost[dist<=physical+r/np.sqrt(2)]=254
            view=volume[k,j0:j1,i0:i1]
            np.maximum(view,cost,out=view)
    combined=np.maximum(volume,base[None])
    # Preserve unknown policy in a separate mask: consumer must check it even
    # when predicted risk overlaps an unknown cell. Combined 0 does not mean free.
    return dict(prediction_times_s=TIMES.copy(),dynamic_cost_volume=volume,
                dynamic_total_cost=combined,dynamic_peak_cost=volume.max(axis=0),
                dynamic_track_ids=np.asarray([t['id'] for t in selected],dtype=np.int32),
                dynamic_prediction_stamp_ns=np.uint64(stamp),
                dynamic_prediction_diagnostic_only=np.bool_(True))
