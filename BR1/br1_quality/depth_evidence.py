"""Conservative sampled full-height free-space evidence (diagnostic).
Requires fresh synchronized calibrated depth image; no LiDAR-only clearing.
"""
import numpy as np
from fusion_demo import rot, OPT, WHEEL, RES, N

HEIGHT_EDGES=np.linspace(.04,.40,10)
ALL_BANDS=(1<<9)-1
CLEARANCE=.035
DEPTH_MIN=.30
DEPTH_MAX=3.0

def free_height_bands(image,intrinsics,pose,translation,origin):
    """Return uint16[200,200], bit b: five lateral probes at bottom/mid/top
    of height band b are in front of valid 2x2 depth samples.
    Conservative sampled model, not a proof of arbitrary thin obstacle absence.
    """
    image=np.asarray(image)
    if image.ndim!=2 or min(image.shape)<2: raise ValueError('depth image shape')
    fx,fy,cx,cy=map(float,intrinsics)
    if not np.isfinite([fx,fy,cx,cy]).all() or min(fx,fy)<=0: raise ValueError('intrinsics')
    x,y,yaw,roll,pitch=pose
    R=rot(roll,pitch,yaw)
    camera=np.array([x,y,WHEEL])+R@np.asarray(translation)
    # world row vectors -> camera optical coordinates
    M=R@OPT
    X,Y=np.meshgrid((origin[0]+np.arange(N)+.5)*RES,(origin[1]+np.arange(N)+.5)*RES)
    X=X.ravel()-camera[0]; Y=Y.ravel()-camera[1]
    # Prune only columns outside a conservative horizontal range bound.
    ids=np.flatnonzero(X*X+Y*Y<=3.5**2)
    X=X[ids]; Y=Y[ids]
    base=X[:,None]*M[0]+Y[:,None]*M[1]-camera[2]*M[2]
    H,W=image.shape
    valid=np.isfinite(image)&(image>=DEPTH_MIN)&(image<=DEPTH_MAX)
    a=np.where(valid,image,-np.inf)
    nearest=np.minimum.reduce([a[:-1,:-1],a[1:,:-1],a[:-1,1:],a[1:,1:]])
    offsets=[(0,0),(-.009,-.009),(-.009,.009),(.009,-.009),(.009,.009)]
    levels=np.linspace(.04,.40,19)
    passes=[]
    for z in levels:
        q=base+z*M[2]
        ok=np.ones(len(ids),bool)
        for dx,dy in offsets:
            ind=np.flatnonzero(ok)
            if not len(ind): break
            p=q[ind]+dx*M[0]+dy*M[1]
            zz=p[:,2]
            with np.errstate(divide='ignore',invalid='ignore'):
                u=fx*p[:,0]/zz+cx; v=fy*p[:,1]/zz+cy
            good=(zz>=DEPTH_MIN)&(zz<=DEPTH_MAX-CLEARANCE)&(u>=0)&(u<W-1)&(v>=0)&(v<H-1)
            m=np.flatnonzero(good)
            good[m]=nearest[v[m].astype(int),u[m].astype(int)]>=zz[m]+CLEARANCE
            ok[ind]=good
        passes.append(ok)
    bands=np.zeros(N*N,np.uint16)
    for b in range(9):
        bands[ids[passes[2*b]&passes[2*b+1]&passes[2*b+2]]]|=np.uint16(1<<b)
    return bands.reshape(N,N)
