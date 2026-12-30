"""Integrated diagnostic pipeline: simulated sensor measurements -> observation grid -> TCP codec.
No motor commands; never authorizes navigation.
"""
import argparse,time,json
from pathlib import Path
import numpy as np
from fusion_demo import simulate,rot,DEPTH,WHEEL
from stage6 import ObservationPipeline
from stage7 import encode,decode
from stage3 import publish

def run(frames,output):
    p=ObservationPipeline(); ages=[]; start=time.time_ns(); s=t=h=None
    for k in range(frames):
        q=k*.1; pose=(.15*np.sin(q),0.,.2*np.sin(q),0.,.04*np.sin(q)); y=.5*np.sin(q)
        boxes=[(np.array([1.5,-.8,0]),np.array([1.65,.8,.4])),(np.array([.5,-.5,0]),np.array([.65,-.3,.1])),(np.array([.8,y-.12,0]),np.array([1.04,y+.12,.4]))]
        lp,dp,_=simulate(pose,boxes); origin=np.array([pose[0],pose[1],WHEEL])+rot(pose[3],pose[4],pose[2])@DEPTH
        stamp=start+k*100_000_000; begin=time.perf_counter(); s,t,h,d=p.update(stamp,pose,lp,dp,origin); h['simulation']=True
        s,t,h=decode(encode(s,t,h)[4:],stamp); ages.append((time.perf_counter()-begin)*1000)
    publish(output,s,t,h)
    return dict(frames=frames,processing_ms_median=float(np.median(ages)),processing_ms_p95=float(np.percentile(ages,95)),occupied=int((s['occupancy']==100).sum()),free=int((s['occupancy']==0).sum()),valid=False,clock='synthetic',transport='codec roundtrip only')
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--frames',type=int,default=20); a.add_argument('--output',type=Path,default=Path('runs/perception_stage8.npz')); q=a.parse_args(); assert q.frames>0; print(json.dumps(run(q.frames,q.output),indent=2))
