import argparse,time,json
from pathlib import Path
import numpy as np
from fusion_demo import simulate,transform,DEPTH
from stage6 import ObservationPipeline
from stage3 import publish

def main():
 a=argparse.ArgumentParser(); a.add_argument('--frames',type=int,default=20); a=a.parse_args(); p=ObservationPipeline(); start=time.monotonic_ns()
 for k in range(a.frames):
  t=k*.1; pose=[.1*np.sin(t),0,.1*np.sin(t),0,0]; y=.4*np.sin(t); boxes=[(np.array([.8,y-.1,0]),np.array([1.,y+.1,.4])),(np.array([1.5,-.8,0]),np.array([1.6,.8,.4]))]; lp,dp,_=simulate(pose,boxes); origin=transform(np.zeros((1,3)),DEPTH,pose)[0]; s,tr,h,d=p.update(start+k*100000000,pose,lp,dp,origin); h['simulation']=True; publish(Path('runs/perception_stage6.npz'),s,tr,h)
 print(json.dumps(d), 'valid:',s['valid'])
if __name__=='__main__': main()
