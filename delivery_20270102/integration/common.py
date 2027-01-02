"""Diagnostic common state, never authorizes motion. No coordinate relabeling."""
import math
import uuid
from collections import deque
from bisect import bisect_left

class Common:
    def __init__(self): self.reset()
    def reset(self): self.history=deque(maxlen=500); self.epoch=None; self.key=None; self.output_epoch=None
    def add(self,row):
        try:
            if float(row['pose_valid'])!=1: raise ValueError()
            e=int(row['frame_epoch']); t=round(float(row['host_time_s'])*1e9)
            r=float(row['roll_rad']); p=math.radians(float(row['corrected_pitch_deg']))
            if not all(map(math.isfinite,(r,p))): raise ValueError()
            if e!=self.epoch: self.reset(); self.epoch=e
            if self.history and t<=self.history[-1][0]: self.reset(); self.epoch=e
            self.history.append((t,r,p))
        except (KeyError,ValueError,TypeError,OverflowError): self.reset()
    def convert(self,d,now):
        out=dict(d,valid=False,control_ready=False,pose_transform_valid=False,diagnostic_pose_valid=False,mppi_state=None,covariance=None)
        try:
            t=int(d['stamp_ns']); x=d['candidate_mppi_state']
            if not d['candidate_valid'] or not 0<=now-t<=300_000_000 or len(x)!=5 or not all(map(math.isfinite,x)): raise ValueError('STATE_INVALID_OR_STALE')
            i=bisect_left(self.history,t,key=lambda q:q[0]); i=max(1,i)
            if i>=len(self.history): raise ValueError('ATTITUDE_NOT_BRACKETED')
            a,r,p=self.history[i-1]; b,R,P=self.history[i]
            if not a<=t<=b or not 0<b-a<=80_000_000: raise ValueError('ATTITUDE_GAP')
            f=(t-a)/(b-a)
            interp=lambda u,v:u+math.remainder(v-u,2*math.pi)*f
            key=(d['frame_epoch'],self.epoch)
            if key!=self.key: self.key=key; self.output_epoch=uuid.uuid4().int & 0x7fffffff
            out.update(frame_epoch=self.output_epoch,team_frame_epoch=d['frame_epoch'],x=x[0],y=x[1],yaw=x[2],v=x[3],omega=x[4],roll=interp(r,R),pitch=interp(p,P),diagnostic_pose_valid=True,reason='DIAGNOSTIC_NATIVE_FRAME',attitude_source='dashboard_gravity_roll_corrected_pitch',attitude_bracket_ns=b-a,attitude_epoch=self.epoch,state_order=['x','y','yaw','v','omega'])
        except (KeyError,ValueError,TypeError,OverflowError) as e: out['reason']=str(e)
        return out
