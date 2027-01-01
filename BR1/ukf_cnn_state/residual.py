"""Causal temporal CNN adapted to the team's *nonlinear* nominal UKF.
Real BR1 has previous held torque, but lacks the four original v1 context fields.
New checkpoint only: separately train against the nonlinear ZOH residual.
Inference and training use NumPy; training requires labeled team-format episodes.
"""
from collections import deque
import hashlib
import json
from pathlib import Path
import numpy as np
from .cnn import sensor_vector, SEQ

VERSION = "br1_nonlinear_torque_cnn_v1"
HISTORY = 32
DT = .005
FEATURES = tuple(SEQ) + ("previous_torque_sum_nm",)
# Conservative research bounds; values outside training/support are rejected, not clipped.
LIMIT = np.array([.05, .5])

def fingerprint(cfg):
    # Runtime mapping is separate: same model must use identical nominal parameters.
    from .team_estimation import RobotParams
    p = vars(RobotParams(**cfg["robot_params"]))
    return hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()

def conv_forward(history, torque, w, meta):
    z = (np.asarray(history,dtype=np.float32)-w["sensor_mean"])/w["sensor_std"]
    ctx = (np.asarray([torque],dtype=np.float32)-w["torque_mean"])/w["torque_std"]
    # Reject extrapolation instead of silently trusting extreme normalized inputs.
    if np.max(np.abs(z)) > 12 or np.max(np.abs(ctx)) > 12:
        raise ValueError("CNN_INPUT_OOD")
    # PyTorch Conv1d: correlation, channels first, same zero padding.
    z=z.T
    for i in (1,2):
        k=w[f"conv{i}_w"]
        padded=np.pad(z,((0,0),(k.shape[-1]//2,k.shape[-1]//2)))
        windows=np.lib.stride_tricks.sliding_window_view(padded,k.shape[-1],axis=1)
        z=np.maximum(0,np.einsum("oct,clt->ol",k,windows,optimize=False)+w[f"conv{i}_b"][:,None])
    z=np.r_[z.mean(axis=1),ctx]
    z=np.maximum(0,w["head1_w"]@z+w["head1_b"])
    out=(w["head2_w"]@z+w["head2_b"])*w["target_std"]+w["target_mean"]
    if out.shape!=(2,) or not np.isfinite(out).all() or np.any(np.abs(out)>LIMIT):
        raise ValueError("CNN_OUTPUT_OOD")
    return out.astype(float)

class TorqueCNN:
    def __init__(self,weights,meta):
        self.w=weights
        self.meta=meta
        self.history=deque(maxlen=HISTORY)

    def clear(self): self.history.clear()

    def step(self,row,cfg,dt,continuous,previous_torque):
        if not continuous or dt is None or abs(dt-DT)>.25*DT:
            self.clear()
        try: f=sensor_vector(row,cfg)
        except (KeyError,ValueError,TypeError):
            self.clear()
            return None,"CNN_SENSOR_INVALID"
        r=None
        status="CNN_WARMUP"
        try:
            if len(self.history)==HISTORY and previous_torque is not None:
                r=conv_forward(np.asarray(self.history),previous_torque,self.w,self.meta)
                status="CNN_APPLIED_DEMO" if self.meta.get("demo") else "CNN_APPLIED_RESEARCH"
        except (ValueError,FloatingPointError) as e:
            status=str(e)
        self.history.append(f) # current sensor only AFTER inference
        return r,status

def load_model(path,cfg):
    with np.load(path,allow_pickle=False) as d:
        meta=json.loads(d["metadata"].item())
        if meta.get("version")!=VERSION or meta.get("history")!=HISTORY or meta.get("nominal_fingerprint")!=fingerprint(cfg):
            raise ValueError("CNN checkpoint version/history/nominal parameters mismatch")
        if meta.get("features")!=list(FEATURES) or meta.get("dt")!=DT or meta.get("demo") is not False:
            raise ValueError("CNN model input contract mismatch; demo weights rejected")
        shapes={"sensor_mean":(8,),"sensor_std":(8,),"torque_mean":(1,),"torque_std":(1,),
                "target_mean":(2,),"target_std":(2,),
                "conv1_w":(16,8,5),"conv1_b":(16,),"conv2_w":(16,16,5),"conv2_b":(16,),
                "head1_w":(16,17),"head1_b":(16,),"head2_w":(2,16),"head2_b":(2,)}
        w={k:np.asarray(d[k],dtype=np.float32) for k in shapes}
        for k,shape in shapes.items():
            if w[k].shape!=shape or not np.isfinite(w[k]).all() or (k.endswith("_std") and np.any(w[k]<=0)):
                raise ValueError("bad CNN weights: "+k)
    if not meta.get("heldout_improves_both"):
        raise ValueError("CNN held-out residual validation failed")
    return TorqueCNN(w,meta)

def demo_model():
    # Exact small, nonzero CNN fixture to exercise Conv1d and the UKF correction.
    # These weights are NOT trained or suitable for robot deployment.
    w={"sensor_mean":np.zeros(8),"sensor_std":np.ones(8),"torque_mean":np.zeros(1),
       "torque_std":np.ones(1),"target_mean":np.array([.00005,.0001]),"target_std":np.ones(2),
       "conv1_w":np.zeros((16,8,5)),"conv1_b":np.zeros(16),
       "conv2_w":np.zeros((16,16,5)),"conv2_b":np.zeros(16),
       "head1_w":np.zeros((16,17)),"head1_b":np.zeros(16),
       "head2_w":np.zeros((2,16)),"head2_b":np.zeros(2)}
    w["conv1_w"][0,5,2]=.1
    w["conv2_w"][0,0,2]=.1
    w["head1_w"][0,0]=.1
    w["head2_w"][0,0]=.001
    return TorqueCNN(w,{"demo":True})
