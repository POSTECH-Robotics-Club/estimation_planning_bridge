"""Train the adapted 32-frame nonlinear residual CNN from team-format labeled CSV.
NumPy only; episode-wise holdout; no ground truth is used as CNN input.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse,csv,json
from pathlib import Path
from collections import deque
import numpy as np
from .bridge import load_config,DEFAULT_CONFIG
from .residual import VERSION,FEATURES,HISTORY,DT,fingerprint
from .cnn import SEQ
from .team_estimation import ControlInput,RobotParams
from .team_estimation.robot_dynamics import BalancingRobotDynamics

TRUTH=("state_position_true_m","state_velocity_true_m_s","state_pitch_true_rad",
       "state_pitch_rate_true_rad_s","state_gyro_bias_true_rad_s","state_slip_error_true_m_s")

def examples(path,cfg):
    dyn=BalancingRobotDynamics(RobotParams(**cfg["robot_params"]))
    groups={}; hist=deque(maxlen=HISTORY); prev=None
    with Path(path).open(newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        required=set(TRUTH+SEQ+("episode","control_step","time_s","actuator_torque_sum_nm","is_fallen"))
        missing=required-set(reader.fieldnames or [])
        if missing: raise ValueError("Need team Labeled truth CSV, missing "+str(sorted(missing)))
        for r in reader:
            ep=int(r["episode"]); idx=int(r["control_step"]); t=float(r["time_s"])
            x=np.array([float(r[k]) for k in TRUTH])
            h=np.array([float(r[k]) for k in SEQ],np.float32)
            u=float(r["actuator_torque_sum_nm"])
            if int(r["is_fallen"]) or not np.isfinite(np.r_[x,h,u,t]).all():
                hist.clear(); prev=None; continue
            if prev is not None:
                e,j,t0,x0,u0=prev
                dt=t-t0
                if e==ep and idx==j+1 and abs(dt-DT)<=.25*DT:
                    if len(hist)==HISTORY:
                        # Predict with *previous* row's mean torque as the same available
                        # ZOH surrogate used on BR1, never leak current interval measurements.
                        nominal=dyn.step(x0,ControlInput(u0),dt)
                        residual=(x-nominal)[[1,3]]
                        groups.setdefault(ep,[]).append((np.array(hist),[u0],residual))
                else: hist.clear()
            prev=(ep,idx,t,x,u); hist.append(h)
    if len(groups)<3: raise ValueError("Need at least 3 distinct episodes with >=33 successive valid rows")
    return groups

def arrays(groups,keys):
    z=[r for e in keys for r in groups[e]]
    x,c,y=zip(*z)
    return np.array(x,np.float32),np.array(c,np.float32),np.array(y,np.float32)

def init(rng):
    d={}
    for name,shape in (("conv1",(16,8,5)),("conv2",(16,16,5)),("head1",(16,17)),("head2",(2,16))):
        d[name+"_w"]=(rng.normal(size=shape)*np.sqrt(2/np.prod(shape[1:]))).astype(np.float32)
        d[name+"_b"]=np.zeros(shape[0],np.float32)
    return d

def forward(weights,x,c):
    def conv(z,n):
        w=weights[n+"_w"]; k=w.shape[-1]
        p=np.pad(z,((0,0),(0,0),(k//2,k//2)))
        win=np.lib.stride_tricks.sliding_window_view(p,k,axis=2)
        a=np.einsum("ock,bclk->bol",w,win,optimize=True)+weights[n+"_b"][None,:,None]
        return np.maximum(a,0),win
    h1,win1=conv(x.transpose(0,2,1),"conv1")
    h2,win2=conv(h1,"conv2")
    z=np.concatenate([h2.mean(axis=2),c],axis=1)
    a=np.maximum(0,z@weights["head1_w"].T+weights["head1_b"])
    out=a@weights["head2_w"].T+weights["head2_b"]
    return out,(h1,h2,win1,win2,z,a)

def gradients(w,x,c,y):
    pred,(h1,h2,win1,win2,z,a)=forward(w,x,c)
    g={}; delta=2*(pred-y)/pred.size
    g["head2_w"]=delta.T@a; g["head2_b"]=delta.sum(axis=0)
    d=(delta@w["head2_w"])*(a>0)
    g["head1_w"]=d.T@z; g["head1_b"]=d.sum(axis=0)
    d=(d@w["head1_w"][:,:16])[:,:,None]*(h2>0)/h2.shape[-1]
    def back(d,win,n,prev):
        k=w[n+"_w"].shape[-1]
        g[n+"_w"]=np.einsum("bol,bclk->ock",d,win,optimize=True)
        g[n+"_b"]=d.sum(axis=(0,2))
        if not prev: return
        b,o,l=d.shape
        pad=np.zeros((b,w[n+"_w"].shape[1],l+k-1),np.float32)
        for j in range(k):
            pad[:,:,j:j+l]+=np.einsum("bol,oc->bcl",d,w[n+"_w"][:,:,j],optimize=True)
        return pad[:,:,k//2:k//2+l]
    dh1=back(d,win2,"conv2",True)*(h1>0)
    back(dh1,win1,"conv1",False)
    return g

def train(groups,cfg,output,epochs=15,seed=31):
    rng=np.random.default_rng(seed)
    keys=np.array(sorted(groups))
    rng.shuffle(keys)
    cut=max(1,len(keys)//5)
    train_keys=keys[cut:]; val_keys=keys[:cut]
    x,c,y=arrays(groups,train_keys); xv,cv,yv=arrays(groups,val_keys)
    print("train/holdout windows",len(x),len(xv),"holdout episodes",val_keys.tolist(),flush=True)
    scales={}
    for name,a,axis in (("sensor",x,(0,1)),("torque",c,0),("target",y,0)):
        scales[name+"_mean"]=a.mean(axis=axis)
        scales[name+"_std"]=np.maximum(a.std(axis=axis),1e-6)
    def norm(a,name): return (a-scales[name+"_mean"])/scales[name+"_std"]
    x,c,y=norm(x,"sensor"),norm(c,"torque"),norm(y,"target")
    xv,cv=norm(xv,"sensor"),norm(cv,"torque")
    w=init(rng); m={k:np.zeros_like(v) for k,v in w.items()}; v={k:np.zeros_like(a) for k,a in w.items()}
    step=0; best=np.inf; bestw=None
    for e in range(epochs):
        order=rng.permutation(len(x))
        for batch in range(0,len(x),128):
            i=order[batch:batch+128]
            g=gradients(w,x[i],c[i],y[i]); step+=1
            for k in w:
                g[k]=np.clip(g[k],-5,5)
                m[k]=.9*m[k]+.1*g[k]; v[k]=.999*v[k]+.001*g[k]**2
                w[k]-=.001*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        pred=np.concatenate([forward(w,xv[i:i+256],cv[i:i+256])[0] for i in range(0,len(xv),256)])
        pred=pred*scales["target_std"]+scales["target_mean"]
        mse=np.mean((pred-yv)**2,axis=0); base=np.mean(yv**2,axis=0)
        loss=float(np.mean(mse/np.maximum(base,1e-12)))
        if loss<best:
            best=loss; bestw={k:a.copy() for k,a in w.items()}; bestmse=mse
        print(f"epoch {e+1}/{epochs} residual MSE {mse.tolist()} baseline {base.tolist()}",flush=True)
    if bestw is None: raise ValueError("Training failed")
    improved=bool(np.all(bestmse<base))
    meta=dict(version=VERSION,history=HISTORY,features=list(FEATURES),dt=DT,
              nominal_fingerprint=fingerprint(cfg),demo=False,heldout_improves_both=improved,
              train_episodes=train_keys.tolist(),holdout_episodes=val_keys.tolist(),
              holdout_mse=bestmse.tolist(),nominal_mse=base.tolist(),source="TEAM_FORMAT_LABELED_DATA_RESEARCH")
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("xb") as f: np.savez_compressed(f,**bestw,**scales,metadata=json.dumps(meta))
    print("Saved",output,"heldout improves both:",improved,flush=True)
    return meta

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",required=True,type=Path)
    p.add_argument("--config",default=DEFAULT_CONFIG,type=Path)
    p.add_argument("--output",default=Path("models/br1_nonlinear_cnn.npz"),type=Path)
    p.add_argument("--epochs",default=15,type=int)
    a=p.parse_args()
    if a.epochs<1: p.error("--epochs must be positive")
    meta=train(examples(a.csv,load_config(a.config)),load_config(a.config),a.output,a.epochs)
    return 0 if meta["heldout_improves_both"] else 2
if __name__=="__main__": raise SystemExit(main())
