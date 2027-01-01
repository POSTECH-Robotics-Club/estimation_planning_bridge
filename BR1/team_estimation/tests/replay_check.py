"""Replay the actual team's S4 CSV and compare all 12 states with its reference."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bootstrap
import argparse,csv,json,time,math
import numpy as np
import est2, frozen_stream as FS, loader, zero8, slope_live, phys
from hardware_logging.br25_live import unwrapped_time
from h16 import create_model, check_parity

def run(file, ref, arm, backend):
    cfg=json.loads((bootstrap.R/"br1_ukf_cnn_roll010_20261214/scripts/configs_test.json").read_text())[arm]
    model=create_model(backend) if arm=="ukfcnn" else None
    if model: check_parity(model)
    with open(file,newline="") as f:
        raw=[{k:loader._num(v) for k,v in r.items()} for r in csv.DictReader(f)]
    T=[unwrapped_time(r) for r in raw[:400]]
    j=[i for i in range(1,len(T)) if T[i]-T[i-1]<-5e5 or (i<50 and T[i]-T[i-1]>1e6)]
    raw=raw[j[-1] if j else 0:]
    rw=phys.base_params().wheel_radius
    slope,rs,travel=slope_live.LiveSlope(),FS.RowStream(7000),est2.Travel(rw)
    if model: slope_live.install_level(slope.at,cfg["model"]["com"])
    F=None; buf=[]; outs=[]; ts=[]; cn=0
    def take(o):
        x=np.fromiter(o["state"].values(),float)
        outs.append((o["segment"],o["time_mcu_us"],*x)); F.xy(x,travel.at(o["time_mcu_us"]))
    for r in raw:
        t=unwrapped_time(r); r=rs.convert(r); slope.row(r,t); travel.row(r,t)
        if F is None:
            buf.append(r)
            if slope.cmd:
                F=est2.New(cfg,zero8.standstill_zero(buf,rw)["zero"],slope,model,True)
                for b in buf:
                    for o in F.push(b): take(o)
                buf=[]
        else:
            start=time.perf_counter(); O=F.push(r); ts.append(time.perf_counter()-start)
            for o in O: take(o)
    a=np.array(outs)
    with np.load(ref,allow_pickle=False) as f: b=f["outs"]
    if a.shape!=b.shape: raise AssertionError((a.shape,b.shape))
    same=bool(np.array_equal(a[:,:2],b[:,:2]))
    d=np.abs(a[:,2:]-b[:,2:]); d[:,7]=np.abs((a[:,9]-b[:,9]+np.pi)%(2*np.pi)-np.pi)
    result=dict(arm=arm,backend=backend,rows=len(raw),outputs=len(a),same_times=same,max_abs=float(d.max()),mean_push_ms=float(np.mean(ts)*1000),p95_push_ms=float(np.percentile(ts,95)*1000),model_calls=model.calls if model else 0,fault=str(F.shadow.last_fault))
    print(json.dumps(result),flush=True)
    assert same and d.max()<0.005 and (model is None or model.calls>0)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("csv");p.add_argument("reference");p.add_argument("--arm",choices=["ukf","ukfcnn"],default="ukfcnn");p.add_argument("--backend",choices=["numpy","tensorrt"],default="numpy");a=p.parse_args();run(a.csv,a.reference,a.arm,a.backend)
