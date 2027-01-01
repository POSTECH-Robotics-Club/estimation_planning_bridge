"""Exercise the integration against team data, emulating current receipt timestamps.
This is not a hardware or latency qualification."""
import sys,time,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run

def main(path):
    with open(path, newline="") as f:
        rows=[{k:run.loader._num(v) for k,v in r.items()} for r in csv.DictReader(f)]
    e=run.Estimator("numpy")
    count=0
    for r in rows:
        r["host_time_s"]=time.time()
        d=e.update(r)
        if d and d["candidate_valid"]:
            count+=1
            assert d["cnn_status"]=="APPLIED" and d["mppi_state"] is None and not d["control_ready"]
            assert len(d["covariance_12"])==12
            assert d["frame_id"]=="team_shadow_odom"
            if count>=20:break
    assert count>=20
    print("LIVE ADAPTER REPLAY PASS:",count,"CNN outputs; control disabled")
if __name__=="__main__":main(sys.argv[1])
