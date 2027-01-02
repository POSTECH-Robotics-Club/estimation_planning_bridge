"""Read-only verification of saved diagnostic states and sampled maps."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'logs/integration_capture_1798891547'
seen={}; total=0
for line in (root/'state.jsonl').open():
    r=json.loads(line); d=r['message']; total+=1
    age=r['received_ns']-d['stamp_ns']
    if d.get('diagnostic_pose_valid') is True and 0<=age<=300_000_000:
        seen.setdefault((d['frame_epoch'],d['stamp_ns']),age/1e6)
summary=json.loads((root/'summary.json').read_text()); ages=sorted(seen.values())
print('states',total,'fresh',len(seen),'Hz',len(seen)/summary['seconds'],'P95 ms',ages[int(.95*(len(ages)-1))])
for pattern in ('*stage4.npz','*costmap.npz'):
    files=list(root.glob(pattern)); frames=set(); max_free=0; max_dynamic=0
    for f in files:
        with np.load(f,allow_pickle=False) as d:
            assert d['occupancy'].shape==(200,200)
            assert np.isin(d['occupancy'],[-1,0,100]).all()
            frames.add((str(d['frame_id']),int(d['frame_epoch']),bool(d['valid'])))
            max_free=max(max_free,int((d['occupancy']==0).sum())); max_dynamic=max(max_dynamic,int((d['dynamic_id']>=0).sum()))
    print(pattern,len(files),frames,'max_free',max_free,'max_dynamic',max_dynamic)
