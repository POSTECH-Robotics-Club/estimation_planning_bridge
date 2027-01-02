"""Read-only interface verification and text display (Jetson / PC)."""
import argparse,json,time
from pathlib import Path
import numpy as np
from run_costmap import load
from quality import inspect_map

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=Path('runs/perception_stage4.npz'))
    ap.add_argument('--watch',action='store_true')
    a=ap.parse_args()
    while True:
        try:
            s,t,h=load(a.input); occ=s['occupancy']
            now=time.time_ns()
            print('---',a.input,'---')
            print('frame',s['frame_id'],'epoch',s['frame_epoch'],'sequence',s['sequence'],'stamp_ns',s['stamp_ns'],
                  'age_ms',round((now-int(s['stamp_ns']))/1e6,1),'valid',s['valid'])
            print('shape',occ.shape,'dtype',occ.dtype,'resolution',s['resolution'],'origin',s['origin_x'],s['origin_y'])
            print('free',int((occ==0).sum()),'occupied',int((occ==100).sum()),'unknown',int((occ==-1).sum()),
                  'dynamic_cells',int((s['dynamic_id']>=0).sum()))
            print('height_evaluated',s.get('height_mask_evaluated','MISSING'),'observation_mask',np.unique(s['observation_mask']).tolist())
            print('schema:',inspect_map(s,t,h,int(s['stamp_ns'])) or 'PASS (format only)')
            print('fresh:',0<=now-int(s['stamp_ns'])<=300_000_000)
            print('health',json.dumps(h,ensure_ascii=False))
            for q in t['obstacles']:
                print('track',json.dumps(q,ensure_ascii=False))
        except (OSError,ValueError,KeyError) as e: print('WAIT:',e)
        if not a.watch: break
        time.sleep(1)
if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: pass
