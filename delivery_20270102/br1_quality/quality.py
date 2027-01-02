"""Read-only BR1 v1 diagnostic profile. Never authorizes driving."""
import csv
import json
import math
import os
import time
from collections import deque
from pathlib import Path
import numpy as np

LIMIT = 300_000_000
CODES = {1:'LIDAR_TIMEOUT',2:'POSE_INVALID',4:'DEPTH_WAIT',8:'DEPTH_HOLD',
         16:'STALE',32:'REJECTED',64:'SCHEMA',128:'NO_OUTPUT',256:'OUT_OF_ORDER',512:'INITIALIZING'}

def names(code):
    return '|'.join(label for bit,label in CODES.items() if code & bit) or 'OK'

def save_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    os.replace(tmp,path)

def fresh(now,stamp):
    return stamp is not None and 0 <= now-stamp <= LIMIT

def annotate(s,h):
    mode=s['depth_mode']
    h['error_code']={'LIVE':0,'WAIT':4,'HOLD':8}[mode]
    h['reason']=names(h['error_code'])
    h['depth_mode']=mode
    h['diagnostic_only']=True
    h['clock_synchronized']=False
    h['valid']=False
    s.update(schema_version=np.uint16(1),sequence=np.uint64(s['sequence']),
             frame_epoch=np.uint32(s['frame_epoch']),stamp_ns=np.uint64(s['stamp_ns']),
             width=np.uint32(200),height=np.uint32(200),resolution=np.float32(.02),
             origin_yaw=np.float32(0),valid=False)

def native(x):
    return x.item() if isinstance(x,(np.generic,np.ndarray)) and x.ndim==0 else x

def mode_is_live(d):
    return d.get('depth_mode')=='LIVE'

def inspect_map(s,t,h,now,previous=None):
    """Validate this producer's synchronized snapshot, not independent ROS streams."""
    errors=[]
    def check(ok,label):
        if not ok: errors.append(label)
    def uint(x,bits):
        return type(x) is int and 0<=x<2**bits
    def number(x):
        return type(native(x)) in (int,float) and math.isfinite(x)
    try:
        d={k:native(v) for k,v in s.items()}
        n=d['stamp_ns']
        for key,kind in dict(schema_version='uint16',sequence='uint64',frame_epoch='uint32',
                stamp_ns='uint64',width='uint32',height='uint32',resolution='float32',
                origin_x='float64',origin_y='float64',origin_yaw='float32',valid='bool').items():
            check(np.asarray(s[key]).dtype==np.dtype(kind) and np.ndim(s[key])==0,key+'_type')
        check(d['schema_version']==1 and d['frame_id'] in ('odom','team_shadow_odom'),'header')
        check(d['width']==d['height']==200 and abs(d['resolution']-.02)<1e-7,'geometry')
        check(d['origin_yaw']==0 and all(number(d[k]) for k in
              ('origin_x','origin_y','robot_x','robot_y','robot_yaw','robot_roll','robot_pitch')),'pose')
        check(n>0 and fresh(now,n),'timestamp')
        if previous:
            epoch,seq,stamp=previous
            check(n>stamp and (epoch!=d['frame_epoch'] or d['sequence']>seq),'order')
        for k,dtype in [('occupancy','int8'),('dynamic_id','int32'),('observation_mask','uint8'),('age_ms','uint16')]:
            a=s[k]
            check(a.shape==(200,200) and a.dtype==np.dtype(dtype) and a.flags.c_contiguous,k)
        occ=s['occupancy']
        mask=s['observation_mask']; age=s['age_ms']
        check(np.all((mask&240)==0),'reserved_observation_bits')
        check(np.all((mask[occ==0]&4)!=0),'free_height_evidence')
        check(np.all((mask[occ!=0]&4)==0),'free_bit_on_nonfree')
        check(np.all(age[occ==-1]==65535),'unknown_age')
        if 'free_height_mask' in s:
            bands=s['free_height_mask']
            check(bands.shape==(200,200) and bands.dtype==np.uint16 and np.all(bands<=511),'height_bands')
            check(np.asarray(s['height_band_edges_m']).shape==(10,),'height_edges')
            evaluated=bool(d['height_mask_evaluated'])
            check((evaluated and mode_is_live(d) and d['height_mask_stamp_ns']==d['depth_stamp_ns'])
                  or (not evaluated and d['height_mask_stamp_ns']==-1 and not bands.any()),'height_timestamp')
        check(np.isin(occ,[-1,0,100]).all(),'occupancy_values')
        for obj in (t,h):
            for k in ('schema_version','stamp_ns','sequence','frame_epoch','frame_id'):
                check(obj[k]==d[k] and type(obj[k])==type(d[k]),'header_'+k)
            check(obj['valid'] is False,'diagnostic_guard')
        check(d['valid'] is False,'diagnostic_guard')
        for k in ('lidar_valid','depth_valid','pose_transform_valid','tracking_valid'):
            check(type(h[k]) is bool,k)
        check(h['lidar_valid'] and (h['pose_transform_valid'] if d['frame_id']=='odom' else (not h['pose_transform_valid'] and h.get('diagnostic_pose_transform') is True)) and not h['tracking_valid'],'health_flags')
        check(uint(h['lidar_last_measurement_ns'],64) and fresh(n,h['lidar_last_measurement_ns']),'lidar_time')
        mode=d['depth_mode']
        ds=h['depth_last_measurement_ns']
        check(h['depth_valid']==(mode=='LIVE') and h['error_code']=={'WAIT':4,'HOLD':8,'LIVE':0}[mode],'depth_health')
        if mode=='WAIT':
            check(ds is None and d['depth_stamp_ns']==-1,'wait')
        else:
            check(uint(ds,64) and 0<ds<=n and ds==d['depth_stamp_ns'] and
                  d['depth_age_ms']==(n-ds)//1000000,'depth_time')
            if mode=='LIVE': check(n-ds<=80_000_000,'depth_sync')
        ids=set()
        check(isinstance(t['obstacles'],list),'tracks')
        for q in t['obstacles']:
            i=q['id']
            check(uint(i,31) and i not in ids,'track_id')
            ids.add(i)
            check(q['stamp_ns']==n and uint(q['last_observed_ns'],64) and q['last_observed_ns']<=n,'track_time')
            check(all(number(q[k]) for k in ('x','y','vx','vy','radius')) and q['radius']>0,'track_geometry')
            check(type(q['velocity_valid']) is bool and q['tracking_state'] in ('coasting','confirmed','tentative'),'track_state')
            if 'confidence' in q:
                check(number(q['confidence']) and 0<=q['confidence']<=1,'confidence')
                P=np.asarray(q['covariance'],float)
                check(P.shape==(4,4) and np.isfinite(P).all() and np.allclose(P,P.T,atol=1e-7),'covariance')
        a=s['dynamic_id']
        check(np.all(a>=-1) and np.all(occ[a>=0]==100) and set(np.unique(a[a>=0]))<=ids,'dynamic_link')
        candidates={q['id'] for q in t['obstacles'] if q.get('motion_candidate') and q['velocity_valid'] and q['tracking_state']=='confirmed'}
        check(set(np.unique(a[a>=0]))<=candidates,'dynamic_fresh_link')
    except (KeyError,ValueError,TypeError,IndexError,AttributeError,OverflowError) as e:
        errors.append('invalid:'+str(e)[:90])
    return sorted(set(errors))

class Report:
    def __init__(self,root,stage):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.stage=stage
        self.path=self.root/(stage+'_'+str(time.time_ns())+'.csv')
        self.file=self.path.open('x',newline='',encoding='utf8')
        self.writer=None
        self.recent=deque(maxlen=100)
        self.last=0
        self.total=self.live=self.reject=0
        print('CSV',self.path,flush=True)

    def write(self,code,**kw):
        now=time.time_ns()
        row=dict(time_ns=now,error_code=code,reason=names(code),valid=False)
        for k in ('epoch','seq','mode','scan_count','camera_count','pose_count','lidar_ns','depth_ns','depth_age_ms',
                  'compute_ms','write_ms','scan_start_to_file_ms','scan_end_to_file_ms',
                  'depth_to_file_ms','schema','free_cells','detail'):
            row[k]=kw.get(k)
        if kw.get('schema')=='PASS':
            self.total+=1
            self.live+=int(row['mode']=='LIVE')
            self.recent.append(row)
        elif code & (32|64|256): self.reject+=1
        if self.writer is None:
            self.writer=csv.DictWriter(self.file,fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()
        if now-self.last>=1_000_000_000 or code & (32|64|128|256):
            self.summary(row)
            self.last=now
        self.row=row

    def summary(self,row):
        r=self.recent
        span=(r[-1]['time_ns']-r[0]['time_ns'])/1e9 if r else 0
        hz=(len(r)-1)/span if span>0 and row['time_ns']-r[-1]['time_ns']<=LIMIT else 0
        result=dict(current=row,window=len(r),output_hz=round(hz,2),published=self.total,
                    rejected=self.reject,live=self.live,non_live=self.total-self.live,
                    live_pct=round(100*self.live/self.total,2) if self.total else None)
        for key in ('compute_ms','write_ms','scan_start_to_file_ms','scan_end_to_file_ms','depth_to_file_ms'):
            values=[v[key] for v in r if v[key] is not None]
            if values:
                result[key]=dict(zip(('mean','median','p95'),map(float,[np.mean(values),*np.percentile(values,[50,95])])))
        if span>0 and r[-1]['scan_count'] is not None:
            result['scan_callback_hz']=round((r[-1]['scan_count']-r[0]['scan_count'])/span,2)
            result['camera_buffer_hz']=round((r[-1]['camera_count']-r[0]['camera_count'])/span,2)
        if self.total:
            result['non_live_pct']=round(100*(self.total-self.live)/self.total,2)
        result['drive_ready']=False
        save_json(self.root/(self.stage+'_status.json'),result)
        print(self.stage,row['reason'],row['mode'],row['detail'] or '', 'Hz',round(hz,2),
              'LIVE%',result['live_pct'],'schema',row['schema'],'free',row['free_cells'],
              'p95_ms',round(result.get('scan_end_to_file_ms',{}).get('p95',0),1),flush=True)

    def close(self):
        if hasattr(self,'row'): self.summary(self.row)
        self.file.close()

def output_row(report,s,h,start,writing,**kw):
    now=time.time_ns()
    end=int(s['stamp_ns'])
    first=h['lidar_last_measurement_ns']
    live=h['depth_valid']
    report.write(h['error_code'] | (0 if fresh(now,end) else 16),
        epoch=int(s['frame_epoch']),seq=int(s['sequence']),mode=str(s['depth_mode']),
        lidar_ns=first,depth_ns=h['depth_last_measurement_ns'],depth_age_ms=int(s['depth_age_ms']),
        compute_ms=(writing-start)/1e6,write_ms=(time.perf_counter_ns()-writing)/1e6,
        scan_start_to_file_ms=(now-first)/1e6,scan_end_to_file_ms=(now-end)/1e6,
        depth_to_file_ms=(now-h['depth_last_measurement_ns'])/1e6 if live else None,
        schema='PASS',free_cells=int(np.count_nonzero(s['occupancy']==0)),**kw)
