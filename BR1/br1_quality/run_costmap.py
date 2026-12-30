"""Diagnostic costmap consuming only validated, monotonically newer grid snapshots."""
import json
import os
import time
import zipfile
from pathlib import Path
import numpy as np
from quality import Report, fresh, inspect_map, output_row
from costmap import build_costmap

def load(path):
    with np.load(path,allow_pickle=False) as f:
        s=dict(f)
    return s,json.loads(s['tracks_json'].item()),json.loads(s['health_json'].item())

def process(src,dst,report,previous):
    s,t,h=load(src)
    key=tuple(int(s[k]) for k in ('frame_epoch','sequence','stamp_ns'))
    if not fresh(time.time_ns(),key[2]):
        report.write(16,detail='expired or future input')
        return previous
    if previous and (key[2]<=previous[2] or (key[0]==previous[0] and key[1]<=previous[1])):
        report.write(256,detail='duplicate or reordered')
        return previous
    errors=inspect_map(s,t,h,time.time_ns(),previous)
    if errors:
        report.write(64,schema='FAIL',detail=','.join(errors))
        return previous
    start=time.perf_counter_ns()
    s.update(build_costmap(s['occupancy'],float(s['resolution'])))
    if 'lidar_occupancy' in s:
        s.update({'lidar_'+k:v for k,v in build_costmap(s['lidar_occupancy'],float(s['resolution'])).items()})
    writing=time.perf_counter_ns()
    tmp=dst.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**s)
    if not fresh(time.time_ns(),key[2]):
        tmp.unlink()
        report.write(16,detail='expired before costmap output')
        return previous
    os.replace(tmp,dst)
    output_row(report,s,h,start,writing)
    return key

def initialize(src,dst,report):
    """Archive previous output and wait for a post-start fusion snapshot."""
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        archive=dst.parent/'quality'/'archive'
        archive.mkdir(parents=True,exist_ok=True)
        saved=archive/f'{dst.stem}_{time.time_ns()}{dst.suffix}'
        os.replace(dst,saved)
        print('이전 코스트맵 보관:',saved,flush=True)
    try:
        info=src.stat()
        token=(info.st_ino,info.st_mtime_ns)
    except FileNotFoundError:
        token=None
    report.write(512,detail='startup reset complete; waiting for a new fusion snapshot')
    print('초기화 완료 · 새 융합 스냅샷 대기',flush=True)
    return token

def main():
    src=Path('runs/perception_stage4.npz')
    dst=src.with_name('perception_costmap.npz')
    report=Report(src.parent/'quality','costmap')
    previous=None
    token=initialize(src,dst,report)
    last=time.monotonic()
    try:
        while True:
            try:
                info=src.stat()
                current=(info.st_ino,info.st_mtime_ns)
                if current!=token:
                    token=current
                    previous=process(src,dst,report,previous)
                    last=time.monotonic()
                elif time.monotonic()-last>.5:
                    report.write(128|16,detail='no new stage4 file')
                    last=time.monotonic()
            except (OSError,KeyError,ValueError,TypeError,EOFError,OverflowError,zipfile.BadZipFile) as e:
                report.write(128 if isinstance(e,FileNotFoundError) else 64,detail=str(e))
                time.sleep(.5)
            time.sleep(.02)
    except KeyboardInterrupt: pass
    finally: report.close()

if __name__=='__main__': main()
