"""Historical IMU/LiDAR replay; diagnostic only, no fabricated odometry."""
import argparse,csv,io,json,zipfile
from pathlib import Path
import numpy as np
from run_perception import Pipeline
from stage3 import publish

def rows(z,name):
    n=next(n for n in z.namelist() if n.replace('\\','/').split('/')[-1]==name)
    return list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
def replay(archive,output):
    p=Pipeline(); accepted=rejected=0; delays=[]
    with zipfile.ZipFile(archive) as z:
        imu=rows(z,'stm32_telemetry.csv'); scans=rows(z,'lidar_scans.csv'); n=next(n for n in z.namelist() if n.endswith('lidar_ranges.npy')); ranges=np.load(io.BytesIO(z.read(n)),allow_pickle=False)
    # Host receipt clock only: not a calibrated MCU measurement clock.
    samples=[]
    for r in imu:
        if not int(r['flags'])&32: continue
        t=int(r['recv_wall_ns']); ax,ay,az=(float(r[k]) for k in ('ax_g','ay_g','az_g'))
        if not .8<=np.linalg.norm([ax,ay,az])<=1.2: continue
        if samples and t<=samples[-1][0]: continue
        samples.append((t,[0.,0.,0.,np.arctan2(ay,az),np.arctan2(-ax,np.hypot(ay,az))]))
    cursor=0
    for i,r in enumerate(scans):
        t=int(r['stamp_ns']); step=round(float(r['time_increment'])*1e9); count=int(r['n']); end=t+(count-1)*step
        while cursor<len(samples) and (not p.poses.samples or p.poses.samples[-1][0]<end):
            ts,pose=samples[cursor]; p.poses.add(ts,pose); cursor+=1
        try:
            lp=p.scan(ranges[i,:count],float(r['angle_min']),float(r['angle_increment']),t,step,[.0009,-.0016,.265]); s,tr,h=p.update(end,lp,np.empty((0,3)),t,None)
            h.update(pose_transform_valid=False,diagnostic_only=True,odometry_available=False,clock_calibrated=False); publish(output,s,tr,h); accepted+=1
        except ValueError: rejected+=1
        delays.append((int(r['recv_wall_ns'])-end)/1e6)
    report=dict(scans=len(scans),accepted=accepted,rejected=rejected,imu_samples=len(samples),scan_end_to_receipt_ms_median=float(np.median(delays)),scan_end_to_receipt_ms_p95=float(np.percentile(delays,95)),odometry_available=False,depth_pixels_available=False,clock_calibrated=False,valid=False)
    print(json.dumps(report,indent=2)); return report
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('archive'); a.add_argument('--output',type=Path,default=Path('runs/perception_stage5.npz')); args=a.parse_args(); replay(args.archive,args.output)
