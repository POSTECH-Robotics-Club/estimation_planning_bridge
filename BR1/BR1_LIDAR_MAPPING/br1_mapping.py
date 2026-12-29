#!/usr/bin/env python3
"""Read-only BR1 LiDAR correction and costmap prototype: demo/replay/live."""
import argparse, base64, csv, dataclasses, io, json, math, os, threading, time, zipfile
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
from br1_mapping_core import Config, Scan, Attitudes, FixedAttitude, ImuFilter, rotation, process, empty

ROOT=Path(__file__).resolve().parent
LAYERS=('occupancy','costmap','obstacle_cost','age_ms','observation_mask')

def load_replay(path):
    with zipfile.ZipFile(path) as z:
        names={n.replace('\\','/').split('/')[-1]:n for n in z.namelist()}
        def rows(name): return csv.DictReader(io.StringIO(z.read(names[name]).decode('utf-8-sig')))
        ranges=np.load(io.BytesIO(z.read(names['lidar_ranges.npy'])),allow_pickle=False)
        scans=[]
        for n,row in enumerate(rows('lidar_scans.csv')):
            scans.append(Scan(int(row['stamp_ns']),*[float(row[k]) for k in
                ('angle_min','angle_increment','time_increment','range_min','range_max')],
                ranges[n,:int(row['n'])]))
        f=ImuFilter(); samples=[]
        for row in rows('stm32_telemetry.csv'):
            t=int(row['recv_wall_ns'])
            if samples and t<=samples[-1][0]: continue
            p,r,ok=f.step(t,*[float(row[k]) for k in ('ax_g','ay_g','az_g','gx_dps','gy_dps')])
            samples.append((t,p,r,ok))
        t,p,r,v=zip(*samples)
        return scans,Attitudes(t,p,r,v)

def demo_scan(i,c,seed=61,sensor_yaw_deg=-90.):
    # Synthetic fixed vertical cylinders; each distance is a ray/column intersection.
    centers=np.random.default_rng(seed).uniform(-1.6,1.6,(12,2))
    centers=centers[np.linalg.norm(centers,axis=1)>.65]
    radii=np.linspace(.12,.24,len(centers))
    angles=np.linspace(-np.pi,np.pi,720,endpoint=False)
    pitch=12*np.sin(i/30);roll=4*np.sin(i/43)
    p,r=np.deg2rad([pitch,roll])
    origin=rotation(r,p,np.array([c.lidar_xyz]))[0]
    origin[2]+=c.wheel_radius_m
    # Physical simulated sensor mounting is independent of the correction setting.
    a=angles+np.deg2rad(sensor_yaw_deg)
    v=rotation(r,p,np.column_stack((np.cos(a),np.sin(a),np.zeros(len(a)))))
    d=v[:,:2]; aa=np.sum(d*d,axis=1)
    ranges=np.full(len(a),np.inf)
    for center,radius in zip(centers,radii):
        u=origin[:2]-center
        b=d@u; disc=b*b-aa*(u@u-radius*radius)
        t=(-b-np.sqrt(np.maximum(disc,0)))/aa
        z=origin[2]+t*v[:,2]
        m=(disc>=0)&(t>.1)&(z>=0)&(z<=1.)
        ranges[m]=np.minimum(ranges[m],t[m])
    # Also simulate ground hits, so height filtering is exercised.
    t=np.divide(-origin[2],v[:,2],out=np.full(len(a),np.inf),where=v[:,2]<-1e-8)
    m=(v[:,2]<-1e-8)&(t>.1)
    ranges[m]=np.minimum(ranges[m],t[m])
    return Scan(time.time_ns(),angles[0],angles[1]-angles[0],.1/720,.1,12.,ranges), FixedAttitude(pitch,roll)

def calibration_scan():
    """Fixed synthetic fixture: nearest target is +90° in sensor axes."""
    angles=np.linspace(-np.pi,np.pi,720,endpoint=False)
    ranges=np.full(len(angles),np.inf)
    # Nearby panel: +90 degrees sensor bearing (front after -90 correction).
    mask=np.abs(angles-np.pi/2)<=np.deg2rad(10)
    ranges[mask]=.80/np.sin(angles[mask])
    # Farther panel on the opposite side of the scan, to reveal reflections.
    mask=np.abs(angles)<=np.deg2rad(8)
    ranges[mask]=1.4/np.cos(angles[mask])
    return Scan(time.time_ns(),angles[0],angles[1]-angles[0],.1/720,.1,12.,ranges),FixedAttitude(0,0)

class CsvTail:
    """Reads the existing dashboard/log CSV without opening STM32 serial."""
    def __init__(self,path):
        self.path=Path(path); self.file=None; self.history=deque(maxlen=2500); self.filter=ImuFilter()
    def poll(self):
        if not self.path.exists(): return
        if self.file is None:
            self.file=self.path.open('r',encoding='utf-8-sig',newline='')
            line=self.file.readline()
            if not line.endswith('\n'):
                self.file.close();self.file=None;return
            self.header=next(csv.reader([line]))
            need={'host_time_s','corrected_pitch_deg','imu_data_valid','ax_g','ay_g','az_g','gx_dps','gy_dps'}
            if not need.issubset(self.header): raise ValueError('CSV missing '+str(need-set(self.header)))
            # Start at recent rows, so a very large robot log does not block.
            if self.path.stat().st_size>1024*1024:
                self.file.seek(self.path.stat().st_size-1024*1024);self.file.readline()
        for _ in range(6000):
            pos=self.file.tell(); line=self.file.readline()
            if not line.endswith('\n'):
                self.file.seek(pos);break
            row=dict(zip(self.header,next(csv.reader([line]))))
            try:
                t=round(float(row['host_time_s'])*1e9)
                if self.history and t<=self.history[-1][0]: continue
                ok=float(row['imu_data_valid'])==1
                if ok:
                    p,r,good=self.filter.step(t,*[float(row[k]) for k in
                        ('ax_g','ay_g','az_g','gx_dps','gy_dps','corrected_pitch_deg')])
                else: self.filter=ImuFilter();p=r=np.nan;good=False
                self.history.append((t,p,r,ok and good))
            except (KeyError,ValueError,OverflowError): continue
    def attitude(self):
        self.poll()
        if len(self.history)<2:return None
        return Attitudes(*zip(*self.history))
    def close(self):
        if self.file:self.file.close()

def invalid(c, reason):
    return dict(**empty(c),sensor_xy=np.empty((0,2)),raw_xy=np.empty((0,2)),corrected_xyz=np.empty((0,3)),
                obstacle_xy=np.empty((0,2)),valid=False,reason=reason,pitch_deg=None,roll_deg=None,
                raw_count=0,corrected_count=0,obstacle_count=0,occupied_count=0,nearest_m=None,nearest_xy=None,nearest_bearing_deg=None,
                stamp_ns=0,origin_x=-c.width*c.resolution/2,origin_y=-c.height*c.resolution/2,
                resolution=c.resolution,width=c.width,height=c.height)

class Display:
    def __init__(self,mode,c,out,attitude_source):
        self.mode=mode;self.c=c;self.out=out;self.attitude_source=attitude_source;self.lock=threading.Lock(); self.seq=0
        self.publish(invalid(c,'Waiting for measurements'))
    def publish(self,f):
        self.seq+=1
        # Never claim planner-valid odom. Local points are diagnostic only.
        meta=dict(source=self.mode,attitude_source=self.attitude_source,sequence=self.seq,frame_id='base_footprint_local',
                  valid_for_navigation=False,frame_epoch=0,schema_version=1,
                  origin_yaw=0.,clock=('synthetic' if self.mode=='demo' else 'host_wall_approx'),
                  map_valid=bool(f['valid']), robot_length=self.c.robot_length,
                  robot_width=self.c.robot_width,collision_radius=float(self.c.collision_radius),
                  inflation_radius=self.c.inflation_radius,yaw_deg=self.c.yaw_deg,direction=self.c.direction,
                  margin=self.c.margin)
        # Export same arrays shown in browser; overwrite atomically.
        if self.out:
            self.out.parent.mkdir(parents=True,exist_ok=True)
            tmp=self.out.with_name(self.out.name+'.tmp')
            with tmp.open('wb') as fp:
                np.savez_compressed(fp,**{k:v for k,v in f.items() if v is not None and k!='valid'},
                    **meta,valid=False)
            os.replace(tmp,self.out)
        jsonframe={k:v for k,v in f.items() if k not in LAYERS and not isinstance(v,np.ndarray)}
        jsonframe.update(meta)
        for k in ('sensor_xy','raw_xy','corrected_xyz','obstacle_xy'):
            jsonframe[k]=np.round(f[k],4).tolist()
        for k in ('occupancy','obstacle_cost','costmap'):
            jsonframe[k]=base64.b64encode(f[k].tobytes()).decode('ascii')
        payload=json.dumps(jsonframe,allow_nan=False,separators=(',',':')).encode()
        with self.lock:self.payload=payload

def web(display,port):
    html=(ROOT/'dashboard.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':
                body=html;typ='text/html; charset=utf-8'
            elif self.path=='/api/frame':
                with display.lock:body=display.payload
                typ='application/json'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',typ)
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print(f'Dashboard: http://127.0.0.1:{port}',flush=True)
    return server

def live(args,c,disp):
    import rclpy
    from sensor_msgs.msg import LaserScan
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init(args=[])
    node=rclpy.create_node('br1_lidar_mapping')
    queue=deque(maxlen=12)
    def cb(m):
        stamp=int(m.header.stamp.sec)*1_000_000_000+int(m.header.stamp.nanosec)
        queue.append((time.monotonic(),Scan(stamp,m.angle_min,m.angle_increment,
                     m.time_increment,m.range_min,m.range_max,np.asarray(m.ranges,float))))
    sub=node.create_subscription(LaserScan,args.topic,cb,qos_profile_sensor_data)
    tail=CsvTail(args.dashboard_csv) if args.dashboard_csv else None
    fixed=FixedAttitude(*args.fixed_attitude) if args.fixed_attitude else None
    last=time.monotonic();stale=False
    try:
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.025)
            if tail:tail.poll()
            now=time.monotonic()
            if queue:
                arrival,s=queue[0]
                age=(time.time_ns()-s.stamp_ns)*1e-9
                if not 0<=age<=1:
                    queue.popleft();disp.publish(invalid(c,'Invalid/stale ROS header clock'));stale=True;continue
                attitude=fixed or tail.attitude()
                end=s.stamp_ns+round(max(0,len(s.ranges)-1)*s.time_increment*1e9)
                # Wait briefly for IMU covering last ray; never extrapolate.
                if tail and (attitude is None or attitude.t[-1]<end) and now-arrival<.23:
                    continue
                queue.popleft()
                try:
                    f=process(s,attitude,c) if attitude else invalid(c,'Waiting for IMU CSV')
                except (ValueError,OverflowError):f=invalid(c,'Invalid scan timing')
                disp.publish(f);last=now;stale=False
            elif now-last>.5 and not stale:
                disp.publish(invalid(c,'No fresh /scan (timeout)'));stale=True
    finally:
        disp.publish(invalid(c,'Live reader stopped'))
        if tail:tail.close()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['demo','replay','live'])
    ap.add_argument('archive',nargs='?',help='team_data.zip for replay')
    ap.add_argument('--config',type=Path,default=ROOT/'config.json')
    ap.add_argument('--yaw-deg',type=float,help='Override config mounting yaw; +X forward, +Y left')
    ap.add_argument('--calibration',action='store_true',help='Demo: fixed front target in sensor +Y; no robot required')
    ap.add_argument('--demo-sensor-yaw-deg',type=float,default=-90.,help='Physical simulated mounting, independent of correction yaw')
    ap.add_argument('--port',type=int,default=8766)
    ap.add_argument('--topic',default='/scan')
    ap.add_argument('--dashboard-csv',type=Path)
    ap.add_argument('--fixed-attitude',type=float,nargs=2,metavar=('PITCH_DEG','ROLL_DEG'))
    ap.add_argument('--seed',type=int,default=61,help='Synthetic obstacle positions')
    ap.add_argument('--frames',type=int,default=0,help='Stop after N frames (demo/replay); replay defaults to one loop repeated')
    ap.add_argument('--headless',action='store_true',help='No browser server; fast replay; requires finite frame count for demo')
    ap.add_argument('--output',type=Path,default=ROOT/'runs'/'latest.npz')
    args=ap.parse_args()
    if args.frames<0:ap.error("frames must be nonnegative")
    if args.mode=='replay' and not args.archive:ap.error('replay requires team_data.zip')
    if args.headless and args.mode=='demo' and args.frames<=0:ap.error('headless demo requires --frames')
    if args.mode=='live' and bool(args.dashboard_csv)==bool(args.fixed_attitude):
        ap.error('live requires exactly one attitude source: --dashboard-csv or --fixed-attitude')
    c=Config(**json.loads(args.config.read_text(encoding='utf-8')))
    if args.yaw_deg is not None:c=dataclasses.replace(c,yaw_deg=args.yaw_deg)
    if args.calibration and args.mode!='demo':ap.error('--calibration requires demo mode')
    if not np.isfinite([c.yaw_deg,args.demo_sensor_yaw_deg]).all():ap.error('yaw must be finite')
    print(f'Config: {args.config.resolve()} | yaw={c.yaw_deg:+.1f} deg | direction={c.direction:+d} | cell={c.resolution:.3f} m | collision={c.collision_radius:.3f} m | inflation={c.inflation_radius:.3f} m',flush=True)
    if c.direction not in (-1,1) or c.resolution<=0 or min(c.width,c.height)<=0 or c.inflation_radius<=c.collision_radius:
        ap.error('invalid configuration')
    source={"demo":"synthetic attitude","replay":"archived IMU (approximate wall clock)","live":"fixed assumed attitude" if args.fixed_attitude else "dashboard IMU (approximate wall clock)"}[args.mode]
    disp=Display(args.mode,c,args.output,"synthetic front-target calibration" if args.calibration else source);server=None
    if not args.headless:server=web(disp,args.port)
    good=total=0
    try:
        if args.mode=='live':live(args,c,disp);return
        if args.mode=='replay':scans,attitude=load_replay(args.archive)
        limit=args.frames or (len(scans) if args.headless and args.mode=='replay' else 0)
        while not limit or total<limit:
            if args.mode=='demo':
                scan,att=calibration_scan() if args.calibration else demo_scan(total,c,args.seed,args.demo_sensor_yaw_deg);pause=.1
            else:
                i=total%len(scans);scan=scans[i];att=attitude
                pause=(scans[i+1].stamp_ns-scan.stamp_ns)*1e-9 if i+1<len(scans) else .1
                pause=max(.02,min(.5,pause))
            f=process(scan,att,c);disp.publish(f);good+=f['valid'];total+=1
            if total==1 or total%50==0:print(f'[{args.mode}] frames={total} valid={good} pitch={f["pitch_deg"]} occupied={f["occupied_count"]} bearing={f["nearest_bearing_deg"]}',flush=True)
            if not args.headless:time.sleep(pause)
    except KeyboardInterrupt:pass
    finally:
        if server:server.shutdown();server.server_close()
        print(f'Completed: {good}/{total} diagnostic frames. Output: {args.output}',flush=True)

if __name__=='__main__':main()
