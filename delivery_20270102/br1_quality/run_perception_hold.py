"""Read-only experimental sensor bridge. Never issues motor commands."""
from bisect import bisect_left
import threading
from quality import Report, annotate, inspect_map, fresh, output_row, save_json
import argparse, json, time, math
from pathlib import Path
from collections import deque
import numpy as np
from fusion_demo import transform, depth_points, rot, N, RES
from tracking_demo import EvidenceGrid
from dynamic_tracking import MotionTracker
from depth_evidence import free_height_bands,ALL_BANDS,HEIGHT_EDGES
from stage3 import header, publish, validate

class PoseBuffer:
    def __init__(self): self.samples=deque(maxlen=500); self.epoch=None
    def add(self, stamp, pose, epoch=0):
        pose=np.asarray(pose,float)
        if pose.shape!=(5,) or not np.isfinite(pose).all(): raise ValueError('pose')
        if epoch!=self.epoch: self.samples.clear(); self.epoch=epoch
        if self.samples and stamp<=self.samples[-1][0]: return
        self.samples.append((stamp,pose))
    def at(self, stamp):
        if len(self.samples)<2:
            raise ValueError('pose unavailable')
        i=max(1,bisect_left(self.samples,stamp,key=lambda item:item[0]))
        if i<len(self.samples):
            a,p=self.samples[i-1]
            b,q=self.samples[i]
            if a<=stamp<=b and b-a<=80_000_000:
                d=q-p; d[2:]=(d[2:]+np.pi)%(2*np.pi)-np.pi
                return p+d*((stamp-a)/(b-a))
        raise ValueError('pose unavailable or stale')

class DepthHold:
    """Keep one measured cloud in odom coordinates, never re-observe it."""
    def __init__(self):
        self.stamp=None
        self.cloud=np.empty((0,3))
        self.cells=np.empty((0,2),int)

    def observe(self, stamp, points, now):
        if stamp is None or not 0<=now-stamp<=80_000_000:
            return False
        if self.stamp is not None and stamp<=self.stamp:
            return False
        points=points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return False
        self.stamp=int(stamp)
        self.cloud=points.copy()
        z=points[:,2]
        xy=points[(z>=.04)&(z<=.4),:2]
        self.cells=np.floor(xy/RES).astype(int)
        return True

    def overlay(self,s,origin,fresh):
        mask=np.zeros((N,N),bool)
        ij=self.cells-origin
        i,j=ij[((ij>=0)&(ij<N)).all(axis=1)].T
        mask[j,i]=True
        age=-1 if self.stamp is None else (s['stamp_ns']-self.stamp)//1_000_000
        current_lidar=(s['observation_mask']&9)==1
        # Preserve newer LiDAR timestamps on overlapping cells.
        newer=mask & ((s['occupancy']!=100)|(s['age_ms']>age))
        s['age_ms'][newer]=65535 if age>65534 else max(0,age)
        s['occupancy'][mask]=100
        s['observation_mask'][mask & ~current_lidar]=2
        s['observation_mask'][mask]|=2
        s['observation_mask'][mask]&=np.uint8(251)
        if not fresh:
            s['observation_mask'][mask & ~current_lidar]|=8
        s.update(depth_mode='LIVE' if fresh else ('HOLD' if self.stamp is not None else 'WAIT'),
                 depth_stamp_ns=self.stamp if self.stamp is not None else -1,
                 depth_age_ms=age,depth_points=len(self.cloud),depth_mask=mask,
                 depth_held_mask=mask & ~current_lidar & (not fresh))

class Pipeline:
    def __init__(self): self.poses=PoseBuffer(); self.grid=EvidenceGrid(); self.fused_grid=EvidenceGrid(); self.tracker=MotionTracker(); self.epoch=None; self.seq=0; self.hold=DepthHold()
    def scan(self,ranges,angle_min,increment,stamp,beam_ns,translation,yaw=-90):
        out=[]
        for i,r in enumerate(ranges):
            if not np.isfinite(r) or not .1<=r<=5: continue
            a=angle_min+i*increment+np.deg2rad(yaw); p=np.array([[r*np.cos(a),r*np.sin(a),0.]])
            out.append(transform(p,np.asarray(translation),self.poses.at(stamp+i*beam_ns))[0])
        return np.asarray(out).reshape(-1,3)
    def depth(self,image,intrinsics,stamp,translation):
        return transform(depth_points(image,*intrinsics),np.asarray(translation),self.poses.at(stamp))
    def update(self,stamp,lp,dp,lidar_stamp=None,depth_stamp=None,depth_image=None,depth_intrinsics=None):
        pose=self.poses.at(stamp)
        if self.epoch!=self.poses.epoch: self.grid=EvidenceGrid(); self.fused_grid=EvidenceGrid(); self.tracker=MotionTracker(); self.epoch=self.poses.epoch; self.hold=DepthHold()
        fresh=self.hold.observe(depth_stamp,dp,stamp)
        dp=self.hold.cloud if fresh else np.empty((0,3))
        self.grid.move(*pose[:2]); self.grid.update([(lp,1)],np.zeros((N,N),bool),stamp)
        self.fused_grid.move(*pose[:2])
        bands=np.zeros((N,N),np.uint16)
        evaluated=bool(fresh and depth_image is not None and depth_intrinsics is not None)
        if evaluated:
            bands=free_height_bands(depth_image,depth_intrinsics,self.poses.at(depth_stamp),
                                    [.0255,.0175,.0205],self.fused_grid.origin)
        free=bands==ALL_BANDS
        self.fused_grid.update([(lp,1)],free,stamp,free_stamp=depth_stamp)
        tracks=self.tracker.update(lp,dp,stamp,depth_stamp if fresh else None); self.seq+=1
        s=self.fused_grid.snapshot(stamp,self.seq); s.update(header(stamp,self.seq,False,self.epoch)); s['dynamic_id']=np.full((N,N),-1,np.int32)
        t=dict(header(stamp,self.seq,False,self.epoch),obstacles=tracks)
        h=dict(header(stamp,self.seq,False,self.epoch),lidar_valid=lidar_stamp is not None,depth_valid=fresh,pose_transform_valid=True,tracking_valid=False,lidar_last_measurement_ns=lidar_stamp,depth_last_measurement_ns=self.hold.stamp,error_code=0,simulation=False)
        s["robot_x"] = float(pose[0])
        s["robot_y"] = float(pose[1])
        s["robot_yaw"] = float(pose[2])
        s["robot_roll"] = float(pose[3])
        s["robot_pitch"] = float(pose[4])
        s["lidar_occupancy"] = self.grid.occ.copy()
        s["free_height_mask"] = bands
        s["height_band_edges_m"] = HEIGHT_EDGES.astype(np.float32)
        s["height_mask_evaluated"] = evaluated
        s["height_mask_stamp_ns"] = np.int64(depth_stamp if evaluated else -1)
        # Free-height mask describes this fresh observation, not unseen columns.
        self.hold.overlay(s,self.grid.origin,fresh)
        s['dynamic_id']=self.tracker.labels(s,lp,dp,stamp,depth_stamp if fresh else None,tracks)
        h['tracking_diagnostic_available']=True
        h['free_height_evaluated']=evaluated
        h['dynamic_label_count']=int(np.count_nonzero(s['dynamic_id']>=0))
        annotate(s,h)
        return s,t,h


class Camera:
    def __init__(self):
        self.count=0
        self.matched_frame=None
        self.frames=deque(maxlen=24)
        self.lock=threading.Lock()
        self.stop=threading.Event()

    def run(self):
        while not self.stop.is_set():
            started=False
            try:
                import pyrealsense2 as rs
                cam=rs.pipeline()
                cfg=rs.config()
                cfg.enable_stream(rs.stream.depth,640,480,rs.format.z16,30)
                profile=cam.start(cfg)
                started=True
                sensor=profile.get_device().first_depth_sensor()
                scale=sensor.get_depth_scale()
                if sensor.supports(rs.option.global_time_enabled):
                    if not sensor.get_option(rs.option.global_time_enabled):
                        sensor.set_option(rs.option.global_time_enabled,1)
                last=time.monotonic()
                while not self.stop.is_set():
                    frame=cam.wait_for_frames(1500).get_depth_frame()
                    if time.monotonic()-last>4:
                        raise RuntimeError('No synchronized depth timestamp')
                    if not frame or frame.get_frame_timestamp_domain()!=rs.timestamp_domain.global_time:
                        continue
                    stamp=int(frame.get_timestamp()*1e6)
                    if abs(time.time_ns()-stamp)>500_000_000:
                        continue
                    last=time.monotonic()
                    k=frame.profile.as_video_stream_profile().intrinsics
                    image=np.asarray(frame.get_data(),dtype=np.float32)*scale
                    with self.lock:
                        self.count+=1
                        self.frames.append((stamp,image,(k.fx,k.fy,k.ppx,k.ppy)))
            except (ImportError,RuntimeError,ValueError,OSError,AttributeError) as e:
                print('Depth unavailable, retry in 2s:',e,flush=True)
            finally:
                if started:
                    try: cam.stop()
                    except RuntimeError: pass
            self.stop.wait(2)

    def match(self,p,end):
        self.matched_frame=None
        with self.lock:
            frames=list(self.frames)
        for stamp,image,k in sorted(frames,key=lambda v:v[0],reverse=True):
            if not 0<=end-stamp<=80_000_000: continue
            if p.hold.stamp is not None and stamp<=p.hold.stamp: continue
            try: points=p.depth(image,k,stamp,[.0255,.0175,.0205])
            except ValueError: continue
            if len(points):
                self.matched_frame=(image,k)
                return stamp,points
        return None,np.empty((0,3))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',action='store_true',required=True)
    ap.add_argument('--team-diagnostic',action='store_true',help='native team frame, never control-valid')
    ap.add_argument('--pose-topic',default='/br1/pose')
    ap.add_argument('--output',type=Path,default=Path('runs/perception_stage4.npz'))
    ap.add_argument('--no-free',action='store_true',help='disable expensive experimental depth-column checks')
    ap.add_argument('--free-hz',type=float,default=2.,help='maximum fresh depth coverage checks per second')
    a=ap.parse_args()
    if not math.isfinite(a.free_hz) or a.free_hz<=0: ap.error('--free-hz must be positive')
    import rclpy
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import String
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init()
    node=rclpy.create_node('br1_perception_readonly')
    p=Pipeline()
    scans=deque(maxlen=5)
    cam=Camera()
    stats=Report(a.output.parent/'quality','fusion')
    previous=None
    received=0
    last_scan=None
    def pose_cb(m):
        try:
            d=json.loads(m.data)
            if a.team_diagnostic:
                if d.get('diagnostic_pose_valid') is not True or d.get('frame_id')!='team_shadow_odom': raise ValueError('invalid diagnostic pose')
            elif d['valid'] is not True or d.get('frame_id')!='odom': raise ValueError('invalid')
            epoch=int(d['frame_epoch'])
            if epoch!=p.poses.epoch: scans.clear()
            p.poses.add(int(d['stamp_ns']),[d[k] for k in ('x','y','yaw','roll','pitch')],epoch)
        except (ValueError,KeyError,TypeError):
            p.poses.samples.clear()
            scans.clear()
    def scan_cb(m):
        if not len(m.ranges) or not math.isfinite(m.time_increment) or m.time_increment<0: return
        nonlocal received,last_scan
        received+=1
        stamp=m.header.stamp.sec*10**9+m.header.stamp.nanosec
        step=round(m.time_increment*1e9)
        last_scan=stamp+step*(len(m.ranges)-1)
        scans.append((stamp+step*(len(m.ranges)-1),stamp,step,m))
    node.create_subscription(String,a.pose_topic,pose_cb,50)
    node.create_subscription(LaserScan,'/scan',scan_cb,qos_profile_sensor_data)
    worker=threading.Thread(target=cam.run,daemon=True)
    worker.start()
    last=0
    last_free=0
    def health_wait(code):
        now=time.time_ns()
        with cam.lock:
            capture=cam.frames[-1][0] if cam.frames else None
        save_json(stats.root/'perception_health.json',dict(
            status_time_ns=now,stamp_ns=previous[2] if previous else None,
            sequence=previous[1] if previous else None,frame_id='team_shadow_odom' if a.team_diagnostic else 'odom',
            frame_epoch=p.poses.epoch,valid=False,lidar_valid=bool(fresh(now,last_scan)),
            depth_valid=False,pose_transform_valid=False,tracking_valid=False,
            pose_input_fresh=bool(p.poses.samples and fresh(now,p.poses.samples[-1][0])),
            depth_input_fresh=bool(fresh(now,capture)),
            lidar_last_measurement_ns=last_scan,depth_last_measurement_ns=p.hold.stamp,
            depth_last_capture_ns=capture,error_code=code,diagnostic_only=True))
    report=time.monotonic()
    recent=deque(maxlen=100)
    try:
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.01)
            drain_start = time.monotonic()
            for _ in range(64):
                if time.monotonic() - drain_start > .020:
                    break
                rclpy.spin_once(node,timeout_sec=0)
            if time.monotonic()-report>.5:
                now=time.time_ns()
                ok=len(p.poses.samples)>=2 and fresh(now,p.poses.samples[-1][0])
                code=128 | (0 if ok else 2) | (0 if fresh(now,last_scan) else 1)
                stats.write(code,scan_count=received,camera_count=cam.count,pose_count=len(p.poses.samples),
                            detail=f'scans={len(scans)} poses={len(p.poses.samples)}')
                health_wait(code)
                report=time.monotonic()
            if not scans or len(p.poses.samples)<2: continue
            ready=[r for r in scans if last<r[0]<=p.poses.samples[-1][0]]
            if not ready: continue
            end,stamp,step,m=max(ready,key=lambda r:r[0])
            last=end
            try:
                if not 0<=time.time_ns()-end<=300_000_000: raise ValueError('stale scan')
                start=time.perf_counter_ns()
                lp=p.scan(m.ranges,m.angle_min,m.angle_increment,stamp,step,[.0009,-.0016,.265])
                if not len(lp): raise ValueError('empty scan')
                ds,dp=cam.match(p,end)
                evaluate=cam.matched_frame is not None and not a.no_free and end-last_free>=1e9/a.free_hz
                im,k=cam.matched_frame if evaluate else (None,None)
                if evaluate: last_free=end
                s,t,h=p.update(end,lp,dp,stamp,ds,im,k)
                if a.team_diagnostic:
                    for obj in (s,t,h): obj['frame_id']='team_shadow_odom'
                    h['pose_transform_valid']=False
                    h['diagnostic_pose_transform']=True
                if time.time_ns()-end>300_000_000: raise ValueError('processing delay')
                errors=inspect_map(s,t,h,time.time_ns(),previous)
                if errors:
                    stats.write(64,detail=','.join(errors),schema='FAIL')
                    health_wait(64)
                    continue
                writing=time.perf_counter_ns()
                publish(a.output,s,t,h)
                previous=(p.epoch,p.seq,end)
                save_json(stats.root/'perception_health.json',dict(h,status_time_ns=time.time_ns()))
                output_row(stats,s,h,start,writing,scan_count=received,camera_count=cam.count,pose_count=len(p.poses.samples))
                report=time.monotonic()
                recent.append(h['depth_valid'])
                print('diagnostic',s['sequence'],len(lp),len(dp),s['depth_mode'],
                      'depth_age_ms',s['depth_age_ms'],'fresh',sum(recent),'/',len(recent),flush=True)
            except (ValueError,OverflowError) as e:
                code=32 | (2 if 'pose' in str(e) else 0) | (16 if 'stale' in str(e) or 'delay' in str(e) else 0)
                stats.write(code,detail=str(e)); health_wait(code)
    except KeyboardInterrupt: pass
    finally:
        health_wait(128)
        stats.close()
        cam.stop.set()
        worker.join(3)
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()
