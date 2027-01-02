"""Read-only experimental sensor bridge. Never issues motor commands."""
import argparse, json, time, math
from pathlib import Path
from collections import deque
import numpy as np
from fusion_demo import transform, depth_points, rot, N
from tracking_demo import EvidenceGrid, Tracker, cluster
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
        for (a,p),(b,q) in zip(self.samples,list(self.samples)[1:]):
            if a<=stamp<=b and b-a<=80_000_000:
                d=q-p; d[2:]=(d[2:]+np.pi)%(2*np.pi)-np.pi
                return p+d*((stamp-a)/(b-a))
        raise ValueError('pose unavailable or stale')

class Pipeline:
    def __init__(self): self.poses=PoseBuffer(); self.grid=EvidenceGrid(); self.tracker=Tracker(); self.epoch=None; self.seq=0
    def scan(self,ranges,angle_min,increment,stamp,beam_ns,translation,yaw=-90):
        out=[]
        for i,r in enumerate(ranges):
            if not np.isfinite(r) or not .1<=r<=5: continue
            a=angle_min+i*increment+np.deg2rad(yaw); p=np.array([[r*np.cos(a),r*np.sin(a),0.]])
            out.append(transform(p,np.asarray(translation),self.poses.at(stamp+i*beam_ns))[0])
        return np.asarray(out).reshape(-1,3)
    def depth(self,image,intrinsics,stamp,translation):
        return transform(depth_points(image,*intrinsics),np.asarray(translation),self.poses.at(stamp))
    def update(self,stamp,lp,dp,lidar_stamp=None,depth_stamp=None):
        pose=self.poses.at(stamp)
        if self.epoch!=self.poses.epoch: self.grid=EvidenceGrid(); self.tracker=Tracker(); self.epoch=self.poses.epoch
        self.grid.move(*pose[:2]); self.grid.update([(lp,1),(dp,2)],np.zeros((N,N),bool),stamp)
        tracks=self.tracker.update(cluster(np.vstack([lp,dp])),stamp); self.seq+=1
        s=self.grid.snapshot(stamp,self.seq); s.update(header(stamp,self.seq,False,self.epoch)); s['dynamic_id']=np.full((N,N),-1,np.int32)
        t=dict(header(stamp,self.seq,False,self.epoch),obstacles=tracks)
        h=dict(header(stamp,self.seq,False,self.epoch),lidar_valid=lidar_stamp is not None,depth_valid=depth_stamp is not None,pose_transform_valid=True,tracking_valid=False,lidar_last_measurement_ns=lidar_stamp,depth_last_measurement_ns=depth_stamp,error_code=2,simulation=False)
        s["robot_x"] = float(pose[0])
        s["robot_y"] = float(pose[1])
        s["robot_yaw"] = float(pose[2])
        s["robot_roll"] = float(pose[3])
        s["robot_pitch"] = float(pose[4])
        validate(s,t,h,stamp); return s,t,h

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--live',action='store_true'); ap.add_argument('--pose-topic',default='/br1/pose'); ap.add_argument('--output',type=Path,default=Path('runs/perception_stage4.npz')); a=ap.parse_args()
    if not a.live: ap.error('Use --live on Jetson, or run unit tests offline')
    import rclpy
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import String
    import pyrealsense2 as rs
    rclpy.init(); node=rclpy.create_node('br1_perception_readonly'); p=Pipeline(); scans=deque(maxlen=1); depths=deque(maxlen=1)
    def pose_cb(m):
        try:
            d=json.loads(m.data); p.poses.add(int(d['stamp_ns']),[d[k] for k in ('x','y','yaw','roll','pitch')],int(d['frame_epoch'])) if d['valid'] else p.poses.samples.clear()
        except (ValueError,KeyError,TypeError): p.poses.samples.clear()
    node.create_subscription(String,a.pose_topic,pose_cb,20); node.create_subscription(LaserScan,'/scan',scans.append, rclpy.qos.qos_profile_sensor_data)
    cam=rs.pipeline(); cfg=rs.config(); cfg.enable_stream(rs.stream.depth,640,480,rs.format.z16,30); profile=cam.start(cfg); scale=profile.get_device().first_depth_sensor().get_depth_scale()
    try:
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.01)
            frames=cam.poll_for_frames()
            if frames:
                f=frames.get_depth_frame()
                if f and f.get_frame_timestamp_domain()==rs.timestamp_domain.global_time:
                    intr=f.profile.as_video_stream_profile().intrinsics; depths.append((int(f.get_timestamp()*1e6),np.asanyarray(f.get_data()).copy()*scale,(intr.fx,intr.fy,intr.ppx,intr.ppy)))
            if not scans or not p.poses.samples: continue
            m=scans[0]; stamp=m.header.stamp.sec*10**9+m.header.stamp.nanosec; end=stamp+round((len(m.ranges)-1)*m.time_increment*1e9)
            if p.poses.samples[-1][0]<end: continue
            scans.clear()
            try:
                if not 0<=time.time_ns()-end<=300_000_000: raise ValueError('scan clock/stale')
                lp=p.scan(m.ranges,m.angle_min,m.angle_increment,stamp,round(m.time_increment*1e9),[.0009,-.0016,.265]); dp=np.empty((0,3)); ds=None
                if depths and abs(depths[0][0]-end)<=80_000_000 and depths[0][0]<=end:
                    ds,img,intr=depths.pop(); dp=p.depth(img,intr,ds,[.0255,.0175,.0205])
                s,t,h=p.update(end,lp,dp,stamp,ds); publish(a.output,s,t,h); print('diagnostic',s['sequence'],len(lp),len(dp),flush=True)
            except ValueError as e: print('Rejected:',e,flush=True)
    finally: cam.stop(); node.destroy_node(); rclpy.shutdown()
if __name__=='__main__': main()
