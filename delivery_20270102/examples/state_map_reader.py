"""Read-only ROS diagnostic example; never authorizes control."""
import json,time
from pathlib import Path
import numpy as np
import rclpy
from std_msgs.msg import String
rclpy.init(); node=rclpy.create_node('br1_hlc_readonly_example'); latest=None
path=Path('runs/team_diagnostic/perception_costmap.npz')
def cb(msg):
    global latest
    latest=json.loads(msg.data)
node.create_subscription(String,'/br1/pose_common_diagnostic',cb,50)
try:
    while rclpy.ok():
        rclpy.spin_once(node,timeout_sec=.1)
        if not latest or not latest.get('diagnostic_pose_valid'): continue
        now=time.time_ns()
        if not 0<=now-latest['stamp_ns']<=300_000_000: continue
        try:
            with np.load(path,allow_pickle=False) as d:
                if str(d['frame_id'])!=latest['frame_id'] or int(d['frame_epoch'])!=latest['frame_epoch']: continue
                if not 0<=now-int(d['stamp_ns'])<=300_000_000: continue
                print('DIAGNOSTIC ONLY',latest['candidate_mppi_state'],int(d['sequence']), 'control_allowed=False')
        except (OSError,ValueError,KeyError): continue
finally:
    node.destroy_node(); rclpy.shutdown()
