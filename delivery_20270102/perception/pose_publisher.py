"""Publish already time-aligned pose JSONL from an estimator; no serial access."""
import json,sys,math,time

def validate_pose(d):
    if not isinstance(d['stamp_ns'],int) or d['stamp_ns']<=0 or not isinstance(d['frame_epoch'],int) or not isinstance(d['valid'],bool): raise ValueError('header')
    if not all(math.isfinite(float(d[k])) for k in ('x','y','yaw','roll','pitch')): raise ValueError('pose')
    return d

def main():
    import rclpy
    from std_msgs.msg import String
    rclpy.init(); node=rclpy.create_node('br1_pose_adapter'); pub=node.create_publisher(String,'/br1/pose',20)
    try:
        for line in sys.stdin:
            try:
                d=validate_pose(json.loads(line)); d['valid']=d['valid'] and 0<=time.time_ns()-d['stamp_ns']<=300_000_000
                pub.publish(String(data=json.dumps(d))); rclpy.spin_once(node,timeout_sec=0)
            except (ValueError,KeyError,TypeError): print('Rejected pose',file=sys.stderr)
    finally: node.destroy_node(); rclpy.shutdown()
if __name__=='__main__': main()
