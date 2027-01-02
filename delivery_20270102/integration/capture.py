"""Read-only ROS capture and unique fresh state rate measurement."""
import argparse,json,time,shutil
from pathlib import Path
import rclpy
from std_msgs.msg import String
p=argparse.ArgumentParser();p.add_argument('--seconds',type=int,default=60);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
rclpy.init();n=rclpy.create_node('br1_integration_capture');seen=set();ages=[];maps=set();start=time.monotonic();f=(a.output/'state.jsonl').open('w')
def cb(m):
    d=json.loads(m.data);now=time.time_ns();f.write(json.dumps(dict(received_ns=now,message=d))+'\n');t=d.get('stamp_ns',0);k=(d.get('frame_epoch'),t)
    if d.get('diagnostic_pose_valid') is True and 0<=now-t<=300_000_000 and k not in seen: seen.add(k);ages.append((now-t)/1e6)
n.create_subscription(String,'/br1/pose_common_diagnostic',cb,100)
try:
    while time.monotonic()-start<a.seconds:
        rclpy.spin_once(n,timeout_sec=.01)
        for name in ('perception_stage4.npz','perception_costmap.npz'):
            src=Path('runs/team_diagnostic')/name
            try:
                st=src.stat();k=(name,st.st_ino,st.st_mtime_ns)
                if k not in maps: shutil.copyfile(src,a.output/f'{st.st_mtime_ns}_{name}');maps.add(k)
            except FileNotFoundError: pass
finally:
    elapsed=time.monotonic()-start;f.close();ages.sort();summary=dict(seconds=elapsed,unique_fresh_states=len(seen),mean_hz=len(seen)/elapsed,age_p95_ms=ages[int(.95*(len(ages)-1))] if ages else None,map_snapshots=len(maps),control_validated=False);(a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary);n.destroy_node();rclpy.shutdown()
