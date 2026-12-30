"""Local-only, read-only dashboard. No control or navigation output."""
import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time
import zipfile
import numpy as np
from global_mapping import History
from costmap import build_costmap, INFLATION_RADIUS, COLLISION_RADIUS

PAGE = Path(__file__).with_name('maps_hold.html')


def encode(a):
    return base64.b64encode(np.asarray(a, dtype=np.uint8).tobytes()).decode('ascii')


def packet(h, s, demo=False):
    a = s['occupancy']
    cost = build_costmap(a) if demo else s
    keys = ('distance_field','planning_cost','obstacle_cost')
    if any(cost[k].shape != (200,200) for k in keys):
        raise ValueError('costmap dimensions')
    now = time.time_ns()
    clipped = h.update(s, None if demo else now)
    distance = np.clip(np.nan_to_num(cost['distance_field'],nan=0.,posinf=2.),0,2)
    return dict(depth=str(s.get('depth_mode','WAIT')),depth_age=int(s.get('depth_age_ms',-1)),
                held=encode(s.get('depth_held_mask',np.zeros_like(a))),seq=h.seq,epoch=h.epoch,stamp_ms=h.stamp//1000000,clipped=clipped,
                robot=[float(s[k]) for k in ('robot_x','robot_y','robot_yaw')],
                origin=[float(s['origin_x']),float(s['origin_y'])],
                occ=encode(a),cost=encode(cost['obstacle_cost']),
                plan=encode(cost['planning_cost']),dist=encode(distance*127),
                hits=encode(h.hits),trail=h.path[-3000:],demo=demo,
                inner=COLLISION_RADIUS,outer=INFLATION_RADIUS)


class Feed:
    def __init__(self):
        self.status = '초기화 완료 · 새 코스트맵 대기 · 누적 지도 초기화됨'
        self.data = None

    def run(self, source, demo):
        h=History(limit=3000)
        lidar_history=History(limit=3000)
        if demo:
            from stage3 import step
            from tracking_demo import EvidenceGrid,Tracker
            g,tr,k=EvidenceGrid(),Tracker(),0
        while True:
            try:
                if demo:
                    s,_,_,pose=step(g,tr,k,1_000_000_000)
                    s.update(zip(('robot_x','robot_y','robot_yaw'),pose))
                    k+=1
                else:
                    with np.load(source,allow_pickle=False) as f:
                        s=None if int(f['stamp_ns'])==h.stamp else dict(f)
                    if s is None:
                        time.sleep(.025)
                        continue
                data=packet(h,s,demo)
                if 'lidar_occupancy' in s:
                    ls=dict(s,occupancy=s['lidar_occupancy'],depth_mode='WAIT',depth_held_mask=np.zeros((200,200),bool))
                    for key in ('distance_field','planning_cost','obstacle_cost'):
                        if 'lidar_'+key in s: ls[key]=s['lidar_'+key]
                    data['lidar']=packet(lidar_history,ls,demo)
                self.data=data
                self.status=''
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
                self.status=str(e)
                time.sleep(.15)
            time.sleep(.1 if demo else .01)

    def state(self):
        d=self.data
        age=None if not d or d['demo'] else time.time_ns()//1000000-d['stamp_ms']
        err=self.status or ('데이터 갱신 중단' if age is not None and not 0<=age<=300 else '')
        return json.dumps(dict(frame=d,age=age,error=err),allow_nan=False).encode()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=Path('runs/perception_costmap.npz'))
    ap.add_argument('--demo',action='store_true')
    ap.add_argument('--port',type=int,default=8769)
    a=ap.parse_args()
    feed=Feed()
    html=PAGE.read_bytes()
    def summary():
        data={}
        for stage in ('fusion','costmap'):
            try:
                d=json.loads((a.input.parent/'quality'/(stage+'_status.json')).read_text())
                if 0<=time.time_ns()-d['current']['time_ns']<=2_500_000_000:
                    data[stage]=d
            except (OSError,ValueError,KeyError,TypeError):
                pass
        return json.dumps(data,allow_nan=False).encode()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            if self.path=='/': body,kind=html,'text/html'
            elif self.path=='/quality': body,kind=summary(),'application/json'
            elif self.path=='/state': body,kind=feed.state(),'application/json'
            else: return self.send_error(404)
            self.send_response(200)
            self.send_header('Content-Type',kind+'; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            try: self.wfile.write(body)
            except ConnectionError: pass
    with ThreadingHTTPServer(('127.0.0.1',a.port),Handler) as server:
        threading.Thread(target=feed.run,args=(a.input,a.demo),daemon=True).start()
        print('http://127.0.0.1:%d/'%server.server_port,flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass


if __name__=='__main__':
    main()
