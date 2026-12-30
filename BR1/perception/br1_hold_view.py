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

"""Odom hit history only. A new frame epoch starts a new map."""
import numpy as np

CELL = .05
SIZE = 400


class History:
    def __init__(self, limit=None):
        self.limit = limit
        self.epoch = None
        self.seq = self.stamp = -1
        self.path = []
        self.hits = np.zeros((SIZE, SIZE), bool)

    def update(self, s, now=None):
        epoch, seq, stamp = (int(s[k]) for k in ('frame_epoch', 'sequence', 'stamp_ns'))
        if now is not None and not 0 <= now-stamp <= 300_000_000:
            raise ValueError('stale or future timestamp')
        if stamp <= self.stamp or (epoch == self.epoch and seq <= self.seq):
            raise ValueError('duplicate or out-of-order frame')
        x, y, yaw, ox, oy = (float(s[k]) for k in
                              ('robot_x','robot_y','robot_yaw','origin_x','origin_y'))
        a = s['occupancy']
        if (str(s['frame_id']) != 'odom' or float(s['origin_yaw']) != 0
                or not np.isclose(float(s['resolution']), .02)
                or not np.isfinite([x,y,yaw,ox,oy]).all()
                or a.shape != (200,200) or not np.isin(a, [-1,0,100]).all()):
            raise ValueError('unsupported map')
        if epoch != self.epoch:
            self.hits.fill(False)
            self.path.clear()
            self.epoch = epoch
        self.seq, self.stamp = seq, stamp
        self.path.append((x,y))
        if self.limit and len(self.path)>self.limit: del self.path[:-self.limit]
        # Snapshot already uses odom. Avoid applying yaw a second time.
        r,c = np.nonzero(a == 100)
        i = np.floor((ox+(c+.5)*.02)/CELL + SIZE/2 + 1e-8).astype(int)
        j = np.floor((oy+(r+.5)*.02)/CELL + SIZE/2 + 1e-8).astype(int)
        inside = (i>=0)&(i<SIZE)&(j>=0)&(j<SIZE)
        self.hits[j[inside],i[inside]] = True
        return int((~inside).sum())



import numpy as np

from scipy.ndimage import distance_transform_edt

ROBOT_LENGTH = 0.30
ROBOT_WIDTH = 0.30
MARGIN = 0.05
INFLATION_RADIUS = 0.3
DECAY = 8.0

COLLISION_RADIUS = (
    np.hypot(ROBOT_LENGTH / 2, ROBOT_WIDTH / 2)
    + MARGIN
)

if not np.isfinite(INFLATION_RADIUS) or INFLATION_RADIUS <= COLLISION_RADIUS:
    raise ValueError("INFLATION_RADIUS must exceed COLLISION_RADIUS")


def build_costmap(occupancy, resolution=0.02):

    occupancy = np.asarray(occupancy)

    if occupancy.ndim != 2:
        raise ValueError("Expected 2D occupancy grid")

    if not np.isin(occupancy, [-1, 0, 100]).all():
        raise ValueError("Invalid occupancy values")

    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Invalid resolution")

    occupied = occupancy == 100
    unknown = occupancy == -1

    if occupied.any():
        distance = distance_transform_edt(
            ~occupied,
            sampling=resolution
        ).astype(np.float32)

        # Conservative correction for obstacle cell area
        distance = np.maximum(
            distance - resolution / np.sqrt(2), 0
        )
    else:
        distance = np.full(
            occupancy.shape,
            np.inf,
            dtype=np.float32
        )

    cost = np.zeros(
        occupancy.shape,
        dtype=np.uint8
    )

    inflated = (
        (distance > COLLISION_RADIUS) &
        (distance <= INFLATION_RADIUS)
    )

    cost[inflated] = np.rint(
        252 * np.exp(
            -DECAY *
            (distance[inflated] - COLLISION_RADIUS)
        )
    ).astype(np.uint8)

    cost[distance <= COLLISION_RADIUS] = 253
    cost[occupied] = 254

    # Preserve unknown cells in the planning costmap
    planning_cost = cost.copy()
    planning_cost[unknown] = 255

    return {
        "distance_field": distance,
        "obstacle_cost": cost,
        "planning_cost": planning_cost,
        "unknown_mask": unknown,
    }

PAGE_HTML='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n<title>BR1 · 지도 모니터</title>\n<style>\n*{box-sizing:border-box}body{background:#0b1520;color:#eef6ff;font:15px system-ui;margin:0 auto;padding:3vw;max-width:1220px}\nheader,section,nav{display:flex;gap:14px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}\nh1{font-size:23px;margin:0}b{color:#63dfcf}small,footer{color:#aec2d6}article{background:#142434;padding:16px;border-radius:12px;flex:1;min-width:min(330px,100%)}\ncanvas{display:block;width:100%;margin:12px 0}button{padding:8px 14px;background:#1e3449;color:white;cursor:pointer;border:0;border-radius:6px}\nbutton.on{background:#77e5d6;color:#082432}nav{margin:16px 0;gap:7px}#status{font-variant-numeric:tabular-nums;color:#77e5d6;overflow-wrap:anywhere}\n#status.bad{color:#ffab79}footer{margin-top:16px;line-height:1.8}span{margin-right:10px}\n</style>\n<header><h1><b>BR1</b>\u3000지도 모니터</h1><small>관측 전용 · 자동 제동 없음</small></header>\n<p id="status">연결 중</p>\n<nav><button data-key="occ">점유</button><button class="on" data-key="cost">위험 영역</button><button data-key="plan">미관측 구분</button><button data-key="dist">거리장</button></nav>\n<section><article>로컬 지도\u3000<small>4 × 4 m · 셀 2 cm</small><canvas width="600" height="600" id="loc"></canvas><small>격자 간격 0.5 m</small></article>\n<article>누적 지도\u3000<small>20 × 20 m · 셀 5 cm</small><canvas width="600" height="600" id="glob"></canvas><small>격자 간격 2 m · 실선은 최근 이동 경로</small></article></section>\n<footer><div id="legend"></div><div id="info"></div>위쪽 +X · 왼쪽 +Y · 청록색 화살표는 로봇 방향입니다. 누적 지도에는 사라진 물체도 남습니다.</footer>\n<script>\nconst el=id=>document.getElementById(id), statusLine=el(\'status\')\nlet mode=\'cost\',old=\'\'\nfor(const button of document.querySelectorAll(\'button\'))button.onclick=()=>{\n mode=button.dataset.key;old=\'\';for(const b of document.querySelectorAll(\'button\'))b.classList.toggle(\'on\',b===button)}\nfunction paint(d,global){\n const ctx=el(global?\'glob\':\'loc\').getContext(\'2d\'),n=global?400:200,scale=global?30:150,\n [ox,oy]=global?[-10,-10]:d.origin,[x,y,yaw]=d.robot, key=global?\'hits\':mode,\n held=atob(d.held),pixels=atob(d[key]),occ=atob(d.occ),buf=document.createElement(\'canvas\')\n buf.width=buf.height=n\n const c=buf.getContext(\'2d\'),im=c.createImageData(n,n)\n for(let i=0;i<n*n;i++){\n const v=pixels.charCodeAt(i),p=occ.charCodeAt(i),dark=[44,63,82],hit=[255,82,83],free=[215,228,240]\n let rgb=global?(v?hit:dark):key===\'dist\'?[v,v,255-v]:key===\'occ\'?(v===100?hit:v===255?dark:free):\n v===255?dark:v===254?hit:v===253?[249,133,73]:v?[255,211,98]:p===255?dark:free\n if(!global && held.charCodeAt(i) && (key==="occ" || key==="cost"))rgb=[205,144,255]\n im.data.set([...rgb,255],4*(n*n-1-(i%n)*n-Math.floor(i/n)))}\n c.putImageData(im,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(buf,0,0,600,600)\n const xy=(a,b)=>[600-(b-oy)*scale,600-(a-ox)*scale]\n ctx.lineWidth=1;ctx.strokeStyle=\'#ffffff33\';ctx.beginPath()\n for(let i=0;i<=600;i+=global?60:75){ctx.moveTo(i,0);ctx.lineTo(i,600);ctx.moveTo(0,i);ctx.lineTo(600,i)}ctx.stroke()\n if(global){ctx.strokeStyle=\'#63dfcf\';ctx.lineWidth=2;ctx.beginPath()\n for(const p of d.trail)ctx.lineTo(...xy(...p));ctx.stroke()\n ctx.setLineDash([5,5]);ctx.strokeRect(...xy(d.origin[0]+4,d.origin[1]+4),120,120);ctx.setLineDash([])}\n ctx.save();ctx.translate(...xy(x,y));ctx.rotate(-yaw);ctx.fillStyle=\'#63ffed\';ctx.strokeStyle=\'#0b1520\';ctx.beginPath();ctx.moveTo(0,-15);ctx.lineTo(-10,10);ctx.lineTo(0,6);ctx.lineTo(10,10);ctx.closePath();ctx.fill();ctx.stroke();ctx.restore()\n}\nasync function poll(){try{\n const {frame:d,error,age}=await (await fetch(\'/state\',{signal:AbortSignal.timeout(2500)})).json()\n statusLine.className=error?\'bad\':\'\'\n statusLine.textContent=(error?\'갱신 대기 · \'+error+\' · \':\'\')+(d?(d.demo?\'모의 데이터\':\'진단용 · \'+age+\' ms\')+\'\u3000#\'+d.seq+\'\u3000X \'+d.robot[0].toFixed(3)+\' m\u3000Y \'+d.robot[1].toFixed(3)+\' m\u3000Yaw \'+d.robot[2].toFixed(3)+\' rad\':\'\')\n if(d&&!d.demo){\n const seconds=((d.depth_age+Math.max(0,age))/1000).toFixed(2)\n statusLine.textContent+=\'\u3000뎁스 \'+(d.depth===\'WAIT\'?\'첫 측정 대기\':(error?\'갱신 중단\':d.depth===\'HOLD\'?\'이전 값 유지\':\'실시간\')+\' · \'+seconds+\'초 전\')\n if(d.depth!==\'LIVE\')statusLine.className=\'bad\'\n }\n if(d&&old!==d.epoch+\'_\'+d.seq){paint(d,false);paint(d,true);old=d.epoch+\'_\'+d.seq\n el(\'legend\').textContent=mode===\'dist\'?\'거리장 · 파랑 0 m → 노랑 2 m 이상 · 미관측 여부는 점유 화면에서 확인\':\'보라 이전 뎁스(로컬 점유·비용) · 빨강 점유 · 회청색 미확인 · 흰색 빈 공간\'+(mode===\'occ\'?\'\':\' · 주황 충돌 · 노랑 여유\')\n el(\'info\').textContent=\'충돌 \'+d.inner.toFixed(3)+\' m · 외곽 \'+d.outer.toFixed(3)+\' m · 누적 범위 밖 \'+d.clipped+\'개\'}\n }catch(e){statusLine.className=\'bad\';statusLine.textContent=\'연결 중단 · 마지막 화면 유지\'}finally{setTimeout(poll,200)}}\npoll()\n</script></html>\n'
def encode(a):
    return base64.b64encode(np.asarray(a, dtype=np.uint8).tobytes()).decode('ascii')


def packet(h, s, demo=False):
    a = s['occupancy']
    keys = ('distance_field','planning_cost','obstacle_cost')
    cost = s if not demo and all(k in s for k in keys) else build_costmap(a)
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
                inner=COLLISION_RADIUS if cost is not s else None,outer=INFLATION_RADIUS if cost is not s else None)


class Feed:
    def __init__(self):
        self.status = '입력 대기'
        self.data = None

    def run(self, source, demo):
        h=History(limit=3000)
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
                self.data=packet(h,s,demo)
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
    html=PAGE_HTML.encode('utf-8')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            if self.path=='/': body,kind=html,'text/html'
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
