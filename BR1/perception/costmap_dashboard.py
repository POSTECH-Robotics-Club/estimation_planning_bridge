import json
import time
import argparse
import numpy as np

from pathlib import Path
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8769)
parser.add_argument(
    "--input",
    type=Path,
    default=Path("runs/perception_costmap.npz")
)
args = parser.parse_args()

import threading
from global_mapping import GlobalMap

global_map = GlobalMap()

threading.Thread(
    target=global_map.run,
    args=(Path("runs/perception_stage4.npz"),),
    daemon=True
).start()


HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>BR1 Costmap Dashboard</title>
<style>
body {
    background: #111827;
    color: #e5e7eb;
    font-family: Arial, sans-serif;
    margin: 20px;
}
canvas {
    border: 1px solid #64748b;
    width: min(720px, 95vw);
    height: auto;
}
button {
    padding: 10px;
    margin: 3px;
    background: #334155;
    color: white;
    border: 1px solid #64748b;
    border-radius: 5px;
    cursor: pointer;
}
button.active {
    background: #0369a1;
}
#status, #info {
    white-space: pre-wrap;
    margin: 12px 0;
}
</style>
</head>
<body>

<h2>BR1 Costmap Dashboard</h2>

<div>
<button onclick="changeMode('occupancy',this)">
Occupancy
</button>
<button class="active"
onclick="changeMode('obstacle_cost',this)">
Inflation
</button>
<button onclick="changeMode('planning_cost',this)">
Planning
</button>
<button onclick="changeMode('distance_field',this)">
Distance Field
</button>
</div>

<div id="status">Waiting for data...</div>


<div style="
    display:grid;
    grid-template-columns:repeat(2,minmax(0,1fr));
    gap:20px;
    width:100%;
">

<div style="min-width:0">

<h3>Local Costmap (4 x 4 m)</h3>

<canvas id="map"
    width="720"
    height="720"
    style="width:100%;height:auto">
</canvas>

</div>

<div style="min-width:0">

<h3>Global Accumulated Map (20 x 20 m)</h3>

<canvas id="globalMap"
    width="720"
    height="720"
    style="width:100%;height:auto">
</canvas>

<div id="globalInfo"></div>

</div>

</div>


<div id="info"></div>

<script>
let mode = "obstacle_cost";
const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");

function changeMode(m,button) {
    mode = m;
    document.querySelectorAll("button").forEach(
        b => b.classList.remove("active")
    );
    button.classList.add("active");
}

function color(v,occ) {

    if(mode === "occupancy") {
        if(v === 100) return "#dc2626";
        if(v === -1) return "#263442";
        return "#e5e7eb";
    }

    if(mode === "distance_field") {
        if(v === null) return "#263442";

        const t = Math.min(v / 1.0, 1);

        return "hsl(" + (220*t) + ",85%,45%)";
    }

    if(v === 255) return "#263442";
    if(v === 254) return "#dc2626";
    if(v === 253) return "#f97316";

    if(v > 0) {
        return "rgba(234,179,8,"
            + (0.2 + 0.8*v/252) + ")";
    }

    return occ === -1 ? "#263442" : "#e5e7eb";
}


function drawGlobal(g) {

    const c = document.getElementById("globalMap");
    const q = c.getContext("2d");

    const W = c.width;
    const H = c.height;

    const scale = W / g.size;
    const ppm = scale / g.resolution;

    const X = x => (x-g.origin_x)*ppm;
    const Y = y => H-(y-g.origin_y)*ppm;

    q.fillStyle = "#263442";
    q.fillRect(0,0,W,H);


    // Accumulated obstacles

    q.fillStyle = "#ef4444";

    for(let k=0;k<g.occupied_x.length;k++) {

        q.fillRect(
            g.occupied_x[k]*scale,
            H-(g.occupied_y[k]+1)*scale,
            Math.ceil(scale),
            Math.ceil(scale)
        );
    }


    // World coordinate grid

    q.strokeStyle = "#ffffff22";
    q.fillStyle = "#ffffff99";
    q.font = "11px Arial";
    q.lineWidth = 1;

    for(let m=-10;m<=10;m++) {

        q.beginPath();
        q.moveTo(X(m),0);
        q.lineTo(X(m),H);
        q.stroke();

        q.beginPath();
        q.moveTo(0,Y(m));
        q.lineTo(W,Y(m));
        q.stroke();

        q.fillText(m,X(m)+3,H-5);
        q.fillText(m,4,Y(m)-3);
    }


    // Robot trajectory

    q.strokeStyle = "#38bdf8";
    q.lineWidth = 2;

    q.beginPath();

    g.path.forEach((p,i)=>{

        if(i===0) {
            q.moveTo(X(p[0]),Y(p[1]));
        }
        else {
            q.lineTo(X(p[0]),Y(p[1]));
        }

    });

    q.stroke();


    // Starting position

    if(g.path.length > 0) {

        const start = g.path[0];

        q.fillStyle = "#22c55e";

        q.beginPath();

        q.arc(
            X(start[0]),
            Y(start[1]),
            4,0,2*Math.PI
        );

        q.fill();
    }


    // Data freshness

    const live =
        g.age_ms !== null &&
        g.age_ms >= 0 &&
        g.age_ms <= 300;


    // Current Local Map boundary

    if(g.local_bounds && live) {

        const [x,y,w,h] = g.local_bounds;

        q.strokeStyle = "#38bdf8";
        q.lineWidth = 2;

        q.setLineDash([5,4]);

        q.strokeRect(
            X(x),
            Y(y+h),
            w*ppm,
            h*ppm
        );

        q.setLineDash([]);
    }


    // Robot footprint

    if(g.pose && live) {

        const [x,y,yaw] = g.pose;

        q.save();

        q.translate(X(x),Y(y));
        q.rotate(-yaw);

        q.fillStyle = "#38bdf8";
        q.strokeStyle = "#ffffff";
        q.lineWidth = 1.5;

        q.fillRect(
            -0.15*ppm,
            -0.15*ppm,
            0.30*ppm,
            0.30*ppm
        );

        q.strokeRect(
            -0.15*ppm,
            -0.15*ppm,
            0.30*ppm,
            0.30*ppm
        );


        // Collision radius

        q.beginPath();

        q.arc(
            0,0,
            0.262132*ppm,
            0,2*Math.PI
        );

        q.strokeStyle = "#f97316";
        q.setLineDash([3,3]);
        q.stroke();
        q.setLineDash([]);


        // Heading arrow

        q.strokeStyle = "#ffffff";
        q.lineWidth = 2;

        q.beginPath();
        q.moveTo(0,0);
        q.lineTo(0.50*ppm,0);

        q.lineTo(0.35*ppm,-0.10*ppm);

        q.moveTo(0.50*ppm,0);
        q.lineTo(0.35*ppm,0.10*ppm);

        q.stroke();

        q.restore();


        // Robot coordinates

        q.fillStyle = "#38bdf8";
        q.font = "12px Arial";

        q.fillText(
            "BR1",
            X(x)+10,
            Y(y)-10
        );

        q.fillText(
            "X: "+x.toFixed(2)+" m",
            X(x)+10,
            Y(y)+5
        );

        q.fillText(
            "Y: "+y.toFixed(2)+" m",
            X(x)+10,
            Y(y)+20
        );
    }


    // Stale warning

    if(!live) {

        q.fillStyle = "#f87171";
        q.font = "bold 20px Arial";

        q.fillText(
            "STALE / WAITING",
            15,30
        );
    }


    // Global Map status

    const info =
        document.getElementById("globalInfo");

    info.style.color =
        live ? "#4ade80" : "#f87171";

    info.style.marginTop = "10px";

    info.textContent =
        (live ? "LIVE" : "STALE / WAITING")
        +" | Occupied: "+g.occupied_x.length
        +" | Path points: "+g.path.length
        +" | Age: "
        +(g.age_ms===null
            ? "N/A"
            : g.age_ms.toFixed(1)+" ms")
        +" | Diagnostic Only";
}

async function update() {

    try {
        const response = await fetch(
            "/data", {cache:"no-store"}
        );

        const d = await response.json();

        if(d.error) throw new Error(d.error);

        const W = canvas.width;
        const H = canvas.height;
        const sx = W/d.width;
        const sy = H/d.height;

        ctx.fillStyle = "#263442";
        ctx.fillRect(0,0,W,H);

        const values = d[mode];

        if(d.global_map) {
            drawGlobal(d.global_map);
        }


        for(let j=0;j<d.height;j++) {
            for(let i=0;i<d.width;i++) {
                const k = j*d.width+i;

                ctx.fillStyle = color(
                    values[k],d.occupancy[k]
                );

                ctx.fillRect(
                    i*sx,H-(j+1)*sy,
                    Math.ceil(sx),Math.ceil(sy)
                );
            }
        }

        // World grid: 0.5m
        ctx.strokeStyle = "#ffffff33";
        ctx.fillStyle = "#ffffffaa";
        ctx.font = "11px Arial";

        for(
            let x=Math.ceil(d.origin_x/0.5)*0.5;
            x<d.origin_x+d.width*d.resolution;
            x+=0.5
        ) {
            const px=(x-d.origin_x)/d.resolution*sx;
            ctx.beginPath();
            ctx.moveTo(px,0);
            ctx.lineTo(px,H);
            ctx.stroke();
            ctx.fillText(x.toFixed(1),px+3,H-5);
        }

        for(
            let y=Math.ceil(d.origin_y/0.5)*0.5;
            y<d.origin_y+d.height*d.resolution;
            y+=0.5
        ) {
            const py=H-(y-d.origin_y)/d.resolution*sy;
            ctx.beginPath();
            ctx.moveTo(0,py);
            ctx.lineTo(W,py);
            ctx.stroke();
            ctx.fillText(y.toFixed(1),4,py-3);
        }

        const live = d.age_ms>=0 && d.age_ms<=300;

        if(d.robot_pose && live) {

            const [x,y,yaw]=d.robot_pose;
            const px=(x-d.origin_x)/d.resolution*sx;
            const py=H-(y-d.origin_y)/d.resolution*sy;
            const ppm=sx/d.resolution;

            ctx.save();
            ctx.translate(px,py);
            ctx.rotate(-yaw);

            ctx.strokeStyle="#38bdf8";
            ctx.fillStyle="#38bdf855";
            ctx.lineWidth=2;

            ctx.fillRect(
                -0.15*ppm,-0.15*ppm,
                0.30*ppm,0.30*ppm
            );

            ctx.strokeRect(
                -0.15*ppm,-0.15*ppm,
                0.30*ppm,0.30*ppm
            );

            ctx.beginPath();
            ctx.arc(
                0,0,0.262132*ppm,
                0,2*Math.PI
            );
            ctx.setLineDash([5,4]);
            ctx.stroke();
            ctx.setLineDash([]);

            ctx.beginPath();
            ctx.moveTo(0,0);
            ctx.lineTo(0.35*ppm,0);
            ctx.lineTo(0.28*ppm,-0.04*ppm);
            ctx.moveTo(0.35*ppm,0);
            ctx.lineTo(0.28*ppm,0.04*ppm);
            ctx.stroke();

            ctx.restore();
        }

        const status=document.getElementById("status");

        status.style.color=live?"#4ade80":"#f87171";

        status.textContent=
            (live?"LIVE":"STALE / CLOCK ERROR")
            +" | Diagnostic Only"
            +" | Age: "+d.age_ms.toFixed(1)+" ms"
            +" | Seq: "+d.sequence;

        if(!live) {
            ctx.fillStyle="#00000099";
            ctx.fillRect(0,0,W,H);
            ctx.fillStyle="#f87171";
            ctx.font="bold 28px Arial";
            ctx.fillText("STALE DATA",20,45);
        }

        document.getElementById("info").textContent=
            "Mode: "+mode
            +" | Occupied: "+d.occupied
            +" | Collision: "+d.collision
            +" | Inflated: "+d.inflated
            +" | Unknown: "+d.unknown
            +" | Valid: "+d.valid
            +" | Axes: +X right, +Y up";

    } catch(e) {
        const status=document.getElementById("status");
        status.style.color="#f87171";
        status.textContent="ERROR: "+e.message;
        ctx.fillStyle="#111827";
        ctx.fillRect(0,0,canvas.width,canvas.height);
    }

    setTimeout(update,200);
}

update();
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path == "/":
            body = HTML.encode("utf-8")
            content_type = "text/html; charset=utf-8"

        elif self.path == "/data":

            try:
                with np.load(
                    args.input, allow_pickle=False
                ) as f:

                    occ = f["occupancy"]
                    cost = f["obstacle_cost"]
                    dist = f["distance_field"]

                    result = {
                        "occupancy":
                            occ.ravel().tolist(),
                        "obstacle_cost":
                            cost.ravel().tolist(),
                        "planning_cost":
                            f["planning_cost"].ravel().tolist(),
                        "distance_field": [
                            float(v) if np.isfinite(v)
                            else None
                            for v in dist.ravel()
                        ],
                        "width": int(f["width"].item()),
                        "height": int(f["height"].item()),
                        "resolution":
                            float(f["resolution"].item()),
                        "origin_x":
                            float(f["origin_x"].item()),
                        "origin_y":
                            float(f["origin_y"].item()),
                        "sequence":
                            int(f["sequence"].item()),
                        "valid":
                            bool(f["valid"].item()),
                        "age_ms": (
                            time.time_ns()
                            - int(f["stamp_ns"].item())
                        ) / 1e6,
                        "occupied":
                            int(np.sum(cost == 254)),
                        "collision":
                            int(np.sum(cost == 253)),
                        "inflated": int(np.sum(
                            (cost > 0) & (cost < 253)
                        )),
                        "unknown":
                            int(np.sum(occ == -1)),
                        "robot_pose": [
                            float(f[k].item())
                            for k in (
                                "robot_x",
                                "robot_y",
                                "robot_yaw"
                            )
                        ] if all(k in f.files for k in (
                            "robot_x",
                            "robot_y",
                            "robot_yaw"
                        )) else None
                    }

                result["global_map"] = global_map.snapshot()

                body = json.dumps(
                    result, allow_nan=False
                ).encode()

            except Exception as e:
                body = json.dumps(
                    {"error": str(e)}
                ).encode()

            content_type = "application/json"

        else:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type",content_type)
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self,*args):
        pass

print(
    f"Costmap Dashboard: http://127.0.0.1:{args.port}/",
    flush=True
)

ThreadingHTTPServer(
    ("127.0.0.1",args.port),Handler
).serve_forever()
