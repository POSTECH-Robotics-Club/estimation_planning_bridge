import argparse
import json
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>BR1 Fusion Costmap</title>
<style>
body {
    background: #0d1720;
    color: #e2e8f0;
    font-family: Arial, sans-serif;
    margin: 24px;
}
h1 {font-size: 26px;}
canvas {
    width: min(85vw, 720px);
    height: auto;
    border: 1px solid #64748b;
}
.legend {
    display: flex;
    flex-wrap: wrap;
    gap: 20px;
    margin: 16px 0;
}
.dot {
    display: inline-block;
    width: 12px;
    height: 12px;
    margin-right: 6px;
}
#info {
    line-height: 1.8;
    white-space: pre-wrap;
}
</style>
</head>
<body>

<h1>BR1 LiDAR + Depth Fusion</h1>
<div id="status">Connecting...</div>

<div class="legend">
<span><i class="dot" style="background:#ef4444"></i>LiDAR</span>
<span><i class="dot" style="background:#22c55e"></i>Depth</span>
<span><i class="dot" style="background:#c084fc"></i>Both</span>
<span><i class="dot" style="background:#263442"></i>Unknown</span>
<span><i class="dot" style="background:#e2e8f0"></i>Free</span>
</div>

<canvas id="map" width="720" height="720"></canvas>
<pre id="info"></pre>

<script>
const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");

function draw(d) {
    const W = canvas.width;
    const H = canvas.height;
    const sx = W / d.width;
    const sy = H / d.height;

    ctx.fillStyle = "#263442";
    ctx.fillRect(0, 0, W, H);

    for (let j = 0; j < d.height; j++) {
        for (let i = 0; i < d.width; i++) {
            const k = j*d.width+i;
            const occ = d.occupancy[k];
            const mask = d.mask[k] & 3;

            if (occ === 100) {
                ctx.fillStyle =
                    mask === 3 ? "#c084fc" :
                    mask === 2 ? "#22c55e" :
                    mask === 1 ? "#ef4444" :
                    "#f59e0b";
            } else if (occ === 0) {
                ctx.fillStyle = "#e2e8f0";
            } else {
                continue;
            }

            ctx.fillRect(
                i*sx, H-(j+1)*sy,
                sx+0.2, sy+0.2
            );
        }
    }

    // World-coordinate grid: 0.5 m
    const xmax = d.origin_x+d.width*d.resolution;
    const ymax = d.origin_y+d.height*d.resolution;

    ctx.strokeStyle = "#ffffff30";
    ctx.fillStyle = "#ffffffb0";
    ctx.font = "12px Arial";
    ctx.lineWidth = 1;

    for (
        let x = Math.ceil(d.origin_x/0.5)*0.5;
        x < xmax; x += 0.5
    ) {
        const px = (x-d.origin_x)/d.resolution*sx;
        ctx.beginPath();
        ctx.moveTo(px,0);
        ctx.lineTo(px,H);
        ctx.stroke();
        ctx.fillText(x.toFixed(1),px+3,H-5);
    }

    for (
        let y = Math.ceil(d.origin_y/0.5)*0.5;
        y < ymax; y += 0.5
    ) {
        const py = H-(y-d.origin_y)/d.resolution*sy;
        ctx.beginPath();
        ctx.moveTo(0,py);
        ctx.lineTo(W,py);
        ctx.stroke();
        ctx.fillText(y.toFixed(1),4,py-4);
    }

    // Odom origin, not robot position
    const ox = -d.origin_x/d.resolution*sx;
    const oy = H+d.origin_y/d.resolution*sy;

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(ox-10,oy);
    ctx.lineTo(ox+10,oy);
    ctx.moveTo(ox,oy-10);
    ctx.lineTo(ox,oy+10);
    ctx.stroke();

    ctx.fillStyle = "#38bdf8";
    ctx.fillText("Odom (0,0)",ox+12,oy-8);

    if (d.robot_pose && d.age_ms >= 0 && d.age_ms <= 300) {
        const [x,y,yaw] = d.robot_pose;

        const px = (x-d.origin_x)/d.resolution*sx;
        const py = H-(y-d.origin_y)/d.resolution*sy;
        const ppm = sx/d.resolution;

        ctx.save();
        ctx.translate(px,py);
        ctx.rotate(-yaw);

        // Collision radius
        ctx.beginPath();
        ctx.arc(0,0,0.262132*ppm,0,2*Math.PI);
        ctx.strokeStyle = "#ef4444";
        ctx.setLineDash([5,4]);
        ctx.stroke();

        ctx.setLineDash([]);

        // Robot footprint
        ctx.fillStyle = "#38bdf855";
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;

        ctx.fillRect(
            -0.15*ppm,-0.15*ppm,
             0.30*ppm, 0.30*ppm
        );

        ctx.strokeRect(
            -0.15*ppm,-0.15*ppm,
             0.30*ppm, 0.30*ppm
        );

        // Forward direction
        ctx.beginPath();
        ctx.moveTo(0,0);
        ctx.lineTo(0.28*ppm,0);
        ctx.lineTo(0.22*ppm,-0.04*ppm);
        ctx.moveTo(0.28*ppm,0);
        ctx.lineTo(0.22*ppm,0.04*ppm);
        ctx.stroke();

        ctx.restore();

        ctx.fillStyle = "#38bdf8";
        ctx.fillText(
            "BR1: "+x.toFixed(2)+", "+y.toFixed(2),
            px+12,py-15
        );
        ctx.fillText(
            "Yaw: "+(yaw*180/Math.PI).toFixed(1)+" deg",
            px+12,py
        );
    }

    document.getElementById("status").textContent =
        d.age_ms >= 0 && d.age_ms <= 300
        ? "LIVE | Diagnostic only"
        : "STALE / Clock error | Diagnostic only";

    document.getElementById("info").textContent = [
        "Frame: " + d.sequence,
        "Frame ID: " + d.frame_id,
        "Age: " + d.age_ms.toFixed(1) + " ms",
        "Navigation valid: " + d.valid,
        "LiDAR valid: " + d.health.lidar_valid,
        "Depth valid: " + d.health.depth_valid,
        "Occupied cells: " + d.occupied,
        "Unknown cells: " + d.unknown,
        "Free cells: " + d.free,
        "LiDAR cells: " + d.lidar_cells,
        "Depth cells: " + d.depth_cells,
        "Both cells: " + d.both_cells,
        "Resolution: " + d.resolution + " m"
    ].join("\\n");
}

async function update() {
    try {
        const r = await fetch("/data", {cache:"no-store"});
        if (!r.ok) throw Error("No data");
        draw(await r.json());
    } catch(e) {
        document.getElementById("status").textContent =
            "DATA UNAVAILABLE";
        ctx.clearRect(0,0,canvas.width,canvas.height);
    }
    setTimeout(update, 200);
}
update();
</script>
</body>
</html>
"""

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8768)
    p.add_argument(
        "--input", type=Path,
        default=Path("runs/perception_stage4.npz")
    )
    args = p.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path == "/":
                    body = HTML.encode("utf-8")
                    kind = "text/html; charset=utf-8"

                elif self.path == "/data":
                    with np.load(
                        args.input, allow_pickle=False
                    ) as f:
                        occ = f["occupancy"]
                        mask = f["observation_mask"]
                        data = {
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
                            )) else None,
                            "occupancy": occ.ravel().tolist(),
                            "mask": mask.ravel().tolist(),
                            "width": int(f["width"].item()),
                            "height": int(f["height"].item()),
                            "resolution": float(f["resolution"].item()),
                            "origin_x": float(f["origin_x"].item()),
                            "origin_y": float(f["origin_y"].item()),
                            "sequence": int(f["sequence"].item()),
                            "frame_id": str(f["frame_id"].item()),
                            "valid": bool(f["valid"].item()),
                            "health": json.loads(
                                f["health_json"].item()
                            ),
                            "age_ms": (
                                time.time_ns()
                                - int(f["stamp_ns"].item())
                            ) / 1e6,
                            "occupied": int(np.sum(occ == 100)),
                            "unknown": int(np.sum(occ == -1)),
                            "free": int(np.sum(occ == 0)),
                            "lidar_cells": int(
                                np.count_nonzero(mask & 1)
                            ),
                            "depth_cells": int(
                                np.count_nonzero(mask & 2)
                            ),
                            "both_cells": int(
                                np.count_nonzero((mask & 3) == 3)
                            )
                        }

                    body = json.dumps(data).encode()
                    kind = "application/json"

                else:
                    self.send_error(404)
                    return

                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:
                self.send_error(503, "Data unavailable")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(
        f"Fusion Dashboard: http://127.0.0.1:{args.port}/",
        flush=True
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
