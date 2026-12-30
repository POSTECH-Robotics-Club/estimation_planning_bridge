import time
import os
from pathlib import Path
import numpy as np

from costmap import build_costmap

src = Path("runs/perception_stage4.npz")
dst = Path("runs/perception_costmap.npz")
tmp = dst.with_suffix(".tmp")

last_key = None

while True:
    try:
        with np.load(src, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}

        seq = int(data["sequence"].item())
        epoch = int(data["frame_epoch"].item())
        stamp = int(data["stamp_ns"].item())

        key = (epoch, seq, stamp)
        age = (time.time_ns() - stamp) / 1e6

        if not 0 <= age <= 300:
            print(
                f"STALE INPUT: {age:.1f}ms",
                flush=True
            )
            time.sleep(0.2)
            continue

        if key == last_key:
            time.sleep(0.02)
            continue

        start = time.perf_counter()

        result = build_costmap(
            data["occupancy"],
            float(data["resolution"].item())
        )

        data.update(result)

        # Diagnostic only: no autonomous driving
        data["valid"] = np.array(False)

        with tmp.open("wb") as f:
            np.savez_compressed(f, **data)

        os.replace(tmp, dst)
        last_key = key

        elapsed = (time.perf_counter()-start)*1000
        cost = result["obstacle_cost"]

        print(
            f"Seq={seq} | "
            f"Occupied={np.sum(cost == 254)} | "
            f"Collision={np.sum(cost == 253)} | "
            f"Inflated={np.sum((cost > 0) & (cost < 253))} | "
            f"Unknown={np.sum(result['unknown_mask'])} | "
            f"Processing={elapsed:.2f}ms",
            flush=True
        )

    except (OSError, ValueError, KeyError) as e:
        print("WAIT:", e, flush=True)

    time.sleep(0.02)
