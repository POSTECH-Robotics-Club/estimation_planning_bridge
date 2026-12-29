"""Example consumer for the offline LocalGrid interchange format."""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from br1_costmap import load_snapshot, build_costmap

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("snapshot",type=Path,nargs="?",default=ROOT/"examples"/"costmap_sample"/"local_grid_costmap.npz")
args = p.parse_args()
grid = load_snapshot(args.snapshot)
cost = build_costmap(grid)
poses = np.array([[0.01,0.01],[.41,.01],[.71,.01],[.91,.01],[10,10]])
values = cost.lookup(poses)
print(grid.header())
print("occupancy:",grid.occupancy.shape,grid.occupancy.dtype,
      "C contiguous:",grid.occupancy.flags.c_contiguous)
for (x,y), value in zip(poses,values):
    meaning = "UNKNOWN / invalid" if value==255 else "COLLISION / blocked" if value==254 else "weighted cost"
    print(f"({x:+.2f}, {y:+.2f}) m : {int(value):3d}  {meaning}")
