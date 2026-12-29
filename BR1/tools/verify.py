"""Run from the project venv. No hardware needed."""
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parents[1]
for folder in ('perception','tests','BR1_LIDAR_MAPPING'):
    subprocess.run([sys.executable,'-m','unittest','discover','-s',folder],cwd=root,check=True)
subprocess.run([sys.executable,'perception/br1_map_review.py','--demo'],cwd=root,check=True)
print('PASS - offline tests and synthetic map')
