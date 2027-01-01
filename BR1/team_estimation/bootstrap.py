"""Load the separately installed team UKF-CNN runtime."""
import os
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent

LIVE = Path(os.environ.get(
    "BR1_TEAM_LIVE",
    Path.home() / "br1_live2_20261226"
))

LATENCY = Path(os.environ.get(
    "BR1_TEAM_LATENCY",
    Path.home() / "br1_latency_20261215"
))

R = LATENCY / "report"
CNN = LATENCY / "cnn"

required = [
    LIVE / "code" / "est2.py",
    LIVE / "code" / "cnn_norm.npz",
    R / "br1_ukf_cnn_roll010_20261214" / "scripts" / "configs_test.json",
    CNN / "cnn_h16_parity.npz",
]

missing = [str(p) for p in required if not p.is_file()]
if missing:
    raise SystemExit(
        "Missing team files:\n" + "\n".join(missing)
    )

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
):
    os.environ[key] = "1"

os.environ["BR1_ROBOT_PROFILE"] = "BR1_2026_11_CANDIDATE"

sys.path[:0] = list(map(str, [
    LIVE / "code",
    R / "br1_ukf_measured_model_20261214" / "team_code_copy",
    R / "br1_ukf_cnn_roll010_20261214" / "scripts",
    R / "br1_ukf_final_20261214" / "scripts",
    R / "br1_ukf_measured_model_20261214" / "scripts",
    R / "br1_ukf_cnn_q40_20261213" / "scripts",
]))

if __name__ == "__main__":
    print("Team dependency paths OK")
