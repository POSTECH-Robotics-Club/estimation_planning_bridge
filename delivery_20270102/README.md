# BR1 HLC 입력 통합 인계 — 2027-01-02

본 자료는 Jetson에서 수집한 실행 코드와 진단 로그의 인계본이다. 실제 제어 승인본이 아니다. 기존 소스는 변경하지 않았다. 이 문서가 하위 폴더의 과거 README보다 우선한다.

## Windows PC에서 저장 로그 읽기 및 시각화 (Jetson 연결 불필요)

이 절은 저장된 진단 로그만 읽는다. ROS2, TensorRT, 센서, 모터 연결은 필요하지 않다. Windows PowerShell 또는 VSCode의 PowerShell 터미널에서 실행한다.

### 1. 환경 준비 및 수치 검증

```powershell
cd C:\estimation_planning_bridge\delivery_20270102
python -m pip install numpy matplotlib
python examples/replay_reader.py
```

다른 위치에 압축을 풀었다면 `delivery_20270102`의 실제 경로로 이동한다. 기존 로그 기준 전체 상태 메시지 6,001개, 신규 유효 진단 상태 5,988개, 약 99.80Hz, P95 지연 약 51.13ms, Perception 53개, Costmap 43개가 확인된다. 이는 저장 데이터 검사이며 추정 모델 재실행이나 실제 제어 검증은 아니다.

### 2. 상태 추정 그래프 및 XY 궤적

아래 블록 전체를 PowerShell에 붙여넣는다. `message` 내부의 후보 상태를 읽고 수집 당시 300ms 이내의 유효 진단 상태만 중복 제거하여 표시한다.

```powershell
@'
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path('logs/integration_capture_1798891547')
seen = {}
with (root / 'state.jsonl').open(encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        d = r['message']
        age = r['received_ns'] - d['stamp_ns']
        s = d.get('candidate_mppi_state')
        if (d.get('diagnostic_pose_valid') is True
                and 0 <= age <= 300_000_000
                and isinstance(s, list) and len(s) == 5
                and np.isfinite(s).all()):
            seen.setdefault((d['frame_epoch'], d['stamp_ns']), s)
if not seen:
    raise SystemExit('No fresh diagnostic states')
for epoch in sorted({k[0] for k in seen}):
    keys = sorted(k for k in seen if k[0] == epoch)
    a = np.array([seen[k] for k in keys])
    t = (np.array([k[1] for k in keys], dtype=np.int64) - keys[0][1]) / 1e9
    fig, axes = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    for i, name in enumerate(['X [m]', 'Y [m]', 'Yaw [rad]', 'V [m/s]', 'Omega [rad/s]']):
        axes[i].plot(t, a[:, i])
        axes[i].set_ylabel(name)
        axes[i].grid(True)
    axes[-1].set_xlabel('Time [s]')
    fig.suptitle(f'Diagnostic state: epoch {epoch}')
    fig.tight_layout()
    plt.figure(f'XY trajectory: {epoch}')
    plt.plot(a[:, 0], a[:, 1])
    plt.xlabel('X [m]')
    plt.ylabel('Y [m]')
    plt.axis('equal')
    plt.grid(True)
    print('Epoch:', epoch, 'States:', len(keys))
plt.show()
'@ | python -
```

### 3. Perception / Costmap 지도 재생

두 지도 종류를 각각 독립적으로 순차 표시한다. Occupancy는 회색=Unknown(-1), 흰색=Free(0), 검정=Occupied(100)으로 표시한다. Costmap은 0~255 비용값을 표시하며 255는 미관측이다. 빨간 점은 기록된 로봇 위치다. 지도 창을 닫으면 재생을 종료한다.

```powershell
@'
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

root = Path('logs/integration_capture_1798891547')
for pattern, key in [('*_perception_stage4.npz', 'occupancy'),
                     ('*_perception_costmap.npz', 'planning_cost')]:
    files = sorted(root.glob(pattern))
    if not files:
        print('No files:', pattern)
        continue
    fig, ax = plt.subplots(figsize=(7, 7))
    im = None
    for i, p in enumerate(files):
        if not plt.fignum_exists(fig.number):
            break
        with np.load(p, allow_pickle=False) as d:
            x, y = float(d['origin_x']), float(d['origin_y'])
            res = float(d['resolution'])
            h, w = d[key].shape
            extent = [x, x+w*res, y, y+h*res]
            if im is None:
                opts = (dict(cmap=ListedColormap(['gray','white','black']),
                             norm=BoundaryNorm([-1.5,-0.5,0.5,100.5],3))
                        if key == 'occupancy' else dict(cmap='inferno', vmin=0, vmax=255))
                im = ax.imshow(d[key], origin='lower', extent=extent, **opts)
                fig.colorbar(im, ax=ax, ticks=[-1,0,100] if key == 'occupancy' else None)
                robot, = ax.plot([], [], 'ro')
                ax.set_xlabel('X [m]')
                ax.set_ylabel('Y [m]')
            else:
                im.set_data(d[key])
                im.set_extent(extent)
            robot.set_data([float(d['robot_x'])], [float(d['robot_y'])])
            ax.set_title(f'{key} {i+1}/{len(files)} | valid={bool(d["valid"])}')
        plt.pause(0.3)
    if plt.fignum_exists(fig.number):
        plt.show()
'@ | python -
```

지도는 약 1초 간격으로 독립 추출된 표본이며, 화면 재생 간격 0.3초는 실제 시간 재현이 아니다. Perception과 Costmap의 일대일 대응을 가정하지 않는다. `valid=False`는 진단용 제한을 의미하며 제어 입력으로 사용하지 않는다.

### 4. 성능 CSV 및 JSON 확인

```powershell
Get-Content logs/integration_capture_1798891547/summary.json
Get-ChildItem logs -Recurse -Filter *.csv
Get-ChildItem logs -Recurse -Filter *_status.json
code verification/metrics.csv
code verification/integration_report.md
```

CSV는 Excel에서도 열 수 있다. WASD 발췌 로그는 통합 시험과 동일한 시간 구간임을 보장하지 않는다. 상태 및 지도는 물리적 정확도나 제어 승인 여부와 구분하여 검토한다.

## 실행 환경 및 준비
Jetson Orin NX, Ubuntu 22.04, ROS2 Humble, 기존 `.venv_perception` (NumPy, SciPy, pyrealsense2, ROS Python 접근), 시스템 Python의 TensorRT 및 팀 UKF/C 커널 환경이 필요하다. 기존 LiDAR SDK/ROS 드라이버 설치를 유지한다. 팀 원본 및 모델은 별도 관리하며 본 압축에 포함하지 않는다. `~/br1_live2_20261226`, `~/br1_latency_20261215`를 팀에서 인수해야 한다. 정확한 설치 패키지 버전과 펌웨어 해시는 이번 수집에 없다.

기존 Jetson `~/BR1_MPPI` 환경에서 실행한다. 신규 장비에 이 압축만 풀어서는 실행되지 않는다. 기존 코드와 설정을 백업한 뒤 필요한 소스를 배치한다. 로봇은 안전하게 지지하고 모터 명령 없이 진단한다. STM32 시리얼 포트는 dashboard만 사용한다.

## 실행 순서 (각각 별도 Jetson 터미널)
T1 LiDAR:
```bash
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
ros2 run ydlidar_ros2_driver ydlidar_ros2_driver_node --ros-args --params-file "$HOME/BR1_MPPI/config/X4_dtr_on.yaml"
```
T2 상태 기록 (운전 옵션 금지):
```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
python -u scripts/br1_dashboard.py
```
T3 UKF+CNN:
```bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
export BR1_TEAM_LIVE="$HOME/br1_live2_20261226"
export BR1_TEAM_LATENCY="$HOME/br1_latency_20261215"
python3 team_estimation/bootstrap.py
python3 team_estimation/h16.py --backend tensorrt
python3 -u team_estimation/run.py --backend tensorrt --ros
```
초기 정지 보정 및 CNN history 확보 후 진행. H16 parity 실패 시 중단.

T4 Perception (60초 인계 시험과 동일한 2Hz 설정):
```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u br1_quality/run_perception_hold.py --live --team-diagnostic --pose-topic /br1/pose_common_diagnostic --output runs/team_diagnostic/perception_stage4.npz --free-hz 2
```
T5 Costmap:
```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u br1_quality/run_costmap.py --input runs/team_diagnostic/perception_stage4.npz
```
T6 상태/로그 확인:
```bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
ros2 topic hz /br1/pose_common_diagnostic
ros2 topic echo /br1/pose_common_diagnostic std_msgs/msg/String --once --full-length
cat runs/team_diagnostic/quality/fusion_status.json
cat runs/team_diagnostic/quality/costmap_status.json
python3 integration/capture.py --seconds 60 --output runs/integration_capture_$(date +%s)
```
종료는 T6→T5→T4→T3→T2→T1 Ctrl+C. 모터 전원/토크 안전 절차는 별도 HW 담당자 지침 준수.

## 인계 파일
- `interface.md`: 진단 입력 계약 및 사용 제한
- `configuration.md`: 시험 설정
- `verification/`: 로그 재검증 및 미완료 항목
- `logs/`: 상태 전체, 지도 대표 표본, 성능 CSV/JSON, WASD 발췌
- `sampling_manifest.json`: 원본 대비 추출 내역
- `examples/replay_reader.py`: 저장 로그 검사 (모터/ROS 미사용)
- `examples/state_map_reader.py`: ROS 상태와 NPZ 지도 읽기 전용 예제
- `versions_manifest.json`: 포함 파일 SHA256 (Git commit/외부 모델 버전 대체 아님)

출발·정지·전환 응답은 담당자 보고 기준 `planning_team`, `feature/br1-command-generator`, `delivery_20270102/` 참조. 해당 자료는 중복 포함하지 않았으며 이 인계본에서 독립 검증하지 않았다.
