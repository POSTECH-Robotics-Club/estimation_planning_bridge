[README.md](https://github.com/user-attachments/files/36987918/README.md)
# BR1 | 밸런싱 로봇의 상태 추정과 장애물 지도

STM32가 전달하는 자세와 바퀴 상태를 수집하고, LiDAR와 Depth 관측을 odom 좌표계에서 비교한다. 이번 정리의 범위는 **로컬 코스트맵과 글로벌 누적 지도 시각화**까지다. 자동 제동이나 자율주행 기능을 활성화하지 않는다.

[작업 현황](docs/STATUS.md) · [측정 및 수동 주행](docs/OPERATION.md) · [LiDAR 도구](BR1_LIDAR_MAPPING/README.md) · [팀 인터페이스](Perception_MPPI_Interface_v1.0_KR.md)

![합성 관측 15프레임의 로컬 위험 영역과 누적 점유 이력](docs/demo/map.png)

## 1. 실제 로봇 실행 가이드

### 1.1 환경 및 준비

| 항목 | 구성 |
|---|---|
| PC | Windows, VSCode, PowerShell, OpenSSH |
| Jetson | Orin NX, Ubuntu 22.04, ROS2 Humble, Python 3.10 |
| 제어기 | STM32 NUCLEO-F103RB, ODrive S1, BMI088 |
| 센서 | YDLIDAR X4, RealSense D435i, 좌우 Encoder |
| 프로젝트 | PC `C:\BR1`, Jetson `~/BR1_MPPI` |
| 통신 | SSH, STM32 `/dev/ttyACM0`, LiDAR `/dev/ttyUSB0` |

이 절은 실제 장비에서 수정한 최신 파일을 수집한 배포본을 기준으로 한다. 최초 제공 ZIP에는 `csv_pose_adapter.py`, `fusion_dashboard.py`, `costmap.py`, `run_costmap.py`, `global_mapping.py`, `costmap_dashboard.py`가 없을 수 있다. `collect_br1.py`로 PC와 Jetson의 최신 코드를 수집하고 누락 여부를 확인한다. 정상 작동했던 Jetson의 패치된 LiDAR SDK 및 ROS2 설치본도 별도로 보존한다. 일반 SDK로 덮어쓰지 않는다.

### 1.2 로봇 전원 및 연결

1. 차체를 넘어지지 않도록 지지하고 바퀴 주변을 비운다. 배터리, 전원 커넥터, 센서 및 모터 연결을 확인한다. 배터리 손상이나 충전 오류가 있으면 사용하지 않는다.
2. 장비의 정해진 전원 절차에 따라 Jetson과 제어기를 켠다. 초기에는 모터 구동을 비활성화한다.
3. PC와 Jetson을 같은 네트워크에 연결한다. 아래 IP는 기존 실험값이며 변경될 수 있다. 공개 저장소에서는 실제 IP를 환경에 맞게 대체한다.

Windows PowerShell:

```powershell
ssh pandora@172.27.58.43
```

Jetson:

```bash
cd ~/BR1_MPPI
hostname
hostname -I
ls -l /dev/ttyACM* /dev/ttyUSB*
lsusb
```

ST-LINK, CP210x, RealSense가 인식되어야 한다. 장치 번호가 바뀌면 설정을 확인한다.

### 1.3 최초 환경 확인

기존 정상 동작 환경을 우선 사용한다. 아래 설치는 가상환경이 없는 경우에만 수행한다.

```bash
cd ~/BR1_MPPI
sudo apt install python3.10-venv
python3 -m venv --system-site-packages .venv_perception
source .venv_perception/bin/activate
python -m pip install numpy==1.26.4 scipy==1.15.3 matplotlib==3.10.5
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
python -c 'import numpy, scipy, rclpy, pyrealsense2; print("imports OK")'
```

RealSense SDK 및 Python 바인딩은 Jetson에 맞는 설치본이 필요하다. 위 명령만으로 신규 장비의 전체 설치가 완료되는 것은 아니다. LiDAR 복구는 [SDK 복구 기록](jetson_lidar_recovery/README.md)을 참고한다.

### 1.4 실행 순서 요약

각 터미널은 독립적으로 SSH 접속하며 실행 상태를 유지한다. T9만 Windows에서 실행한다.

| 터미널 | 프로그램 | 출력 |
|---|---|---|
| T1 | LiDAR ROS2 driver | `/scan` |
| T2 | Robot Dashboard | CSV, 8765 |
| T3 | LiDAR Mapping (선택) | 8766 |
| T4 | CSV Pose Adapter + Publisher | `/br1/pose` |
| T5 | Perception | `perception_stage4.npz` |
| T6 | Fusion Dashboard (선택) | 8768 |
| T7 | Costmap Generator | `perception_costmap.npz` |
| T8 | Costmap + Global Map Dashboard | 8769 |
| T9 | SSH 포트 포워딩 | PC 브라우저 연결 |

### T1 — LiDAR 실행

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
ros2 run ydlidar_ros2_driver ydlidar_ros2_driver_node \
  --ros-args --params-file "$HOME/BR1_MPPI/config/X4_dtr_on.yaml"
```

`[BR1] Starting motor before scan command`, `Lidar has started!`를 확인한다. X4는 128000 baud, DTR true 설정을 사용했다. 별도 SSH에서 ROS 환경을 source하고 `timeout 8s ros2 topic hz /scan`으로 약 8.1 Hz를 확인한다.

### T2 — 로봇 상태값 생성 및 CSV 저장

```bash
cd ~/BR1_MPPI
python3 scripts/br1_dashboard.py --no-camera
```

시작 메시지의 CSV 경로와 인증 문자열을 포함한 8765 URL을 기록한다. `--no-camera`는 T5가 RealSense를 독점하도록 하는 옵션이다. 옵션이 없으면 최신 수정본을 수집해야 한다. CSV에는 위치, 자세, 속도, Encoder, IMU, 토크 및 유효성 플래그가 기록된다. 밸런싱 비활성 상태에서는 odometry가 유효하지 않을 수 있다.

### T3 — 독립 LiDAR 지도 (선택)

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
cd ~/BR1_MPPI/BR1_LIDAR_MAPPING
CSV="$(ls -t ~/BR1_MPPI/runs/wasd_*.csv | head -n 1)"
echo "$CSV"
python3 br1_mapping.py live --dashboard-csv "$CSV"
```

CSV가 T2의 실제 활성 파일인지 확인한다. LiDAR yaw 보정은 -90도였으며 독립 지도 설정은 Fusion Costmap과 별개다.

### T4 — 상태 추정값 ROS2 발행

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
CSV="$(ls -t runs/wasd_*.csv | head -n 1)"
echo "$CSV"
python -u perception/csv_pose_adapter.py --csv "$CSV" --hz 100 | \
  python -u perception/pose_publisher.py
```

별도 SSH에서 ROS 환경을 source한 뒤 `timeout 5s ros2 topic echo /br1/pose --once`로 x, y, yaw, roll, pitch, stamp_ns, frame_epoch, valid를 확인한다. 100 Hz는 요청 상한이며 실측 보장값이 아니다. T2를 재시작하면 T4도 새 CSV를 참조하도록 재시작한다.

### T5 — LiDAR + Depth Fusion

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
python -u perception/run_perception.py --live --pose-topic /br1/pose \
  --output runs/perception_stage4.npz 2>&1 | tee runs/perception_debug.log
```

`diagnostic 1 205 93883` 형태의 출력에서 순서대로 sequence, LiDAR 점 수, Depth 점 수를 확인한다. Depth 0은 해당 프레임에서 융합되지 않았음을 뜻한다. 과거 실측 33% 및 55% 사례가 있으며 지속적인 50% 성공률은 보장되지 않는다.

### T6 — Fusion Map (선택)

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u perception/fusion_dashboard.py --port 8768 --input runs/perception_stage4.npz
```

### T7 — Inflation 및 Distance Field

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
grep -n INFLATION_RADIUS perception/costmap.py
python -u perception/run_costmap.py
```

최신 실험 설정은 `INFLATION_RADIUS = 0.381066`이다. Sequence 증가 및 Processing 출력(실측 약 28~35 ms)을 확인한다. Unknown은 255로 보존하며, 장애물 영향이 없다고 Free로 판단하지 않는다.

### T8 — Local + Global Map

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u perception/costmap_dashboard.py
```

최신 글로벌 맵 패치가 적용된 파일이 필요하다. 좌측은 Occupancy / Inflation / Planning / Distance Field 전환, 우측은 20×20 m 누적 장애물 및 이동 경로다. 서버 재시작 또는 epoch 변경 시 누적 맵이 초기화된다. SLAM이나 영구 저장은 아니다.

### T9 — Windows 브라우저 연결

기존 포워딩이 없는 상태에서 별도 Windows PowerShell을 열고 실행한다. SSH 접속 후 Jetson에서 실행하는 명령이 아니다.

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 8765:127.0.0.1:8765 -L 8766:127.0.0.1:8766 -L 8768:127.0.0.1:8768 -L 8769:127.0.0.1:8769 pandora@172.27.58.43
```

비밀번호 입력 후 출력 없이 대기하는 것이 정상이다. 이미 연결된 포트는 중복 지정하지 않는다.

| 주소 (브라우저에 직접 입력) | 기능 |
|---|---|
| `http://127.0.0.1:8765/#...` | T2에서 출력된 전체 인증 URL 사용 |
| `http://127.0.0.1:8766/` | LiDAR Map |
| `http://127.0.0.1:8768/` | Fusion Map |
| `http://127.0.0.1:8769/` | Local Costmap + Global Map |

### 1.5 수동 주행하며 지도 생성

모터 구동은 숙련된 담당자와 비상 정지 수단이 있는 평탄한 시험 공간에서만 수행한다. 먼저 측정 전용으로 센서와 지도 상태를 확인한다. T2를 종료하고 `python3 scripts/br1_dashboard.py --drive --no-camera`로 재실행한다. T4도 새 CSV를 참조하도록 재시작하고, T3를 사용 중이면 동일하게 새 CSV로 재시작한다. 새 인증 URL을 사용한다.

ODrive READY, IMU 및 Encoder 정상 상태를 확인한다. 차체를 수직으로 지지한 상태에서 팀 펌웨어의 파란 B1(USER) 버튼으로 밸런싱을 시작한다. 이미 밸런싱 중이면 다시 누르지 않는다. 안정된 상태에서 브라우저의 연속 주행 허용 버튼을 누르고 저속으로 시험한다.

| 키 | 기능 |
|---|---|
| W / S | 전진 / 후진 |
| A / D | 좌회전 / 우회전 |
| Space / Esc | 이동 목표 0 및 입력 잠금 |

키를 떼어도 연속 주행할 수 있다. 자동 장애물 회피 및 자동 제동은 없다. 모터를 비활성화하고 차체를 지지한 채 바퀴를 굴리는 방식으로 지도 시험을 먼저 수행할 수 있다. 단, 유효한 Encoder/Odometry가 제공되어야 한다.

### 1.6 출력값 검증 및 저장

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python - <<'PYCODE'
import numpy as np, time
with np.load('runs/perception_stage4.npz', allow_pickle=False) as d:
    for k in ('robot_x','robot_y','robot_yaw','robot_roll','robot_pitch',
              'origin_x','origin_y','origin_yaw','sequence','frame_epoch','valid'):
        print(k, d[k].item() if k in d.files else 'MISSING')
    print('Age ms:', (time.time_ns()-int(d['stamp_ns'].item()))/1e6)
    print('Occupancy:', np.unique(d['occupancy'], return_counts=True))
PYCODE
```

Pose가 숫자로 표시되고 sequence가 계속 증가하며 Age가 0~300 ms 범위인지 확인한다. `valid=False`는 현재 의도된 진단 모드다. 시간 동기화가 완전히 검증된 것은 아니다.

| 생성 파일 | 내용 |
|---|---|
| `runs/wasd_*.csv` | STM32 상태 및 odometry 로그 |
| `runs/perception_debug.log` | Fusion 진단 로그 |
| `runs/perception_stage4.npz` | 최신 LocalGrid, Pose, tracks, health |
| `runs/perception_costmap.npz` | 최신 거리장 및 비용맵 |

NPZ는 최신 프레임으로 덮어쓰므로 전체 이력 파일이 아니다. 필요한 시점의 파일을 별도 이름으로 복사한다. CSV는 용량이 계속 증가하므로 디스크 여유를 확인한다.

### 1.7 종료 순서

Space/Esc로 이동을 정지하고 차체를 지지한다. 팀 장비의 확인된 정지 절차로 밸런싱을 해제하고 모터 토크가 해제되었는지 확인한다. B2 RESET을 사용할 경우에도 토크 해제를 직접 확인한다. Ctrl+C만으로 STM32 제어가 정지하지 않는다. 이후 T8→T7→T6→T5→T4→T3→T2→T1 순서로 프로그램을 종료하고 T9를 닫는다. 장비 전원은 팀의 정상 종료 절차를 따른다.

### 1.8 문제 해결

| 증상 | 확인 |
|---|---|
| ERR_CONNECTION_REFUSED | Windows 포워딩 및 Jetson 서버 실행 확인 |
| Pose 없음 | T4 실행 여부, 활성 CSV 경로, valid_odom 확인 |
| NPZ 갱신 중단 | `/scan`, `/br1/pose`, 로그 및 timestamp 확인 |
| RealSense 사용 오류 | T2의 `--no-camera`, 다른 카메라 프로세스 종료 |
| Global Map 없음 | 최신 Dashboard 패치 및 global_mapping.py 확인 |
| IMU NO_IMU / Encoder STALE | 모터 구동 금지, 하드웨어 및 펌웨어 상태 확인 |

```bash
# Jetson
ss -ltnp | grep -E '8765|8766|8768|8769'
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8769/
stat -c '%y %n' runs/perception_stage4.npz runs/perception_costmap.npz
ps -ef | grep -E '[c]sv_pose_adapter|[p]ose_publisher|[r]un_perception|[r]un_costmap'
```

```powershell
# Windows
Test-NetConnection 127.0.0.1 -Port 8769
```

## 2. 개발 현황

| 완료 또는 기본 동작 확인 | 미완료 또는 추가 검증 필요 |
|---|---|
| 실제 밸런싱 및 WASD | 정량적인 odometry 오차 및 slip 보정 |
| IMU, Encoder, CSV 로깅 | 정밀 센서 시간 동기화 |
| X4 연결 및 ROS2 발행 | Depth 융합률 개선 |
| Pose 발행 및 NPZ 저장 | 실제 Free Space 및 장애물 잔상 제거 |
| Local Rolling Grid 및 Inflation | 글로벌 맵 영구 저장 및 SLAM |
| Global Map 화면 표시 | 누적 지도 정확도 및 동적 장애물 추적 |
| 진단용 Distance Field | 실제 MPPI 통합 및 자율주행 안전 검증 |

자세한 내용은 [STATUS](docs/STATUS.md)를 참고한다. 현재 단계는 진단용 지도이며 실제 자율주행을 승인하지 않는다.

---

## 로봇 없이 확인하기

Windows PowerShell에서 이 README가 있는 폴더로 이동한다. Python 3.12 환경이 이미 있으면 첫 줄을 생략한다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-costmap.txt
.\.venv\Scripts\python.exe perception\br1_map_review.py --demo
Start-Process .\runs\review\map.png
```

로컬 4×4 m는 1칸 2 cm, 전체 20×20 m는 1칸 5 cm다. 위쪽이 odom +X, 왼쪽이 +Y다. 청록색은 자세와 경로, 빨간색은 점유 지점, 주황색은 충돌 범위, 노란색은 추가 여유, 짙은 회색은 미확인, 흰색은 입력에서 명시된 Free다. 예시는 모의 관측이다.

- 로봇 30×30 cm 기준 외접 반경에 5 cm를 더한 약 26.2 cm를 보존했다. 기존 50 cm 한계까지 남는 여유 폭만 절반으로 줄여 바깥 반경 약 38.1 cm를 사용한다. 이 값은 새 진단 도구에 적용된다. 구형 독립 LiDAR 도구의 설정은 별도다.
- 전체 맵은 원점 기준 ±10 m로 고정된다. 범위 밖 점은 제외하고 개수를 표시한다. epoch가 바뀌면 경로와 이력을 초기화한다. 위치는 이미 odom 좌표로 표현된 셀 중심에서 계산한다.
- 전체 지도에 남은 빨간 점은 과거 관측을 포함한다. 이동한 물체의 흔적도 남는다. 미관측으로 바뀌었다고 통행 가능한 것으로 처리하지 않는다.

## 실측 스냅샷 검토

```bash
python3 perception/br1_map_review.py runs/frame01.npz runs/frame02.npz
python3 perception/br1_map_review.py --live runs/perception_stage4.npz
```

첫 줄은 실제 파일명을 시간순으로 넣어 사용한다. 마지막 epoch의 그림과 history.npz를 runs/review에 저장한다. 단일 최신 NPZ로 과거 경로를 복원할 수 없다. 둘째 줄은 현재 실행 중인 Stage 4 출력을 읽어 PNG를 갱신한다. 300 ms 초과, 미래 시각, 순서 역전 시 중지한다. 중지 후 그림은 마지막 관측이다. Ctrl+C로 종료한다. 두 방식 모두 모터 명령을 보내지 않는다. valid=false인 자료도 진단 목적으로 시각화한다.

입력은 odom, origin_yaw=0, occupancy[행 y, 열 x], origin_x/y, resolution, stamp_ns, sequence, frame_epoch, robot_x/y/yaw가 필요하다. 실측 시 Unix ns를 사용한다. 기존 장비에서는 ROS2 Humble과 ~/ros2_br1_test/install/local_setup.bash 환경에 연결된 X4를 사용했다. /scan과 /br1/pose에 새 메시지가 있어야 한다. RealSense는 한 프로세스만 연다. 구형 dashboard에 --no-camera가 없다면 동시에 실행하지 않는다. 구형 사용 문서의 JETSON_HOST는 실제 호스트명으로 바꾼다.

## 구성과 테스트

| 경로 | 내용 |
|---|---|
| src/simulation, scripts | MuJoCo 모델, LQR, 로깅, 수동 주행, 브리지 |
| perception | 센서 변환, 추적 실험, 전송 및 지도 검토 |
| BR1_LIDAR_MAPPING, config | X4 설정과 별도 LiDAR 진단 프로그램 |
| examples, tests | 합성 입력과 회귀 시험 |
| mapping_replay, random_mapping, mobile_mapping | 이전 데모 |
| jetson_lidar_recovery | SDK 복구 기록. 장비 설치본은 별도 보존 |

```bash
python -m unittest discover -s perception
python -m unittest discover -s tests
python -m unittest discover -s BR1_LIDAR_MAPPING
```

전체 PC 시뮬레이션은 requirements.txt를 사용한다. Jetson의 ROS2, 카메라 SDK, STM32 펌웨어는 별도 환경이다. 팀 실측 team_data.zip은 공개본에서 제외했다. 재생 시 별도로 제공받아야 한다.

## GitHub에 올리기

수집 후 생긴 repo 폴더만 대상으로 한다. 개인 주소, 팀 데이터, 소스 공개 권한, CAD 및 외부 의존성 라이선스를 검토한다. 기존 저장소를 별도 경로에 clone하고 새 브랜치에서 프로젝트를 반영한다. 기존 저장소에서 BR1 하위 폴더를 사용한다면 복사 대상도 그 하위 폴더로 지정한다.

```powershell
$src = (Get-Location).Path
$dst = Join-Path $env:TEMP ("br1-review-" + (Get-Date -Format yyyyMMddHHmmss))
git clone https://github.com/POSTECH-Robotics-Club/estimation_planning_bridge.git $dst
if ($LASTEXITCODE -ne 0) { throw "clone failed" }
Set-Location $dst
git switch -c ("mapping-" + (Get-Date -Format yyyyMMddHHmmss))
if ($LASTEXITCODE -ne 0) { throw "branch failed" }
robocopy $src $dst /E /XD .git .venv .venv_perception runs logs __pycache__
if ($LASTEXITCODE -ge 8) { throw "copy failed" }
git add -A
git diff --cached --stat
git diff --cached
```

변경 내역을 검토한 뒤 별도로 실행한다. 위 복사는 저장소에만 있는 파일을 삭제하지 않는다.

```powershell
git commit -m "BR1 state estimation and global mapping checkpoint"
git push -u origin HEAD
```
