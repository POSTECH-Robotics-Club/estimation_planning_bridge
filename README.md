# BR1 — 전체 프로그램 실행 및 UKF·CNN 융합 검증

현재 개발한 프로그램은 밸런싱 로봇에서 상태 데이터와 주변 환경 정보를 수집하고, 이를 자율주행 MPPI 제어기에 전달하기 위한 프로그램이다.

MPPI 제어 자체는 포함하지 않으며, MPPI 제어 이전 단계까지의 데이터 생성 및 처리를 담당한다.

## 1. 전체 시스템 구조

```mermaid
flowchart TD
    A["STM32 / ODrive: IMU · Encoder · Torque"] --> B["상태 측정: br1_dashboard.py"]
    C["LiDAR / RealSense: 거리 · 장애물 · Depth"] --> D["Perception: 자세 보정 · LiDAR/Depth 융합"]
    B --> E["UKF + CNN: 12상태 추정 · 동역학 잔차 보정 · 슬립 · 공분산"]
    B --> D
    D --> F["Costmap: Local Map · Global Map · 동적 장애물"]
    E --> G["Estimation Planning Bridge"]
    F --> G
    G -. "좌표계 및 지연 검증 이후 연결" .-> H["MPPI 자율주행 제어기: 별도 개발 대상"]
```

현재 UKF·CNN은 독립적으로 상태를 추정하고 있으며, 코스트맵은 검증된 기존 `/br1/pose`를 사용한다.

## 2. 최초 파일 업로드

### 2-1. 개발 및 실행 환경

| 구분 | 경로 및 환경 |
|---|---|
| Windows 개발 폴더 | `C:\estimation_planning_bridge` |
| Jetson 실행 폴더 | `~/BR1_MPPI` |
| Jetson 계정 | `pandora` |
| Jetson IP | `172.27.58.43` |
| 운영체제 | Ubuntu 22.04 |
| ROS | ROS2 Humble |
| LiDAR | YDLIDAR X4 |
| Depth Camera | RealSense D435i |

IP는 로봇 및 네트워크 환경에 따라 변경될 수 있다.

### 2-2. 새로운 UKF·CNN 연동 코드 업로드

Windows PowerShell에서 실행한다.

```powershell
cd C:\estimation_planning_bridge

ssh pandora@172.27.58.43 "mkdir -p ~/BR1_MPPI/team_estimation"

scp BR1/team_estimation/bootstrap.py BR1/team_estimation/h16.py BR1/team_estimation/run.py BR1/team_estimation/README.md pandora@172.27.58.43:~/BR1_MPPI/team_estimation/
```

검증 프로그램까지 업로드하려면:

```powershell
scp -r BR1/team_estimation/tests pandora@172.27.58.43:~/BR1_MPPI/team_estimation/
```

기존 밸런싱, WASD, 센서 및 매핑 프로그램은 그대로 유지한다.

### 2-3. 상태 추정 팀 원본 확인

Jetson에서 실행한다.

```bash
ls ~/br1_live2_20261226
ls ~/br1_latency_20261215
```

필요한 모델 파일 확인:

```bash
ls ~/br1_live2_20261226/code/cnn_norm.npz
ls ~/br1_latency_20261215/cnn/cnn_h16_weights.npz
ls ~/br1_latency_20261215/cnn/cnn_h16_fp32.plan
ls ~/br1_latency_20261215/cnn/cnn_h16_parity.npz
```

팀 원본은 우리 GitHub 저장소에 중복 업로드하지 않는다.

- [상태 추정 팀 GitHub](https://github.com/POSTECH-Robotics-Club/Prc_state_estimation_team)
- [Estimation Planning Bridge GitHub](https://github.com/POSTECH-Robotics-Club/estimation_planning_bridge)

팀 저장소에 현재 사용하는 12월 모델과 TensorRT 엔진까지 모두 포함되어 있는지는 별도로 확인해야 한다.

## 3. Jetson 연결

Windows PowerShell에서 각각의 터미널을 열고 접속한다.

```powershell
ssh pandora@172.27.58.43
```

터미널 1~6, 8, 9는 Jetson에서 실행하며, 터미널 7만 Windows에서 실행한다.

## 4. 전체 프로그램 실행

### 터미널 1 — LiDAR 실행

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash

ros2 run ydlidar_ros2_driver \
ydlidar_ros2_driver_node \
--ros-args \
--params-file "$HOME/BR1_MPPI/config/X4_dtr_on.yaml"
```

정상 작동 확인:

```text
[BR1] Starting motor before scan command
Lidar has started!
```

별도 터미널에서 측정 주파수를 확인할 수 있다.

```bash
source /opt/ros/humble/setup.bash
ros2 topic hz /scan
```

이전 실기 측정 기준 약 8 Hz로 작동하였다.

### 터미널 2 — 로봇 상태 측정 및 WASD

#### 상태 측정만 수행하는 경우

```bash
cd ~/BR1_MPPI

source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash

python -u scripts/br1_dashboard.py
```

#### WASD 제어까지 수행하는 경우

상태 측정 전용 프로그램을 종료하고 로봇의 밸런싱이 정상인지 먼저 확인한 후 실행한다.

```bash
cd ~/BR1_MPPI

source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash

python -u scripts/br1_dashboard.py --drive
```

두 프로그램을 동시에 실행하지 않는다.

#### WASD 조작

| 키 | 기능 |
|---|---|
| W | 전진 |
| S | 후진 |
| A | 좌회전 |
| D | 우회전 |
| Space | 이동 명령 정지 |
| Esc | 이동 명령 정지 |

상태 측정 전용 모드는 WASD 명령을 송신하지 않는 방식이며, STM32 밸런싱이나 모터 토크를 해제하는 모드는 아니다.

#### 데이터 저장 위치

```text
~/BR1_MPPI/runs/wasd_*.csv
```

이 CSV는 터미널 8에서 실행하는 UKF·CNN 프로그램의 입력으로 사용된다.

### 터미널 3 — 기본 자세 데이터 확인

```bash
source /opt/ros/humble/setup.bash

ros2 topic hz /br1/pose
```

전체 자세 정보 확인:

```bash
ros2 topic echo /br1/pose \
std_msgs/msg/String --once --full-length
```

주요 확인 항목:

```text
valid: true
estimate_valid: true
pose_transform_valid: true
```

터미널 3은 확인용이므로 생략해도 된다.

### 터미널 4 — LiDAR·Depth 융합 및 자세 보정

```bash
cd ~/BR1_MPPI

source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u br1_quality/run_perception_hold.py \
--live \
--pose-topic /br1/pose \
--no-free
```

자세 보정의 기본 원리:

$$
\mathbf p_{odom}=
\mathbf T_{odom\leftarrow base}
\mathbf T_{base\leftarrow sensor}
\mathbf p_{sensor}
$$

정상 작동 출력:

```text
fusion OK LIVE Hz 8.05 LIVE% 96.3 schema PASS
```

`--no-free`는 이전에 연산 부하를 줄이기 위해 사용한 옵션이다. 최종 Free 영역 생성 요구사항은 이 옵션을 제외한 별도의 성능 검증이 필요하다.

### 터미널 5 — Costmap 생성

```bash
cd ~/BR1_MPPI

source .venv_perception/bin/activate

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u br1_quality/run_costmap.py
```

지도 기본 사양:

| 항목 | 값 |
|---|---|
| Local Map 범위 | 4 × 4 m |
| Grid 크기 | 200 × 200 |
| Grid 해상도 | 0.02 m |
| 로봇 크기 | 약 0.3 × 0.3 × 0.3 m |
| 좌표계 | odom 기준 |

### 터미널 6 — Costmap 화면 표시

```bash
cd ~/BR1_MPPI

source .venv_perception/bin/activate

python -u br1_quality/costmap_dashboard_hold.py
```

접속 주소:

```text
http://127.0.0.1:8769/
```

### 터미널 7 — Windows 브라우저 연결

Windows PowerShell에서 실행한다.

```powershell
ssh -N -o ExitOnForwardFailure=yes `
-L 8765:127.0.0.1:8765 `
-L 8769:127.0.0.1:8769 `
pandora@172.27.58.43
```

| 프로그램 | 접속 주소 |
|---|---|
| 상태 측정 Dashboard | 터미널 2에서 출력된 토큰 포함 주소 |
| WASD 제어 | 터미널 2에서 출력된 토큰 포함 주소 |
| Costmap | http://127.0.0.1:8769/ |

### 터미널 8 — UKF·CNN 통합 상태 추정

#### 8-1. 외부 팀 코드 연결 확인

```bash
cd ~/BR1_MPPI

source /opt/ros/humble/setup.bash

export BR1_TEAM_LIVE="$HOME/br1_live2_20261226"
export BR1_TEAM_LATENCY="$HOME/br1_latency_20261215"

python3 team_estimation/bootstrap.py
```

정상 출력:

```text
Team dependency paths OK
```

#### 8-2. CNN 모델 검증

```bash
python3 team_estimation/h16.py --backend tensorrt
```

정상 출력:

```text
H16 PARITY PASS
```

#### 8-3. UKF·CNN 통합 실행

터미널 2에서 상태 데이터가 수집되고 있어야 한다. 초기 보정이 진행되는 동안 로봇을 안전하게 정지 상태로 유지한다.

```bash
nice -n 10 python3 -u team_estimation/run.py \
--backend tensorrt \
--ros
```

#### UKF와 CNN의 융합 원리

```mermaid
flowchart TD
    A["IMU · Encoder · Torque"] --> B["Nominal Dynamics: 물리 기반 동역학 모델"]
    A --> C["H16 CNN: 센서 이력 · 가속도 잔차 3개 추정"]
    B --> D["CNN 잔차가 반영된 동역학 모델"]
    C --> D
    D --> E["12상태 UKF: Prediction · Measurement Update"]
    E --> F["MPPI 입력 후보: x, y, yaw, v, omega"]
```

$$
f_{corrected}=f_{nominal}+\Delta f_{CNN}
$$

CNN은 별도로 위치를 계산하는 프로그램이 아니라, 물리 기반 동역학 모델에서 발생하는 오차를 추정하여 UKF의 상태 예측에 반영하는 방식이다.

### 터미널 9 — UKF·CNN 출력 확인

```bash
source /opt/ros/humble/setup.bash

ros2 topic echo /br1/pose_ukf_cnn_team \
std_msgs/msg/String --once --full-length
```

출력 주파수 확인:

```bash
ros2 topic hz /br1/pose_ukf_cnn_team
```

## 5. UKF와 CNN이 실제로 융합되었는지 확인하는 방법

**단순히 UKF 프로그램과 CNN 프로그램이 각각 작동하는 것만으로는 융합이 확인된 것이 아니다.** CNN의 추론 결과가 실제 UKF 상태 예측에 반영되는지 확인해야 한다.

### 5-1. 실시간 결과 확인

터미널 8을 실행한 상태에서 새로운 터미널을 열고 실행한다.

```bash
cd ~/BR1_MPPI

watch -n 1 'python3 -m json.tool runs/team_ukf_cnn_latest.json'
```

전체 출력에서 다음 항목들을 확인한다.

| 확인 항목 | 정상 결과 | 의미 |
|---|---|---|
| `reason` | `OK_SHADOW_CNN` | UKF·CNN 통합 연산 정상 후보 |
| `cnn_status` | `APPLIED` | CNN 보정 적용 상태 |
| `cnn_calls` | 지속 증가 | CNN 실제 추론 수행 |
| `cnn_outputs` | 지속 증가 | CNN 보정 추정 결과 생성 |
| `cnn_residual_accel` | 유한한 수치 3개 | CNN이 계산한 동역학 잔차 |
| `estimate_valid` | `true` | 상태 추정 후보 유효 |
| `candidate_valid` | `true` | 추정 후보 정상 생성 |
| `covariance_12` | 12×12 행렬 | UKF 상태 공분산 |
| `backend` | `tensorrt` | GPU 기반 TensorRT 추론 |
| `candidate_mppi_state` | 수치 5개 | MPPI 상태 후보 |

### 5-2. 필요한 값만 실시간으로 표시

다음 프로그램은 기존 상태 추정 코드를 수정하지 않고 출력 파일만 읽는다.

```bash
cd ~/BR1_MPPI

python3 - <<'PY'
import json
import time
from pathlib import Path

path = Path("runs/team_ukf_cnn_latest.json")

while True:
    try:
        d = json.loads(path.read_text())

        print("\033[2J\033[H", end="")

        print("===== BR1 UKF + CNN LIVE =====")
        print("Sequence       :", d.get("sequence"))
        print("Status         :", d.get("reason"))
        print("Backend        :", d.get("backend"))
        print("CNN Status     :", d.get("cnn_status"))
        print("CNN Calls      :", d.get("cnn_calls"))
        print("CNN Outputs    :", d.get("cnn_outputs"))
        print("CNN Residual   :", d.get("cnn_residual_accel"))

        print("--------------------------------")

        print("X [m]          :", d.get("x"))
        print("Y [m]          :", d.get("y"))
        print("Yaw [rad]      :", d.get("yaw"))
        print("Velocity [m/s] :", d.get("v"))
        print("Omega [rad/s]  :", d.get("omega"))

        print("--------------------------------")

        print("Estimate Valid :", d.get("estimate_valid"))
        print("Candidate Valid:", d.get("candidate_valid"))
        print("MPPI Candidate :", d.get("candidate_mppi_state"))
        print("Processing P95 :", d.get("processing_p95_ms"))
        print("Data Age [ms]  :", d.get("age_ms"))
        print("Control Ready  :", d.get("control_ready"))
        print("Filter Segment :", d.get("filter_segment"))

    except Exception as e:
        print("Waiting:", e)

    time.sleep(1)
PY
```

`Sequence`, `CNN Calls`, `CNN Outputs`가 계속 증가하는지 확인한다. 숫자가 증가하지 않으면 이전 출력 파일만 보고 있을 가능성이 있다.

### 5-3. 실제 이전 실험 결과

이전에 로봇에서 직접 확인했던 결과는 다음과 같다.

| 항목 | 측정 결과 |
|---|---:|
| CNN 추론 횟수 | 10,235회 |
| CNN 보정 출력 | 10,213회 |
| 처리 시간 P95 | 6.46 ms |
| 측정 당시 데이터 나이 | 62.37 ms |

당시 실제 출력:

```text
reason: OK_SHADOW_CNN
cnn_status: APPLIED
backend: tensorrt
estimate_valid: true
candidate_valid: true

cnn_residual_accel:
[-0.02740, 0.18951, 0.09402]
```

이는 당시 Jetson에서 CNN 추론 및 보정된 UKF 추정 후보의 생성이 이루어졌음을 확인한 결과이다.

### 5-4. CNN 적용 여부에 따른 상태 구분

| 출력 상태 | 판단 |
|---|---|
| `OK_SHADOW_CNN` + `APPLIED` | UKF·CNN 통합 추정 후보 생성 |
| `UKF_ONLY_HISTORY_WAIT` | CNN 입력 이력 축적 중 |
| `STANDSTILL_ZERO_WAIT` | 초기 정지 보정 중 |
| `NO_CHECKPOINT` | 이전 프로그램에서 CNN 모델 미연결 |
| `CSV_TIMEOUT` | 상태 측정 데이터 수신 실패 |
| `MCU_STATE_INVALID` | 로봇 상태 데이터 유효성 문제 |
| CNN Calls 증가하지 않음 | CNN 추론 정지 또는 데이터 입력 문제 |

### 5-5. UKF 단독과 UKF·CNN 융합 결과 비교 검증

실제 필터 연산을 비교하는 오프라인 재생 검증 방법이다. 모터 제어는 수행하지 않는다.

#### UKF 단독 검증

```bash
cd ~/BR1_MPPI

python3 team_estimation/tests/replay_check.py \
~/br1_live2_20261226/ref/csv/S4.csv \
~/br1_live2_20261226/ref/S4-torque1_live.npz \
--arm ukf
```

#### UKF·CNN 융합 검증

```bash
cd ~/BR1_MPPI

python3 team_estimation/tests/replay_check.py \
~/br1_live2_20261226/ref/csv/S4.csv \
~/br1_live2_20261226/ref/S4-cnn-torque1.npz \
--arm ukfcnn \
--backend numpy
```

#### TensorRT를 이용한 융합 검증

```bash
python3 team_estimation/tests/replay_check.py \
~/br1_live2_20261226/ref/csv/S4.csv \
~/br1_live2_20261226/ref/S4-cnn-torque1.npz \
--arm ukfcnn \
--backend tensorrt
```

TensorRT 검증은 해당 엔진을 사용할 수 있는 Jetson 환경에서 실행한다.

이 테스트는 동일한 입력 데이터를 팀의 원본 실험 결과와 비교하여 필터 연산이 재현되는지 검사한다.

이전 NumPy 기반 검증 결과:

| 항목 | UKF 단독 | UKF+CNN |
|---|---:|---:|
| 추정 출력 수 | 4,849 | 4,849 |
| 팀 원본과 출력 시각 일치 | 확인 | 확인 |
| 최대 상태 수치 차이 | 7.73 × 10⁻⁶ | 5.31 × 10⁻⁶ |

다만 이 수치는 팀 원본과의 재현 오차이지, 실제 로봇의 위치 추정 정확도나 CNN 적용에 따른 정확도 향상량을 의미하지 않는다.

## 6. UKF·CNN이 추정하는 상태 변수

| 번호 | 상태 변수 | 의미 | 단위 |
|---:|---|---|---|
| 1 | x | X 위치 | m |
| 2 | y | Y 위치 | m |
| 3 | v | 전진 속도 | m/s |
| 4 | γ | 지면 경사각 | rad |
| 5 | α | 경사면 상승 방향 | rad |
| 6 | β | 지면 기준 Pitch | rad |
| 7 | β̇ | Pitch 각속도 | rad/s |
| 8 | ψ | 지형 기준 Yaw | rad |
| 9 | ψ̇ | Yaw 각속도 | rad/s |
| 10 | bβ | Pitch 자이로 바이어스 | rad/s |
| 11 | bψ | Yaw 자이로 바이어스 | rad/s |
| 12 | Slip | 바퀴 슬립 속도 오차 | m/s |

MPPI에 전달할 기본 상태 벡터 후보:

$$
\mathbf{x}_{MPPI} =
\begin{bmatrix}
x\\y\\\psi\\v\\\omega
\end{bmatrix}
$$

추가적으로 12×12 상태 추정 공분산을 제공한다.

## 7. MPPI에 전달할 환경 데이터

| 데이터 | 형식 |
|---|---|
| Local Occupancy Grid | 200 × 200 `int8` |
| 지도 크기 | 4 × 4 m |
| 해상도 | 0.02 m |
| Occupied | 100 |
| Free | 0 |
| Unknown | -1 |
| Costmap | 충돌 및 위험 점수 |
| Dynamic Obstacle ID | 장애물 고유 식별값 |
| Dynamic Obstacle Position | x, y |
| Dynamic Obstacle Velocity | vx, vy |
| Obstacle Radius | 장애물 반경 |
| Observation Mask | 관측 종류, 나이 등 |
| Timestamp | 데이터 기준 시각 |
| Sequence | 데이터 순서 |
| Origin | 지도 원점 |
| Frame | 좌표계 |
| Valid | 데이터 유효성 |

이 표는 목표 출력 인터페이스를 포함한다. 동적 장애물 추적, Free 영역, Observation Mask 등은 실제 로봇에서 전체 필드의 성능과 정확도를 추가 검증해야 한다.

## 8. 전체 실행 순서 요약

| 터미널 | 실행 프로그램 |
|---:|---|
| 1 | LiDAR ROS2 Driver |
| 2 | `br1_dashboard.py` |
| 3 | Pose Monitor |
| 4 | `run_perception_hold.py` |
| 5 | `run_costmap.py` |
| 6 | `costmap_dashboard_hold.py` |
| 7 | SSH Port Forwarding |
| 8 | `team_estimation/run.py` |
| 9 | UKF·CNN Monitor |

### 목적별 최소 실행 터미널

| 목적 | 필요한 터미널 |
|---|---|
| 로봇 상태 측정 | 2 |
| WASD 제어 | 2, 7 |
| LiDAR 측정 | 1 |
| 센서 융합 | 1, 2, 4 |
| Local 및 Global Costmap 확인 | 1, 2, 4, 5, 6, 7 |
| UKF·CNN 융합 확인 | 2, 8, 9 |
| 전체 시스템 확인 | 1~9 |

## 9. 전체 개발 진행 상태

| 개발 사항 | 상태 |
|---|---|
| 로봇 상태 데이터 수집 | 완료 |
| WASD 제어 | 구현 완료 |
| LiDAR 구동 및 측정 | 완료 |
| IMU 기반 LiDAR 자세 보정 | 구현 완료 |
| Depth Camera 융합 | 실기 확인 |
| Depth 데이터 유지 | 구현 완료 |
| Local Costmap | 실기 확인 |
| Global Mapping | 실기 확인 |
| 동적 장애물 추적 | 정량 검증 필요 |
| UKF 연결 | 완료 |
| CNN 연결 | 완료 |
| UKF·CNN 융합 연산 | 이전 실기 확인 |
| TensorRT 가속 | 이전 실기 확인 |
| MPPI 입력 후보 생성 | 완료 |
| 외부 팀 원본 참조 방식 | 변경 후 실기 재검증 필요 |
| UKF 좌표계와 Costmap 좌표계 정합 | 검증 필요 |
| 실제 MPPI 제어 연동 | 별도 개발 |

현재 핵심 목표였던 UKF와 CNN의 통합 추정 및 MPPI 입력 후보 생성은 이전 Jetson 실험에서 확인했다. 다만 팀 코드 중복을 제거한 최신 구성에서는 TensorRT 재시험이 필요하며, `control_ready=false`, `mppi_state=null` 상태는 실제 자율주행 제어에 연결하지 않았음을 의미한다.

기존 밸런싱 프로그램을 변경하지 않고 위의 상태 추정 및 환경 인식 프로그램을 독립적으로 실행하는 것이 현재 시스템의 기본 구성이다.
