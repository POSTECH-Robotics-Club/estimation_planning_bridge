# BR1 실행 매뉴얼



## 0. Jetson_Source 업로드 및 실행 경로 구성 (최초 1회)

Windows의 `C:\estimation_planning_bridge\Jetson_Source` 폴더를 로봇의 Jetson으로 전송한다. 기존 로봇 프로그램을 종료하고 모터가 안전하게 정지한 상태에서 진행한다.

### 0-1. Jetson 계정 및 IP 확인

Jetson 터미널에서 실행한다.

```bash
whoami
hostname -I
```

아래 예시는 `pandora@172.27.58.43` 기준이다. 다른 로봇에서는 실제 계정과 IP로 변경한다.

### 0-2. Windows에서 최신 패키지 병합 및 소스코드 업로드

다운로드 폴더에 `BR1_UKF_CNN_STATE.zip`이 있는 경우 최초 1회 실행한다. Windows 소스와 Jetson 배포본을 함께 갱신한다.

```powershell
$stage = "$HOME\Downloads\BR1_UKF_CNN_STATE"
Expand-Archive "$HOME\Downloads\BR1_UKF_CNN_STATE.zip" $stage -Force
cd C:\estimation_planning_bridge
Copy-Item "$stage\BR1\ukf_cnn_state" .\BR1 -Recurse -Force
Copy-Item "$stage\BR1\ukf_cnn_state" .\Jetson_Source\BR1_MPPI -Recurse -Force
```

기존 Jetson에 새 패키지만 추가하는 경우 전체 업로드 대신 다음 명령을 사용한다.

```powershell
scp -r .\BR1\ukf_cnn_state pandora@172.27.58.43:~/BR1_MPPI/
```

전체 소스 배포가 필요한 경우 아래 0-2의 전체 업로드 및 0-3을 진행한다. 단일 패키지만 복사했다면 0-4로 이동한다.

Windows PowerShell에서 실행한다.

```powershell
cd C:\estimation_planning_bridge
scp -r .\Jetson_Source pandora@172.27.58.43:~/
ssh pandora@172.27.58.43
```

### 0-3. Jetson에서 기존 코드 백업 및 실행 경로에 복사

SSH 접속 후 Jetson 터미널에서 실행한다.

```bash
cd ~
ls -l ~/Jetson_Source
```

`BR1_MPPI`, `ros2_br1_test/src`, `ydlidar_br1_test`가 모두 있는지 확인한 후 아래 명령을 실행한다.

```bash
bash <<'SH'
set -e
cd "$HOME"
for d in BR1_MPPI ros2_br1_test/src ydlidar_br1_test; do
    test -d "$HOME/Jetson_Source/$d" || { echo "Missing: $d"; exit 1; }
done
stamp=$(date +%Y%m%d_%H%M%S)
for d in BR1_MPPI ros2_br1_test ydlidar_br1_test; do
    if [ -d "$d" ]; then
        cp -a "$d" "${d}_backup_${stamp}"
    fi
done
mkdir -p ~/BR1_MPPI ~/ros2_br1_test/src ~/ydlidar_br1_test
cp -a ~/Jetson_Source/BR1_MPPI/. ~/BR1_MPPI/
cp -a ~/Jetson_Source/ros2_br1_test/src/. ~/ros2_br1_test/src/
cp -a ~/Jetson_Source/ydlidar_br1_test/. ~/ydlidar_br1_test/
SH
```

### 0-4. 실행 환경 확인

```bash
ls /opt/ros/humble
ls ~/BR1_MPPI/.venv_perception/bin/python
ls ~/ros2_br1_test/install/local_setup.bash
ls -l /dev/serial/by-id/
ls ~/BR1_MPPI/ukf_cnn_state/run.py
```

`Jetson_Source`는 소스코드 백업이므로 Python 가상환경 및 빌드 결과물은 포함되지 않을 수 있다. 새로운 Jetson에서는 ROS2 Humble, Python 의존성, RealSense SDK 및 수정된 YDLIDAR SDK/ROS2 드라이버의 설치·재빌드가 필요하다. 기존 빌드가 있더라도 최신 SDK 수정 사항이 반영되었는지 확인한다. STM32 BR25 v4 통신 및 WASD 프로토콜, 시리얼 포트와 센서 장착 파라미터의 호환성을 확인한 후 아래 실행 절차를 진행한다. 최초 T2 실행은 측정 전용 모드로 검증한다.

---

## 1. 실행 환경

- Jetson Orin NX / Ubuntu / ROS2 Humble
- STM32 / ODrive S1 / YDLiDAR X4 / Intel RealSense D435i
- Jetson: `~/BR1_MPPI`
- Windows: `C:\estimation_planning_bridge`

## 2. Jetson 접속

Windows PowerShell에서 터미널 1~6 및 9를 각각 열고 접속한다.

```powershell
ssh pandora@172.27.58.43
```

## 3. Terminal 1 — LiDAR

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash

ros2 run ydlidar_ros2_driver ydlidar_ros2_driver_node --ros-args --params-file "$HOME/BR1_MPPI/config/X4_dtr_on.yaml"
```

정상 메시지: `[BR1] Starting motor before scan command`, `Lidar has started!`

## 4. Terminal 2 — UKF + CNN State Estimation / Dashboard

기존 V2 Dashboard와 `br1_state_io.py`, `br1_estimator.py`, `br1_wire_v4.py` 및 의존성이 필요하다. 기존 Dashboard와 이전 UKF 프로세스를 정상 종료하고 시리얼 포트 중복 점유가 없는지 확인한다.

```bash
pgrep -af 'br1_dashboard.py|ukf_cnn.run|ukf_mppi|ukf_cnn_state'
sudo fuser -v /dev/ttyACM0
```

최초 설치 후 모의 테스트 (실제 모터 미구동):

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -m ukf_cnn_state.run --demo --frames 400 --require-cnn
python -m unittest discover -s ukf_cnn_state/tests -v
```

측정 전용 모드 (우선 권장):

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u -m ukf_cnn_state.run --live --ros
```

WASD 제어 모드는 위 명령의 마지막 줄을 다음으로 대체한다 (동시 실행 금지).

```bash
python -u -m ukf_cnn_state.run --live --ros --drive
```

기존 Dashboard가 STM32 시리얼을 단독 소유하고 `/br1/pose`와 CSV를 제공한다. UKF/CNN에는 bounded queue 및 localhost UDP를 통해 원시 데이터를 전달한다. CSV tail은 사용하지 않는다. 기본 CNN 모델이 없으면 UKF_ONLY 진단 모드로 작동한다. 측정 전용 모드도 STM32 밸런싱을 해제하지 않는다.

<img width="1413" height="665" alt="image" src="https://github.com/user-attachments/assets/093941cd-ffb5-4cbb-8550-29d5a6d3c813" />

## 5. Terminal 3 — 기존 Pose Monitor (선택)

```bash
source /opt/ros/humble/setup.bash
ros2 topic hz /br1/pose
```

T3는 구독 및 확인용이며 Pose 발행은 T2가 담당한다.

## 6. Terminal 4 — Perception Fusion

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python -u br1_quality/run_perception_hold.py --live --pose-topic /br1/pose --no-free
```

LiDAR 및 Depth 수집, 자세 보정, Occupancy Grid, Depth HOLD, 동적 장애물 추적(최신 버전 필요). UKF/CNN 좌표 정합 검증 전에는 기존 `/br1/pose`를 유지한다.

## 7. Terminal 5 — Costmap

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python -u br1_quality/run_costmap.py
```


## 8. Terminal 6 — Costmap Dashboard

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate

python -u br1_quality/costmap_dashboard_hold.py

```
<img width="503" height="838" alt="image" src="https://github.com/user-attachments/assets/c3dfa93a-c4bb-42f2-8161-ad9b6f8ba598" />


## 9. Terminal 7 — SSH Port Forwarding

Windows PowerShell에서 실행한다. 기존 터널과 중복 실행하지 않는다.

```powershell
ssh -N -o ExitOnForwardFailure=yes `
-L 8765:127.0.0.1:8765 `
-L 8769:127.0.0.1:8769 `
pandora@172.27.58.43
```

| Dashboard | 접속 주소 |
|---|---|
| State Estimation / WASD | Terminal 2에 출력된 토큰 포함 전체 주소 |
| Costmap | http://127.0.0.1:8769/ |

### WASD 활성화

안전하게 로봇을 지지하고 B1으로 밸런싱 활성화 후 READY를 확인한다. `--drive`로 실행한 경우에만 브라우저에서 ARM을 누르고 주변 공간을 확보하여 짧게 WASD를 시험한다. Space/Esc는 이동 명령 정지이며 모터 토크 해제와 다르다.

## 10. 전체 시스템 구조 및 추가 터미널

### Terminal 8 — 실행하지 않음

기존 `ukf_cnn.run --follow`는 T2에 통합되었으므로 별도 실행하지 않는다. `ukf_mppi`도 실행하지 않는다.

### Terminal 9 — UKF/CNN Monitor

```bash
source /opt/ros/humble/setup.bash
ros2 topic echo /br1/pose_ukf_cnn std_msgs/msg/String --once --full-length
ros2 topic hz /br1/pose_ukf_cnn
```

두 명령은 순서대로 실행한다. 발행 목표 20Hz이며 실제 처리량에 따라 낮을 수 있다.

```mermaid
flowchart TD
    STM32[STM32 / IMU / Encoder / Torque] --> T2[Terminal 2: Dashboard + UKF/CNN]
    T2 --> Pose["/br1/pose"]
    Pose --> T3[Terminal 3: Pose Monitor]
    Pose --> T4[Terminal 4: Perception Fusion]
    T2 --> UKF["/br1/pose_ukf_cnn"]
    UKF --> T9[Terminal 9: UKF/CNN Monitor]
    T1[Terminal 1: LiDAR] --> T4
    Depth[Depth Camera] --> T4
    T4 --> T5[Terminal 5: Costmap]
    T5 --> T6[Terminal 6: Costmap Dashboard]
    T2 --> T7[Terminal 7: SSH Tunnel]
    T6 --> T7
    T7 --> Browser[Windows Browser: 8765 / 8769]
    UKF -. 검증 후 .-> MPPI[외부 MPPI: 별도 개발]
    T5 -. 검증 후 .-> MPPI
```

## 11. 오류 확인

### LiDAR 및 Pose 수신

```bash
source /opt/ros/humble/setup.bash
ros2 topic list
timeout 5s ros2 topic hz /scan
timeout 5s ros2 topic hz /br1/pose
timeout 5s ros2 topic hz /br1/pose_ukf_cnn
ros2 topic info /br1/pose_ukf_cnn --verbose
```

### CSV 갱신

```bash
cd ~/BR1_MPPI
CSV="$(ls -t runs/wasd_*.csv | head -n 1)"
watch -n 1 "wc -l '$CSV'; ls -lh '$CSV'"
```

CSV 크기가 증가하지 않으면 Terminal 2의 STM32 수신 상태부터 확인한다. CSV는 기록용이며 신규 UKF의 입력이 아니다. T2 재시작 시 최신 CSV 경로를 다시 선택한다.

UKF 출력의 `filter_segment`가 반복 증가하면 센서 유효성, 패킷 손실 및 `reason`을 확인한다. 짧은 누락은 제한된 예측 및 CNN history 초기화로 처리하며 장기 손실은 필터를 초기화한다. Publisher count는 1이어야 한다.

### STM32 연결

```bash
ls -l /dev/ttyACM*
sudo fuser -v /dev/ttyACM0
```

### Jetson 연산 부하

```bash
tegrastats --interval 1000
```

```bash
top -c
```

## 12. 종료 순서

로봇을 안전하게 정지시키고 지지한 상태에서 각 터미널을 Ctrl+C로 종료한다.

Terminal 9 → 6 → 5 → 4 → 3 → 2 → 1 → 7

Dashboard 종료만으로 STM32 밸런싱이나 모터 토크가 해제되지는 않으므로 별도로 확인한다.

## 13. 현재 개발 상태

- LiDAR 드라이버 수정 및 실제 작동 확인 완료
- WASD 및 상태 측정 기능 구현
- LiDAR 기울기에 따른 오차 보정
- Local / Global Costmap 구현
- 동적 장애물 추적 및 예측 기능 개발
- UKF/CNN 실시간 입력 연결 및 CSV tail 의존성 제거 구현
- CNN 학습 코드 포함, 실제 학습 가중치 미확보
- UKF/CNN 실기 연속 추정 및 좌표 정합 검증 필요
- MPPI 알고리즘 및 자동 모터 명령 송신 미포함
- 새로운 로봇에서 전체 시스템 재현성 검증 필요

현재 매뉴얼은 기존 Jetson 환경 기준이다. 새로운 로봇에서는 시리얼 포트, 센서 장착 위치, STM32 펌웨어, ODrive 설정 및 의존성 설치를 추가로 확인해야 한다. 최신 코드 설치 여부 및 전체 시스템의 실물 연속 작동은 아직 검증되지 않았다.



## 14. CNN 학습 및 적용 (최초 1회)

기본 모델 경로는 `models/br1_nonlinear_cnn.npz`이다. 모델이 없으면 UKF_ONLY로 실행된다. 팀의 기존 affine residual CNN과 이번 nonlinear residual CNN은 학습 기준과 입력 context가 다르므로 기존 checkpoint를 그대로 사용하지 않는다.

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
mkdir -p models
python -m ukf_cnn_state.train --csv datasets/cnn_randomized_train_v001.csv --output models/br1_nonlinear_cnn.npz
```

위 CSV는 실제 확보한 labeled simulation truth 데이터 경로로 변경한다. episode/control_step/time_s/is_fallen, 6개 state_*_true, 8개 IMU/encoder 채널, actuator_torque_sum_nm이 필요하다. 정답 상태가 없는 WASD CSV는 학습 정답으로 사용하지 않는다. 학습 데이터와 모델은 패키지에 포함되지 않는다.

학습 후 T2를 종료하고 기존 환경을 유지한 채 다음으로 실행한다.

```bash
python -u -m ukf_cnn_state.run --live --ros --cnn models/br1_nonlinear_cnn.npz --require-cnn
```

수동 WASD가 필요하면 `--drive`를 추가한다. `--require-cnn`은 CNN 미적용 시 연구용 `mppi_state`를 null로 출력한다.

## 15. 외부 MPPI 연동 인터페이스

| 출력 | 경로 / 형식 |
|---|---|
| 기존 Pose | `/br1/pose` |
| 통합 상태 | `/br1/pose_ukf_cnn` (`std_msgs/msg/String`, JSON) |
| 최신 상태 파일 | `runs/ukf_cnn_state_latest.json` |
| Occupancy Grid | `runs/perception_stage4.npz` |
| Costmap | `runs/perception_costmap.npz` |

`mppi_state`는 연구용 `[x(m), y(m), yaw(rad), v(m/s), yaw_rate(rad/s)]` 또는 null이다. `longitudinal_state`는 6차원 UKF 상태이며 `longitudinal_covariance`는 6×6 공분산이다.

| 필드 | 확인 기준 |
|---|---|
| candidate_valid / estimate_valid | 수치 후보 존재 여부 |
| ready_for_analysis | 연구용 출력 준비 여부 |
| estimator_mode / cnn_applied / checkpoint_loaded | UKF_CNN 및 실제 CNN 적용 확인 |
| filter_segment / frame_epoch / session_id | 초기화 및 좌표계 변경 식별 |
| stamp_ns / age_ns | host 수신 기준 시간 및 freshness |
| valid / control_ready / pose_transform_valid / map_alignment_verified | 실기 검증 전 false 유지 |

소비자는 150ms freshness, session/epoch/segment 변경, replay/test_weights 및 null 상태를 확인한다. 기존 wheel 기반 지도와 UKF/CNN의 x/y는 다를 수 있다. 실기 보정, 독립 기준 위치·속도, 센서 및 토크 부호, 좌표계·시간 정합 검증 전에는 실제 제어에 사용하지 않는다.

패키지 검증 범위: 단위 테스트 7종 통과, 합성 400프레임에서 UKF 후보 399회 및 CNN 보정 368회. 실제 Jetson ROS2 통합 실행 및 학습 모델 정확도는 아직 검증 전이다. 상세 내용은 `BR1/ukf_cnn_state/README.md` 참조.
