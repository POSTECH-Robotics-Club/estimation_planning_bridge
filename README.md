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

### 0-2. Windows에서 소스코드 업로드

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
```

`Jetson_Source`는 소스코드 백업이므로 Python 가상환경 및 빌드 결과물은 포함되지 않을 수 있다. 새로운 Jetson에서는 ROS2 Humble, Python 의존성, RealSense SDK 및 수정된 YDLIDAR SDK/ROS2 드라이버의 설치·재빌드가 필요하다. 기존 빌드가 있더라도 최신 SDK 수정 사항이 반영되었는지 확인한다. STM32 BR25 v4 통신 및 WASD 프로토콜, 시리얼 포트와 센서 장착 파라미터의 호환성을 확인한 후 아래 실행 절차를 진행한다. 최초 T2 실행은 측정 전용 모드로 검증한다.

---

## 1. 실행 환경

- Jetson Orin NX / Ubuntu / ROS2 Humble
- STM32 / ODrive S1 / YDLiDAR X4 / Intel RealSense D435i
- Jetson: `~/BR1_MPPI`
- Windows: `C:\estimation_planning_bridge`

## 2. Jetson 접속

Windows PowerShell에서 터미널 1~6을 각각 열고 접속한다.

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

## 4. Terminal 2 — State Estimation / Dashboard

측정 전용 모드 (우선 권장):

```bash
cd ~/BR1_MPPI
python3 -u scripts/br1_dashboard.py
```

WASD 제어 모드 (택일):

```bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash

python3 -u scripts/br1_dashboard.py --drive

```

수정된 Dashboard 기준으로 Depth Camera는 사용하지 않는다. IMU, Encoder, Odometry 및 STM32 상태를 CSV에 기록한다. 측정 전용 모드는 STM32 밸런싱을 해제하지 않는다.

<img width="1413" height="665" alt="image" src="https://github.com/user-attachments/assets/093941cd-ffb5-4cbb-8550-29d5a6d3c813" />

## 5. Terminal 3 — Pose Publisher

```bash
source /opt/ros/humble/setup.bash

ros2 topic hz /br1/pose
```

Terminal 2 재시작 시 Terminal 3도 재시작한다. CSV 경로가 Terminal 2 출력과 일치하는지 확인한다.




## 6. Terminal 4 — Perception Fusion

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python -u br1_quality/run_perception_hold.py --live --pose-topic /br1/pose --no-free
```

LiDAR 및 Depth 수집, 자세 보정, Occupancy Grid, Depth HOLD, 동적 장애물 추적(최신 버전 필요).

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

## 10. 전체 시스템 구조

```mermaid
flowchart TD
    STM32[STM32 / IMU / Encoder] --> T2[Terminal 2: State Estimation / CSV]
    T2 --> T3[Terminal 3: Pose Publisher]
    T3 --> T4[Terminal 4: Perception Fusion]
    T1[Terminal 1: LiDAR] --> T4
    Depth[Depth Camera] --> T4
    T4 --> T5[Terminal 5: Costmap]
    T5 --> T6[Terminal 6: Costmap Dashboard]
    T6 --> Browser[Windows Browser: 8769]
```

## 11. 오류 확인

### LiDAR 및 Pose 수신

```bash
source /opt/ros/humble/setup.bash
ros2 topic list
timeout 5s ros2 topic hz /scan
timeout 5s ros2 topic hz /br1/pose
```

### CSV 갱신

```bash
cd ~/BR1_MPPI
CSV="$(ls -t runs/wasd_*.csv | head -n 1)"
watch -n 1 "wc -l '$CSV'; ls -lh '$CSV'"
```

CSV 크기가 증가하지 않으면 Terminal 2의 STM32 수신 상태부터 확인한다.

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

Terminal 6 → 5 → 4 → 3 → 2 → 1 → 7

Dashboard 종료만으로 STM32 밸런싱이나 모터 토크가 해제되지는 않으므로 별도로 확인한다.

## 13. 현재 개발 상태

- LiDAR 드라이버 수정 및 실제 작동 확인 완료
- WASD 및 상태 측정 기능 구현
- LiDAR 기울기에 따른 오차 보정
- Local / Global Costmap 구현
- 동적 장애물 추적 및 예측 기능 개발
- CSV 갱신 중단 문제 해결 필요
- 새로운 로봇에서 전체 시스템 재현성 검증 필요

현재 매뉴얼은 기존 Jetson 환경 기준이다. 새로운 로봇에서는 시리얼 포트, 센서 장착 위치, STM32 펌웨어, ODrive 설정 및 의존성 설치를 추가로 확인해야 한다. 최신 코드 설치 여부 및 전체 시스템의 실물 연속 작동은 아직 검증되지 않았다.


