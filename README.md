# BR1 실행 매뉴얼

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
ros2 run ydlidar_ros2_driver ydlidar_ros2_driver_node \
--ros-args --params-file "$HOME/BR1_MPPI/config/X4_dtr_on.yaml"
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
python3 -u scripts/br1_dashboard.py --drive
```

수정된 Dashboard 기준으로 Depth Camera는 사용하지 않는다. IMU, Encoder, Odometry 및 STM32 상태를 CSV에 기록한다. 측정 전용 모드는 STM32 밸런싱을 해제하지 않는다.

<img width="1413" height="665" alt="image" src="https://github.com/user-attachments/assets/093941cd-ffb5-4cbb-8550-29d5a6d3c813" />

## 5. Terminal 3 — Pose Publisher

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
CSV="$(ls -t runs/wasd_*.csv | head -n 1)"
echo "$CSV"
python -u perception/csv_pose_adapter.py --csv "$CSV" --hz 100 | python -u perception/pose_publisher.py
```

Terminal 2 재시작 시 Terminal 3도 재시작한다. CSV 경로가 Terminal 2 출력과 일치하는지 확인한다.




## 6. Terminal 4 — Perception Fusion

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
python -u br1_quality/run_perception_hold.py \
--live --pose-topic /br1/pose
```

LiDAR 및 Depth 수집, 자세 보정, Occupancy Grid, Depth HOLD, 동적 장애물 추적(최신 버전 필요).

## 7. Terminal 5 — Costmap

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u br1_quality/run_costmap.py
```

동적 장애물 예측 기능은 최신 인터페이스 버전에서만 지원한다. 기본 명령 대신 다음 명령을 실행한다.

```bash
python -u br1_quality/run_costmap.py --predict
```

## 8. Terminal 6 — Costmap Dashboard

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u br1_quality/costmap_dashboard_hold.py
```
<img width="1414" height="888" alt="image" src="https://github.com/user-attachments/assets/e6406cb2-f455-4117-b379-0dcb4b7dca15" />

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
- 모터 제어 프로그램에서 Depth Camera 코드 분리
- Local / Global Costmap 구현
- 동적 장애물 추적 및 예측 기능 개발
- CSV 갱신 중단 문제 해결 필요
- Perception 및 Costmap 연속 작동 안정성 검증 필요
- 새로운 로봇에서 전체 시스템 재현성 검증 필요

현재 매뉴얼은 기존 Jetson 환경 기준이다. 새로운 로봇에서는 시리얼 포트, 센서 장착 위치, STM32 펌웨어, ODrive 설정 및 의존성 설치를 추가로 확인해야 한다. 최신 코드 설치 여부 및 전체 시스템의 실물 연속 작동은 아직 검증되지 않았다.


