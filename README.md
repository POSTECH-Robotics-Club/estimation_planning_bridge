[README (1).md](https://github.com/user-attachments/files/36990611/README.1.md)
# BR1 실행 방법

## 1. 로봇 상태만 확인

Windows PowerShell에서 Jetson에 접속한다.

```powershell
ssh pandora@172.27.58.43
```

Jetson에서 상태를 실시간으로 확인한다. 종료하려면 `Ctrl+C`를 누른다.

```bash
cd ~/BR1_MPPI
python3 scripts/br1_diag.py --serial /dev/ttyACM0 --duration 0
```

## 2. 코스트맵 생성 및 표시

1번 진단 프로그램을 종료한 뒤 터미널 6개를 순서대로 실행한다. 각 터미널은 실행 상태로 둔다.

### 터미널 1 — LiDAR

Windows PowerShell에서 접속한다.

```powershell
ssh -o ExitOnForwardFailure=yes -L 8769:127.0.0.1:8769 pandora@172.27.58.43
```

Jetson에서 실행한다.

```bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
ros2 run ydlidar_ros2_driver ydlidar_ros2_driver_node \
  --ros-args --params-file "$HOME/BR1_MPPI/config/X4_dtr_on.yaml"
```

### 터미널 2~6 공통 접속

각각 새 Windows PowerShell을 열고 접속한다.

```powershell
ssh pandora@172.27.58.43
```

### 터미널 2 — 로봇 상태 기록

```bash
cd ~/BR1_MPPI
python3 scripts/br1_dashboard.py --no-camera
```

<img width="1413" height="665" alt="image" src="https://github.com/user-attachments/assets/093941cd-ffb5-4cbb-8550-29d5a6d3c813" />


### 터미널 3 — 위치 및 자세 발행

출력된 CSV 경로가 터미널 2의 경로와 같은지 확인한다.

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

### 터미널 4 — LiDAR 및 뎁스 융합

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
timeout 6s ros2 topic hz /scan
timeout 5s ros2 topic echo /br1/pose --once --full-length
```

`/scan` 수신 주파수가 표시되고 `/br1/pose`의 `valid`가 `true`이면 같은 터미널에서 실행한다.

```bash
python -u perception/run_perception_hold.py --live \
  --pose-topic /br1/pose --output runs/perception_stage4.npz
```

### 터미널 5 — 코스트맵 생성

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u perception/run_costmap.py
```

### 터미널 6 — 로컬 코스트맵 및 글로벌 지도 표시

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u perception/br1_hold_view.py --input runs/perception_costmap.npz
```
<img width="1414" height="888" alt="image" src="https://github.com/user-attachments/assets/e6406cb2-f455-4117-b379-0dcb4b7dca15" />


Windows 브라우저에서 [http://127.0.0.1:8769/](http://127.0.0.1:8769/)를 연다.

