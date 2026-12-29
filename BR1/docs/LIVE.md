# 실물 장비 실행 참고

기존 Pandora 장비에서 ROS 2 Humble, X4용 수정 SDK, RealSense 바인딩 및 .venv_perception이 준비된 경우에만 적용한다. 이 Windows 통합본은 Jetson을 변경하지 않는다. Jetson의 기존 프로그램과 차이를 비교하고 시험용 폴더에서 검증한다. 아래 명령은 해당 버전이 ~/BR1_MPPI에 준비된 경우다.

## 1. 연결

차체를 지지하고 주행을 잠근다. 손상된 배터리는 사용하지 않는다. 정상 전원 절차와 모터 비상 정지 수단을 확인한다. Windows에서 JETSON_HOST를 접속할 주소로 바꾼다. 첫 터미널에만 포워딩을 지정한다.

```powershell
ssh -o ExitOnForwardFailure=yes -L 8765:127.0.0.1:8765 -L 8769:127.0.0.1:8769 pandora@JETSON_HOST
```

나머지는 각각 새 PowerShell에서 `ssh pandora@JETSON_HOST`로 접속한다. 각 SSH에서 아래를 먼저 실행한다.

```bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
```

## 2. 터미널별 실행

**T1 · LiDAR**

```bash
ls -l /dev/serial/by-id/
ros2 run ydlidar_ros2_driver ydlidar_ros2_driver_node --ros-args --params-file "$HOME/BR1_MPPI/config/X4_dtr_on.yaml"
```

**T2 · 상태 기록**. STM32를 읽는 프로세스는 하나만 사용한다. 카메라는 T4에서 연다.

```bash
python3 scripts/br1_dashboard.py --no-camera
```

출력된 8765 인증 주소를 토큰까지 복사해 Windows 브라우저에서 연다. CSV 경로를 메모한다. 수동 주행 시험은 [조작 절차](OPERATION.md)를 확인하고 T2 명령을 `python3 scripts/br1_dashboard.py --drive --no-camera`로 교체한다. 두 프로그램을 함께 실행하지 않는다. T2를 재시작하면 T3도 새 로그에 맞춰 재시작한다. 대기 상태에서는 위치가 유효하지 않을 수 있다. 유효성 검사를 해제하지 않는다.

**T3 · 위치와 자세 발행**. 아래 CSV가 실제 T2 출력과 같은지 확인한다.

```bash
source .venv_perception/bin/activate
CSV="$(ls -t runs/wasd_*.csv | head -n 1)"
echo "$CSV"
python -u perception/csv_pose_adapter.py --csv "$CSV" --hz 100 | python -u perception/pose_publisher.py
```

**T4 · 센서 융합**. /scan이 갱신되고 /br1/pose가 유효한지 먼저 확인한다.

```bash
source .venv_perception/bin/activate
timeout 6s ros2 topic hz /scan
timeout 5s ros2 topic echo /br1/pose --once --full-length
python -u perception/run_perception.py --live --pose-topic /br1/pose --output runs/perception_stage4.npz
```

**T5 · 코스트맵**

```bash
source .venv_perception/bin/activate
python -u perception/run_costmap.py
```

**T6 · 통합본의 누적 지도 서버**. global_mapping.py와 maps.html이 같은 폴더에 있어야 한다.

```bash
source .venv_perception/bin/activate
python -u perception/costmap_dashboard.py
```

Windows에서 http://127.0.0.1:8769/ 로 접속한다. 지도가 멈추면 이동을 정지하고 두 파일의 갱신 시각을 비교한다.

```bash
stat -c '%y %n' runs/perception_stage4.npz runs/perception_costmap.npz
```

둘 다 멈추면 T1~T4의 데이터와 CSV 경로를 확인한다. 두 번째만 멈추면 T5의 STALE INPUT 또는 WAIT 출력을 확인한다. 300 ms는 현재 진단용 제한이다. 두 파일 모두 시간과 sequence가 변하면 T6 및 SSH 터널을 확인한다. 로봇을 지지한 뒤 팀의 확인된 정지 절차로 밸런싱과 토크를 해제한다. 이후 T6부터 역순으로 Ctrl+C를 누른다. SSH 종료만으로 모터는 정지하지 않는다.
