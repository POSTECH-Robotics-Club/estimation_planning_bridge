# BR1 상태 추정 프로그램 V2

## 1. 목적

기존 STM32 밸런싱 펌웨어와 ODrive를 그대로 사용하며 Jetson의 상태 측정, WASD 및 MPPI/Perception 상태 전달 프로그램을 대체한다. 이 프로그램은 Depth 카메라나 LiDAR를 직접 열지 않는다. Perception 모듈이 카메라 및 LiDAR를 별도로 사용해도 된다.

## 2. 설치 (기존 파일 백업 후 교체)

기존 로봇을 정지시키고 안전하게 지지한 후 이전 Dashboard와 CSV pose adapter/publisher, STM32를 읽는 진단/수집 프로그램을 종료한다. **STM32 펌웨어를 변경하거나 플래시하지 않는다.** 밸런싱 종료 여부는 별도로 확인한다.

### Windows 개발 폴더

PowerShell에서 ZIP을 푼다. 아래 명령은 Python 없이 소스 및 문서만 복사한다. 기존 파일은 사용자 홈에 별도 백업한다.

~~~powershell
$zip = "$HOME\Downloads\BR1_STATE_ESTIMATION_V2.zip"
$stage = "$HOME\Downloads\BR1_STATE_ESTIMATION_V2"
Expand-Archive -LiteralPath $zip -DestinationPath $stage -Force
$src = Join-Path $stage "BR1"
$target = "C:\estimation_planning_bridge\BR1"
$backup = Join-Path $HOME ("BR1_state_backup_" + (Get-Date -Format yyyyMMdd_HHmmss))
New-Item -ItemType Directory -Force "$target\scripts","$target\docs","$backup\scripts","$backup\docs" | Out-Null
Get-ChildItem "$src\scripts" -File | ForEach-Object {
    $dst = Join-Path "$target\scripts" $_.Name
    if ($_.Name -ne "mppi_client.py" -or -not (Test-Path $dst)) {
        if (Test-Path $dst) { Copy-Item $dst "$backup\scripts\" }
        Copy-Item $_.FullName $dst -Force
    }
}
if (Test-Path "$target\docs\STATE_ESTIMATION_V2.md") {
    Copy-Item "$target\docs\STATE_ESTIMATION_V2.md" "$backup\docs\"
}
if (Test-Path "$target\requirements-state-v2.txt") {
    Copy-Item "$target\requirements-state-v2.txt" "$backup\"
}
Copy-Item "$src\docs\STATE_ESTIMATION_V2.md" "$target\docs\" -Force
Copy-Item "$src\requirements-state-v2.txt" "$target\" -Force
Get-ChildItem "$target\scripts\br1_*"
~~~

### Jetson에 전송 (Windows PowerShell)

~~~powershell
scp "$HOME\Downloads\BR1_STATE_ESTIMATION_V2.zip" pandora@172.27.58.43:~/
ssh pandora@172.27.58.43
~~~

Jetson에서:

~~~bash
mkdir -p ~/BR1_STATE_ESTIMATION_V2
python3 -m zipfile -e ~/BR1_STATE_ESTIMATION_V2.zip ~/BR1_STATE_ESTIMATION_V2
cd ~/BR1_STATE_ESTIMATION_V2
python3 install_state_v2.py --target ~/BR1_MPPI
python3 install_state_v2.py --target ~/BR1_MPPI --apply
cd ~/BR1_MPPI
python3 -m unittest discover -s scripts -p test_br1_estimator.py -v
~~~

기존 로그, 설정, LiDAR 드라이버, Perception 및 펌웨어 소스는 건드리지 않는다. 사용 전 테스트 결과를 확인한다.

## 3. Jetson 실행

ROS2 Humble 및 Python 3.10 기반 기존 환경을 사용한다.

~~~bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
python3 -c "import serial, rclpy; from std_msgs.msg import String; print('READY')"
sudo fuser -v /dev/ttyACM0
~~~

pyserial이 없는 경우에만 sudo apt install python3-serial 또는 기존 Python 환경에 pyserial을 설치한다. ROS Python 패키지는 pip로 설치하지 않는다. fuser에 다른 프로세스가 나오면 해당 프로그램을 안전하게 종료하고 다시 확인한다. 기존 CSV pose adapter/publisher도 종료하여 ROS 토픽 중복 발행을 막는다.

### 터미널 2 — 상태 측정 + ROS2 자세 발행

~~~bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
python3 -u scripts/br1_dashboard.py
~~~

기본 모드는 읽기 전용이며 모터 명령을 전송하지 않는다. STM32가 활성 밸런싱 상태에 들어가야 주행용 odom/pose가 유효해진다. 대기 상태에서도 IMU/Encoder/ODrive 등 원시값은 확인 가능하다.

### WASD까지 사용 (위 프로그램을 먼저 종료하고 택일)

~~~bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
python3 -u scripts/br1_dashboard.py --drive
~~~

기존 펌웨어의 키 프레임, 속도 설정 및 안전 조건을 유지한다. 브라우저에서 명시적으로 연속 주행을 허용한 후 W/A/S/D 입력. Space/Esc로 정지 및 잠금. 연결/명령 만료, 비정상 텔레메트리, ODrive 오류 등의 조건에서 안전 정지한다. 이 동작은 STM32에 0 방향 명령을 보내는 것이며 모터 토크 해제나 물리적 비상 정지를 보장하지 않는다.

### 텍스트만 보기 (Dashboard 대신 실행)

~~~bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
python3 -u scripts/br1_text.py --interval 0.5
~~~

Dashboard가 이미 실행 중일 때는 별도의 터미널에서 python3 scripts/br1_text.py --dashboard (UDP 15001을 해당 텍스트 모니터가 단독 사용). ROS 없이 원시 상태 테스트만 하려면 python3 scripts/br1_text.py --no-ros. 로그를 남기지 않으려면 주 실행 명령에 --no-log 추가. 로그량을 줄이려면 --log-hz 50 추가.

### Windows 브라우저

별도 PowerShell에서 한 번만 터널을 연다.

~~~powershell
ssh -N -o ExitOnForwardFailure=yes -L 8765:127.0.0.1:8765 -L 8769:127.0.0.1:8769 pandora@172.27.58.43
~~~

Dashboard는 터미널 2에 표시된 전체 URL(토큰 포함)을 연다. Costmap은 http://127.0.0.1:8769/.

## 4. 기존 매핑 실행 순서

기존 LiDAR 및 Perception 프로그램 설치 상태는 그대로 전제한다.

**터미널 1 — LiDAR**

~~~bash
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
ros2 run ydlidar_ros2_driver ydlidar_ros2_driver_node \
--ros-args --params-file "$HOME/BR1_MPPI/config/X4_dtr_on.yaml"
~~~

**터미널 2 — 위의 새 상태 추정 프로그램** (측정 또는 WASD 중 하나)

**기존 터미널 3 — 실행하지 않음.** CSV pose adapter 및 pose_publisher는 더 이상 필요하지 않다.

선택: 새 터미널 3에서 ROS 메시지를 검사한다.

~~~bash
source /opt/ros/humble/setup.bash
ros2 topic info /br1/pose -v --no-daemon
timeout 5s ros2 topic echo /br1/pose std_msgs/msg/String --once
timeout 8s ros2 topic hz /br1/pose
~~~

publisher는 1개여야 한다. 정상 상태에서 valid: true, frame_id: odom, finite x/y/yaw/roll/pitch, 증가하는 sequence와 약 100 Hz를 확인한다. 이 주파수는 목표값이며 하드웨어에서 다시 검증해야 한다. ROS2 CLI daemon 오류가 발생하는 경우 ros2 daemon stop; ros2 daemon start 후 확인한다. 이 CLI daemon은 새 프로그램의 발행 경로에 필요하지 않다.

**터미널 4 — 기존 Perception**

~~~bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
python -u br1_quality/run_perception_hold.py --live --pose-topic /br1/pose
~~~

**터미널 5 — 기존 Costmap**

~~~bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u br1_quality/run_costmap.py
~~~

**터미널 6 — 기존 Costmap Dashboard**

~~~bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u br1_quality/costmap_dashboard_hold.py
~~~

위 4~6번은 기존 파일을 그대로 사용한다. 새 상태 추정기는 카메라를 사용하지 않지만 기존 융합기는 자체적으로 카메라를 사용하는 코드이다. 카메라가 연결되지 않은 환경에서 융합기의 LiDAR-only 동작 여부는 설치된 버전에 따라 별도 검증한다.

## 5. 출력과 알고리즘

| 항목 | 출력 |
|---|---|
| STM32 raw | BR25 v4 CRC16 검증, 921600 baud, 약 200 Hz 원시 프레임 (기존 팀 규격) |
| x, y, yaw | 엔코더 기반 상대 위치 및 방향, odom, m/rad |
| v, omega | MCU 프레임 시간으로 계산한 m/s 및 rad/s |
| pitch | STM32 corrected_pitch_deg를 rad로 변환 |
| roll | 가속도 중력방향 저역통과 추정, rad. 정상 중력 크기 밖에서 최대 250 ms 기존 추정 유지, 이후 자세 무효 |
| raw IMU/encoder/motor | Dashboard 상세 표, 텍스트 JSON, CSV, UDP sensors |
| ROS | /br1/pose (std_msgs/msg/String, JSON), 최대 약 100 Hz |
| MPPI monitor | localhost UDP 15001, 기존 [x,y,yaw,v,omega] 순서. 명령 수신/자동 구동 없음 |
| CSV | runs/wasd_*.csv, 기본 수신한 원시 프레임 기록, 64 MiB마다 별도 파일 생성, 자동 삭제 없음 |

팀 코드의 바퀴 반경 0.05855 m, yaw gain 1.0134, q_w 및 psi 부호 규칙을 적용한다. midpoint 적분을 사용하며, 위치는 GPS/SLAM/절대 위치가 아니다. roll 추정은 기존 CSV 어댑터의 부호를 유지한 중력기반 근사로, 실제 동적 가속 및 축 보정은 실물 검증이 필요하다. pitch는 STM32 보정값을 그대로 활용한다. --roll-zero-deg는 측정한 영점이 있을 때만 변경한다.

ROS stamp_ns는 MCU 간격/호스트 수신 시각을 이용한 근사 시각이며 하드웨어 시간동기화가 아니다. clock_synchronized=false, diagnostic_only=true로 구분한다. UDP는 기존 MCU 시간 규약을 사용하고 host_stamp_ns도 제공한다. ROS valid는 자세(odom+roll) 유효성을 뜻하며 UDP valid는 odom 유효성, pose_transform_valid는 자세 변환 유효성이다. 모든 상태가 안전하게 자율주행에 사용 가능하다는 의미는 아니다. control_ready=false 고정이며 MPPI가 보내는 명령은 이 프로그램에서 받지 않는다.

프레임 이상, 센서 무효, 긴 수신 단절, MCU 재시작 또는 시간 불연속 시 odom을 리셋하고 새로운 frame_epoch를 사용한다. 이전 위치/지도를 임의로 이어붙이지 않는다. 단순 중복 패킷은 새 관측으로 처리하지 않는다. 실제 바퀴 미끄러짐/지면 변동으로 누적 오차가 커질 수 있다.

## 6. 점검 및 PC 테스트

~~~bash
python3 -m unittest discover -s scripts -p test_br1_estimator.py -v
python3 scripts/br1_dashboard.py --demo --duration 10
~~~

Windows에서는 설치된 Python 실행 경로로 위 명령의 python3를 바꾼다. 데모는 실제 장치, ROS, UDP, 모터를 사용하지 않는다.

실물 확인:
- [ ] 모터 명령 없이 ctrl=3, state_valid=1, ODrive=8, IMU/encoder fresh 확인
- [ ] /br1/pose 한 publisher, 약 100 Hz, 시간 지연 및 sequence 확인
- [ ] 정지/직진/회전 시 좌표 부호, 1 m 실측 거리/90° 실측회전 오차, roll/pitch 방향 확인
- [ ] UART 단절 시 valid=false, 복구 후 epoch 변경 확인
- [ ] 터미널 4/5의 파일 갱신 및 맵 방향 확인
- [ ] 읽기 전용 확인 후에만 WASD 주행 시험. 주변 정리, 물리적 정지 수단 준비, 옆에서 감독자 대기
- [ ] 주행과 융합 동시 실행 시 장시간 성능 확인

신규 상태 추정 및 데이터 경로는 로컬 모의 패킷 기반으로 검증하였다. ROS2 Humble 실기, 모터 및 실물 센서 오차는 아직 확인하지 않았다. 기존 Perception의 동적 추적, 센서 동기화, 지면/낮은 장애물 인식은 이 업데이트의 범위가 아니다.
