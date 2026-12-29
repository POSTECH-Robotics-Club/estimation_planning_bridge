# BR1 LiDAR 기울기 보정 및 장애물 코스트맵

기존 BR1 밸런싱/WASD/상태 측정 코드와 독립적인 읽기 전용 모듈이다.
X4가 연결되지 않아도 가상 장애물 또는 팀 실측 기록으로 알고리즘을 실행하고,
Jetson에서 ROS2 `/scan`이 정상 수신되면 동일한 처리 함수에 실시간 스캔을 넣는다.
STM32에 연결하거나 모터 명령을 전송하지 않는다. 기존 대시보드의 CSV를 읽는다.

## 1. Windows에서 바로 실행 (로봇 불필요)

압축을 풀고 VS Code에서 `BR1_LIDAR_MAPPING` 폴더를 연다. PowerShell에서:

```powershell
python -m pip install -r requirements.txt
python br1_mapping.py demo
```

Python이 인식되지 않으면 Python 3.10~3.12 환경을 먼저 선택한다.
기존 uv 사용자는 `uv run --with numpy --with scipy br1_mapping.py demo`도 가능하다.
브라우저에서 http://127.0.0.1:8766 을 열면 된다.

- 가상 장애물에 대한 거리 측정값을 생성한다. 자세도 주기적으로 변한다.
- 가상 장애물 배치는 고정 시드이며, 다른 배치는 `python br1_mapping.py demo --seed 42`로 생성.
- 보정 전 XY, 보정 후 XY, 점유 격자, 인플레이션 오버레이가 동시에 표시된다.
- Ctrl+C로 종료한다. 로봇은 움직이지 않는다.

## 2. 기존 팀 데이터로 재생

`team_data.zip`을 압축 해제하지 않은 상태로 이 프로그램 폴더에 복사한다.
이 데이터는 이전 팀원의 실제 X4 스캔 및 STM32 IMU 기록이다.

```powershell
python br1_mapping.py replay team_data.zip
```

재생은 기록 마지막까지 진행한 후 처음부터 반복한다. 다른 경로도 사용할 수 있다.
GUI 없이 전체 기록을 검증하는 명령:

```powershell
python br1_mapping.py replay team_data.zip --headless
python br1_mapping.py replay team_data.zip --headless --frames 150 --output runs/replay_150.npz
python -m unittest -v test_mapping
```

실제 기록에는 보정된 피치 값이 없으므로 가속도계와 자이로 상보필터로 추정한다.
ROS 스캔 헤더 시간과 STM32의 호스트 수신 wall time을 근사적으로 일치시킨다.
로그에는 전 구간의 검증된 x/y/yaw가 없다. 주행 중 스캔의 평행이동·요각 deskew 및 정밀
시간 동기화는 완료되지 않았으므로 결과는 진단용 순간 지도이다.
검증 결과: 전체 452개 중 428개 지도 생성, 마지막 24개는 IMU 유효성/시간 구간 조건
미충족으로 제외. 무효 프레임도 숨기지 않고 출력한다. 따라서 전체 headless 재생의 마지막
NPZ가 무효인 것은 정상이다. 위 150프레임 명령은 유효한 결과 파일을 얻는 예다.

## 3. Jetson으로 옮기기

Windows PowerShell (통합본 업데이트 완료 후). 먼저 기존 Jetson 지도 폴더를 백업한 뒤 복사한다:

```powershell
scp -r C:\BR1\BR1_LIDAR_MAPPING pandora@JETSON_HOST:~/BR1_MPPI/
ssh pandora@JETSON_HOST
```

Jetson 터미널:

```bash
cd ~/BR1_MPPI
cd ~/BR1_MPPI/BR1_LIDAR_MAPPING
python3 -c "import numpy, scipy; print('OK')"
```

누락된 경우 Ubuntu/ROS2 시스템 Python 기준으로
`sudo apt install python3-numpy python3-scipy` 설치.
우선 `python3 br1_mapping.py demo`로 로봇과 무관하게 동작을 확인한다.
Windows의 별도 PowerShell에서 SSH 터널:

```powershell
ssh -N -L 8766:127.0.0.1:8766 pandora@JETSON_HOST
```

이 터미널은 켜둔 상태로 Windows 브라우저에서 http://127.0.0.1:8766 열기.
Jetson IP가 바뀌면 현재 IP로 대체한다. 이 서비스는 localhost에만 바인딩한다.

## 4. LiDAR 복구 뒤 실측으로 전환 (현재는 시행하지 않아도 됨)

실제 센서 노드가 동작하고 /scan에 수신 메시지가 있는 상태가 선행되어야 한다.
밸런싱 로봇은 안전하게 지지하고 우선 정지 상태에서 측정한다.

**터미널 A — 기존 상태 수집 프로그램.** 이미 실행 중이면 그대로 유지.
예를 들어 기존 프로젝트에 br1_dashboard.py가 있다면:

```bash
cd ~/BR1_MPPI
python3 scripts/br1_dashboard.py
```

`--drive` 없이 실행. 출력된 CSV 경로를 복사한다.
동일 STM32 포트에 두 개의 프로그램을 동시에 실행하지 않는다.

**터미널 B — 기존 LiDAR 드라이버.** 팀원의 정상 설정이 확정된 뒤 실행.

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install_br1/local_setup.bash # 수정된 드라이버 설치가 존재할 때; 실제 성공 경로 확인
ros2 topic hz /scan
```

측정이 확인되면 Ctrl+C는 위 hz 조회만 중단한다. 드라이버는 유지한다.

**터미널 C — 기울기 보정 + 코스트맵**

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install_br1/local_setup.bash # 수정된 드라이버 설치가 존재할 때; 실제 성공 경로 확인
cd ~/BR1_MPPI/BR1_LIDAR_MAPPING
CSV="$(ls -t ~/BR1_MPPI/runs/wasd_*.csv | head -n 1)"
echo "$CSV"
python3 br1_mapping.py live --dashboard-csv "$CSV"
```

CSV 경로가 빈 값이면 터미널 A의 CSV 경로를 직접 지정한다. 기존 대시보드 CSV의
`host_time_s, corrected_pitch_deg, imu_data_valid, ax_g, ay_g, az_g, gx_dps, gy_dps` 열을 사용한다.
다른 로그를 사용한다면 동일 열과 Unix 초 단위 timestamp가 필요하다.
CSV가 새 파일로 전환되거나 기존 상태 프로그램이 재시작하면 지도 프로그램도 재시작한다.
ROS2 LaserScan의 `header.stamp`, `angle_min`, `angle_increment`, `time_increment`, `ranges`를 사용한다.
ROS 환경과 센서가 정상이어야 하며 CSV 수신 시각-ROS acquisition 시각의 동기화는 근사값이다.
IMU 보간 범위 부족, 오래된 스캔, 무효 attitude 등에서는 맵을 무효로 표시한다.
스캔이 0.5초 이상 오지 않으면 마지막 결과를 지우고 미확인 상태를 표시한다.
추가적인 150 Hz 제어 차단 조건은 넣지 않았다. 이 코드의 무효 판정은 지도 데이터에만 적용되며
기존 모터/밸런싱 프로그램의 정지 조건은 변경하지 않는다.

IMU 수신 전 LiDAR 단독 테스트는 실제 각도가 0°로 고정되어 있는 정지 상태에서만
`python3 br1_mapping.py live --fixed-attitude 0 0`으로 수행할 수 있다.
이 모드는 실제 기울기를 측정하지 않으며 주행 사용 금지.

## 5. 보정 원리와 설정

좌표계: +X 정면, +Y 왼쪽, +Z 위. 팀원의 obstacle_fusion.py의 CAD 추정치 사용.
LiDAR 0° 방향과 설치 위치는 실측 교정이 필요하다.

1. 스캔 polar (r, theta) → LiDAR 좌표 `[r*cos(theta), r*sin(theta), 0]`.
2. LiDAR yaw와 방향을 반영하고, 바퀴축 중점 기준 설치 오프셋
   `[0.0009, -0.0016, 0.265] m`를 더함.
3. 빔별 timestamp에 대응하는 IMU roll/pitch를 보간. 팀원 코드 기준 +pitch는 앞으로 숙임.
4. `P_ground = Ry(pitch) Rx(roll) (P_lidar + offset) + [0,0,R]`,
   R=0.05855 m. 평지와 바퀴 접촉을 가정한다.
5. 보정된 높이 0.04~0.40 m인 포인트만 장애물 후보로 분류.
6. 4×4 m, 0.02 m 해상도 격자(200×200)에 장애물 점유 기록.
7. 로봇 0.30×0.30 m, 안전 여유 0.05 m에 따라 충돌 반경 약 0.2621 m,
   인플레이션 반경 0.50 m, 지수감쇠 비용 생성. 셀 양자화에 보수적 여유 추가.

모든 수치가 `config.json`에서 설정 가능. 장착 높이/방향, 높이 범위, 로봇 실제 크기는 검증 필요.
특히 direction은 ROS 스캔의 방향과 팀원의 설치 방향이 일치하는지 확인해야 한다.
단일 평면 LiDAR는 감지하지 못하는 낮은 장애물 및 위쪽 장애물이 있을 수 있다.
높이 범위 밖에 제거되는 점 역시 안전한 자유 공간을 의미하지 않는다.
바닥 경사, 몸체 pose, RealSense 깊이 융합은 후속 단계.

## 6. MPPI 팀에 넘길 데이터

`runs/latest.npz`는 프레임마다 원자적으로 갱신된다. numpy.load(..., allow_pickle=False)로 읽는다.

| 필드 | 의미 |
| --- | --- |
| sensor_xy | LiDAR 자체 좌표, yaw 및 기울기 보정 전 (m) |
| raw_xy | 설치 yaw와 오프셋 적용, 기울기 보정 전 로봇 좌표 (m) |
| corrected_xyz | 보정 후 3D 좌표 (m) |
| obstacle_xy | 장애물 높이 범위를 통과한 2D 좌표 |
| occupancy | int8 200×200, -1 미확인, 100 장애물 (0 자유 셀은 아직 생성하지 않음) |
| observation_mask | uint8, bit0=LiDAR 직접 점유 관측 |
| age_ms | uint16, 관측 셀 0 / 비관측 65535 |
| obstacle_cost | uint8 0~254, 장애물 인플레이션 시각화 전용. 0은 안전 확인 아님 |
| costmap | uint8 254 직접 장애물, 255 미확인. 단일 높이 LiDAR로 자유 영역을 확정하지 않음 |
| stamp_ns, sequence | 시간 및 프레임 번호 |
| resolution, width, height, origin_x, origin_y, origin_yaw | 격자 좌표 정의; 배열 [j,i] |
| frame_id | base_footprint_local (로봇 중심, 고정 odom 지도 아님) |
| map_valid | 보정에 필요한 데이터가 유효한 순간 지도인지 여부 |
| valid, valid_for_navigation | 항상 False: MPPI 자율 주행에 직접 사용하지 못하도록 표시 |
| pitch_deg, roll_deg, nearest_m, nearest_xy, nearest_bearing_deg | 기울기, 최근접 장애물 거리/좌표/방향 (전방 0°, 왼쪽 +90°) |
| yaw_deg, direction, robot_length, robot_width, margin, collision_radius, inflation_radius | 적용된 교정값 및 지도 파라미터 |

별도 지도 누적 없이 매 스캔 즉시 새 지도를 작성하므로 새 장애물은 다음 유효 스캔에 반영되고
관측되지 않게 된 장애물은 미확인으로 돌아간다. 순간 지도는 4m 범위 밖 포인트를 저장할 수 있지만
격자 밖 포인트는 점유 업데이트에 사용하지 않는다. 충돌 비용 오버레이는 격자 안 관측점만 기반한다.
장애물의 위치를 계속 누적하거나 주행용 odom 기준 LocalGrid로 연결할 때는 동기화한 x/y/yaw,
sensor extrinsic 및 frame_epoch 리셋, 검증된 자유 공간 증거, 센서 건강 상태를 추가해야 한다.
이 패키지는 SLAM, 경로 생성이나 실제 자동주행/자동제동 프로그램이 아니다.

## 7. 구성

- br1_mapping.py: demo / replay / live, CSV/ROS 입출력, 웹 서버, NPZ export
- br1_mapping_core.py: 기울기 보정 및 점유/인플레이션 (ROS 독립)
- dashboard.html: 읽기 전용 브라우저 화면
- config.json: 로봇/설치/지도 설정
- test_mapping.py: 기하학, 시간 보간, 결측·과도 기울기, unknown 및 inflation 테스트
- requirements.txt: numpy, scipy


## 8. 최신 방향 교정과 검증
config.json: yaw_deg=-90 (현장 검증 필요), robot_length/width=0.30 m, margin=0.05 m, inflation_radius=0.50 m. 계산 셀 0.02 m, 주요 격자 0.5 m, 보조 격자 0.1 m. 로봇 중심 기준이며 실제 외곽과 장착 방향 검증 전 주행 금지.

센서 원본에서 +90°(왼쪽)로 나타난 장애물을 로봇 +X(앞)로 보내도록 -90°를 적용한다. 회전은 브라우저 그림만 돌리는 것이 아니라 실제 스캔 좌표에 적용되어 기울기 보정, 장애물 높이 필터, 점유 격자와 비용 배열이 함께 변한다. 원본 센서 좌표는 그대로 보존한다. 실제 장착 방향은 로봇 반환 뒤 재확인해야 한다.

### 로봇 없는 정면 장애물 검증 (Windows, C:\BR1 기준)

```powershell
cd C:\BR1
.\.venv\Scripts\python.exe BR1_LIDAR_MAPPING\br1_mapping.py demo --calibration
```

http://127.0.0.1:8766 에서 센서 원본은 왼쪽, 보정 후는 정면을 확인한다.
첫 번째 패널에서 센서 원본/로봇 방향 보정 상태를 선택할 수 있다.
정면 방향은 0°, 왼쪽 +90°, 오른쪽 -90°이다. 가까운 장애물에 원이 표시된다.

비교하려면 프로그램을 Ctrl+C로 종료한 뒤 같은 가상 측정값에 보정을 적용하지 않고 실행한다.

```powershell
.\.venv\Scripts\python.exe BR1_LIDAR_MAPPING\br1_mapping.py demo --calibration --yaw-deg 0
```

기본값은 config.json의 -90이며 명령행 --yaw-deg 값은 해당 실행에만 적용되는 덮어쓰기다.
다음 실행에 저장하고 싶으면 config.json을 수정한다. 실행 시작 시 적용 파일의 절대 경로와 각도,
계산 셀 크기 및 반경을 출력한다. HTML과 NPZ에도 동일한 설정이 기록된다.
일반 demo의 가상 LiDAR 설치 방향은 별도 --demo-sensor-yaw-deg(기본 -90°)로 고정되며,
보정 yaw를 바꾸어도 동일 시드/프레임의 센서 입력 자체가 바뀌지 않는다.

로봇 재연결 시에는 안전하게 지지한 정지 상태에서 정면 0.8~1.0 m 위치에 작은 장애물을 두고,
첫 번째 패널의 원본 방향과 보정 후 방향을 비교한다. 필요하면 --yaw-deg 값을 수정하고,
전/후/좌/우 각각 검증한다. 0이 아닌 각도는 장착 방향 교정용이며 주행 yaw 상태와 구분한다.

0.30 m 정사각형에 0.05 m 여유를 더한 외접원 반경은 sqrt(0.15²+0.15²)+0.05=0.26213 m이다.
격자 거리변환에서 셀 양자화 여유 sqrt(2)*0.02 m도 보수적으로 반영하므로 실제 빨간 셀
중심 범위는 약 0.2904 m까지 확장될 수 있다. 0.50 m는 명목 인플레이션 외곽 반경이다.
이 값들은 실험용 가정이며 실제 정지거리/안전을 보장하는 값은 아니다.
