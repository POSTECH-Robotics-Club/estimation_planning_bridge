# BR1 Costmap 오프라인 시뮬레이터

이 프로그램은 실제 BR1 로봇 및 Jetson 없이 Windows PC에서 Local Occupancy Grid와 Costmap을 개발하고 검증하기 위한 독립 모듈이다. 기존 `br1_dashboard.py`, STM32 LQR 제어 및 RealSense 중앙 거리 측정 코드는 변경하지 않는다. 시리얼, CAN, 소켓을 열거나 모터 명령을 전송하지 않는다.

## 1. 설치 및 실행

GitHub 저장소의 루트에 제공된 ZIP을 풀면 기존 `BR1` 폴더에 아래 파일들이 추가된다. 단독 테스트의 경우 빈 폴더에 압축을 풀어도 된다.

Windows PowerShell (저장소 경로가 다르면 변경)

```powershell
cd C:\estimation_planning_bridge\BR1
python --version
python -m pip install -r requirements-costmap.txt
python scripts/br1_costmap_demo.py
```

Python 3.10~3.12 환경을 권장한다. 기존 `.venv`가 BR1 폴더에 있다면 명시적으로 동일한 Python을 이용할 수 있다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-costmap.txt
.\.venv\Scripts\python.exe scripts/br1_costmap_demo.py
```

빠르게 가상 로봇을 움직이며 확인하려면 아래와 같이 실행한다. 0.25 m/s는 시뮬레이션 전용 속도다. 기본값은 기존 팀 초기 선속도 설정인 0.06 m/s이며 실제 허용 한계로 확정된 값이 아니다.

```powershell
python scripts/br1_costmap_demo.py --speed 0.25
```

GUI 없이 자동으로 테스트하고 PNG와 NPZ 데이터를 생성할 수도 있다.

```powershell
python scripts/br1_costmap_demo.py --headless --steps 60 --speed 0.25
python examples/read_costmap.py runs/costmap_demo/local_grid_costmap.npz
```

그래프 창이 열리지 않으면 `python -m tkinter`로 Python의 Tk GUI 지원을 확인하거나 위 headless 명령으로 출력 파일을 확인한다.

## 2. 조작 및 화면

| 입력 | 시뮬레이션 동작 |
|---|---|
| W / S | 전진 / 후진 |
| A / D | 좌회전 / 우회전 |
| Space / Esc | 이동 및 회전 정지 |
| R | 로봇 위치, 지도, epoch 초기화 |
| E / Export NPZ | 현재 지도와 PNG 저장 |
| Q | 종료 |
| Inflation / Margin 슬라이더 | 비용 확장 반경 / 안전 여유 변경 |

WASD 입력은 한 번 누르면 정지 키 또는 새 방향 입력까지 유지된다. 그래프 창에 포커스를 두고 조작한다. 가상 로봇에는 원형 Footprint를 적용하므로 장애물 위치 또는 미관측 공간과 Footprint가 겹치는 후보 이동을 거부한다. 미확인 영역을 자유 이동 영역으로 처리하지 않는다. 회전은 원형 Footprint 내의 현재 위치가 유효한 경우에만 허용한다.

화면은 세 부분으로 구성된다.

- **Virtual environment** — 벽과 박스, 가상 스캔 경로, 로봇 위치 및 Rolling Window 범위.
- **Raw LocalGrid** — 실제 가상 센서 관측으로 지지되는 격자. 흰색(Free), 검정(Occupied), 회색(Unknown).
- **Inflated Costmap** — 알려진 장애물 주위의 접근 비용. 빨강은 충돌 위험 영역, 노랑~주황은 접근 비용, 회색은 Unknown이다.

파란 사각형은 BR1 외형의 초기 치수, 파란 점선 원은 기본 원형 충돌 반경이다. 위치(x, y), yaw, v, omega, 관측된 격자의 비율 및 계산 시간이 상단에 표시된다. 하단에는 지도 시퀀스, 지도 해상도, 현재 origin 및 주행 상태가 표시된다.

## 3. 규격 및 설정

기준은 팀의 `Perception_MPPI_Interface_v1.0_KR.md` 문서이다. `config/costmap.yaml`에서 변경할 수 있다.

| 항목 | 초기값 |
|---|---|
| 좌표계 | odom (+X 전방, +Y 좌측, +Z 위) |
| 지도 크기 | 4 x 4 m |
| Resolution | 0.02 m/cell |
| width / height | 200 / 200 |
| 원본 배열 | int8, row-major, occupancy[j,i] |
| 로봇 길이 / 폭 | 0.30 / 0.30 m |
| 안전 여유 | 0.05 m (임시) |
| 원형 충돌 반경 | 약 0.2621 m (중심 일치 가정) |
| Inflation 반경 | 0.50 m (임시) |
| EDT 거리장 | float32, m |
| 목표 갱신 주기 | 10 Hz (설정 가능) |
| Free 유지 시간 | 1,000 ms (오프라인 초기값) |
| 입력 최대 나이 | 300 ms (문서 초기값) |

지도는 로봇이 이동하면 격자 단위로 이동한다. 장애물의 odom 좌표와 관측 시각은 유지되고, 새로 유입되는 공간은 Unknown으로 초기화된다. 로봇이 회전하더라도 지도 축은 회전하지 않는다.

### Occupancy Grid 원본

| 값 | 의미 |
|---:|---|
| -1 | Unknown |
| 0 | Free |
| 100 | Occupied |

Perception 출력에는 Inflation을 적용하지 않는다. 가상 센서 모델은 전체 충돌 관련 높이 범위의 관측을 가정한 이상적인 2D raycasting이다. 처음 만나는 장애물까지 관측한 셀만 Free로 지정한다. 장애물 뒤, 거리 밖, 관측되지 않은 셀은 Unknown으로 유지된다. Free는 시간 만료 후 Unknown으로 돌아가며, Occupied는 새 관측에서 충분한 Free 근거가 제공될 때까지 유지된다.

### Costmap 별도 출력

| 값 | 의미 |
|---:|---|
| 0 | 추가 장애물 비용 없음 |
| 1~253 | 접근 비용 |
| 254 | 충돌 영역 |
| 255 | Unknown |

`scipy.ndimage.distance_transform_edt`로 장애물 셀 중심까지의 유클리드 거리를 계산한다. 원형 충돌 반경은 `hypot(length, width)/2 + margin`이다. 격자 중심 거리의 이산화 오차를 보수적으로 고려하기 위해 두 셀의 반대각선 합(약 0.0283 m)을 추가한다. 거리에서 해당 값을 뺀 값을 유효 거리로 사용하고, 충돌 반경 이내는 254, Inflation 반경 안쪽은 지수형으로 감소하는 1~253, 바깥은 0으로 설정한다. 원본 Unknown은 255로 유지한다.

`Costmap.lookup()`은 기본적으로 모든 Occupied·Unknown·지도 밖의 영역이 Footprint와 겹치는지 추가 확인한다. 비용 0은 경로나 물리적 로봇의 안전이 보장된다는 의미가 아니다.

## 4. 출력 및 MPPI 팀 공유

기본 저장 위치

```text
runs/costmap_demo/
  local_grid_costmap.npz
  metadata.json
  costmap_preview.png
```

NPZ에는 동일 스냅샷의 헤더와 레이어가 함께 저장된다. `np.load(path, allow_pickle=False)`로 읽을 수 있으며 원본 지도와 Costmap을 별도로 추출할 수 있다. `examples/costmap_sample`에도 모의 스냅샷을 제공한다.

| 필드 | 자료형 / 의미 |
|---|---|
| schema_version, stamp_ns, sequence, frame_id, frame_epoch, valid | 문서 v1.0 필수 헤더 (NPZ 정수 스칼라/문자열) |
| clock | costmap_sim, 시뮬레이션 상대 시간 |
| resolution, width, height, origin_x, origin_y, origin_yaw | 지도 위치 및 크기 |
| occupancy | int8[200,200], Inflation 전 원본 |
| age_ms | uint16[200,200], 미관측/범위 초과 65535 |
| observation_mask | uint8[200,200], bit 2 = 충분한 Free 근거, bit 3 = 과거 관측 유지 |
| costmap | uint8[200,200], High-level 테스트용 |
| distance_m | float32[200,200], 장애물 셀 중심까지 거리 (장애물 없음 inf) |
| clearance_m | float32[200,200], Occupied/Unknown/바깥 경계까지 거리 |
| metadata_json | 설정과 모의 센서 상태, 물리 센서 사용 여부 |

동적 장애물 추적 미구현으로 `dynamic_id`와 DynamicTracks는 제공하지 않는다. 가상 데이터에는 실제 LiDAR/Depth 관측 비트를 부여하지 않고, 센서 유효 상태도 실제 센서가 연결되지 않았음을 명시한다.

MPPI에서는 원본 LocalGrid를 받아 자체 안전 반경, 경로 비용 및 동역학 파라미터로 Costmap을 재생성할 수 있다.

```python
# BR1/scripts를 Python module search path에 추가한 경우
from br1_costmap import load_snapshot, build_costmap, CostConfig

grid = load_snapshot("runs/costmap_demo/local_grid_costmap.npz")
costmap = build_costmap(grid, CostConfig())
rollout_xy = [[0.01, 0.01], [0.41, 0.01], [0.71, 0.01]]
costs = costmap.lookup(rollout_xy)
# 255(unknown/invalid), 254(blocked)은 초기 통합에서 경로 후보 제외.
# 0~253은 경로 위치별 추가 비용으로 사용할 수 있다.
```

`examples/read_costmap.py`에서 파일 수신 예제를 직접 실행할 수 있다. NPZ는 오프라인 공유 형식이다. 실시간 자율주행의 ROS2/IPC 전송 형식은 팀 협의 후 연결해야 한다. 실제 수신기는 clock, epoch, timestamp, sequence 및 데이터 나이를 확인한 뒤 사용해야 하며, 저장된 모의 데이터의 valid를 실물 유효 상태로 해석하면 안 된다.

## 5. 실제 센서 연결 예정

가상 스캔을 실제 센서의 분류된 측정점으로 교체할 수 있도록 지도 모듈을 별도로 구성했다.

```python
from br1_costmap import RollingGrid, build_costmap, LIDAR

grid = RollingGrid(frame_epoch=epoch, clock=shared_clock_name)
# grid는 프레임마다 만들지 않고 유지한다.
grid.move_center(robot_x_odom, robot_y_odom)
grid.observe_xy(stamp_ns, occupied_xy=corrected_lidar_obstacles_xy,
                occupied_source=LIDAR, frame_epoch=epoch,
                clock=shared_clock_name)
# 별도의 신뢰할 수 있는 전체 높이 자유 공간 관측을 확보했다면
# free_xy=certified_free_xy, free_source=DEPTH, full_height_free=True로 제공.
snapshot = grid.snapshot(stamp_ns, input_valid=pose_and_sensor_valid)
costmap = build_costmap(snapshot)
```

위 코드는 연동 방식 예시이며 실제 LiDAR 및 자세 취득 프로그램은 별도로 개발해야 한다. 지도 모듈에 들어오기 전에 다음 절차를 수행한다.

1. LiDAR/Depth와 IMU/Encoder의 측정 시간축 통일 및 자세 시간 보간.
2. 장착 위치와 회전을 포함하는 3D 좌표 변환. Pitch/Roll과 차축 기준 높이 반영.
3. 지면/로봇 자체 제거, 충돌 가능 측정점의 XY 투영.
4. 낮은 장애물 보존과 충분한 높이 범위의 Free 증거 평가. 단일 LiDAR 평면 통과만으로 이전 Depth 장애물을 지우지 않는다.
5. 센서 유효 상태, odom reset 및 관측 나이 전달.

현재 단계의 범위는 모의 LocalGrid, 원형 Footprint 비용 확장, 지도 유지, 지도 교환 예제이다. 실제 LiDAR/RealSense 취득 및 기울기 보정, 실제 센서 융합, 동적 추적, MPPI 최적화 및 실물 주행 성능은 아직 검증하지 않았다.

## 6. 시험

```powershell
python -m unittest discover -s tests -p test_costmap.py -v
```

검증 항목은 문서의 P01 좌표 변환, P02/P09 odom 격자 유지, P05/P06 근거 없는 clearing 방지, P10 만료/epoch/clock 검증 일부와 별도 Costmap 거리/비용, Unknown 처리, NPZ 읽기/쓰기, 가상 주행 차단이다. 실제 센서 P02/P03/P04/P05/P06/P10 시험 및 동적 P07/P08/P11/P12 시험은 진행하지 않았다.

## 7. GitHub에 추가

기존 저장소를 기준으로 다음 명령어를 실행한다. 다른 변경이 있는 경우 먼저 `git status`를 확인한다. 저장소 루트의 기존 README에 이 문서의 링크를 추가할 수 있다.

```powershell
cd C:\estimation_planning_bridge
git status
git add -- BR1/scripts/br1_costmap.py BR1/scripts/br1_costmap_demo.py BR1/config/costmap.yaml BR1/requirements-costmap.txt BR1/README_COSTMAP.md BR1/tests/test_costmap.py BR1/examples/read_costmap.py BR1/examples/costmap_sample
git diff --cached --stat
git commit -m "Add BR1 offline occupancy grid and costmap simulator"
git push origin main
```

위 명령은 main 브랜치 작업 기준이다. 기존 로봇 제어 관련 파일을 덮어쓰지 않는다.

