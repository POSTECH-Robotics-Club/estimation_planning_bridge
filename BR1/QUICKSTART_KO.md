# BR1 상태 추정–MPPI 연결 실습

기준 브랜치 `br1-ugrp-20261227-author` (제공 ZIP). 이 묶음에는 PC 실행에 필요한 소스와 모델만 복사했다. 전체 브랜치의 report, 학습 자료, 펌웨어 등은 원본 ZIP에 남아 있다. 원본 저장소에 병합할 때는 scripts 안의 새 파일 6개와 examples/synthetic_raw200.csv만 복사하면 된다. 새 파일은 run_mppi_lqr.py, state_mppi_bridge.py, mppi_client.py, br1_state.py, prepare_live.py, check_br1.py다. log_experiment_200hz.py는 new_firmware/BR1_R16_continuous/Tools에서 그대로 가져왔으므로 scripts에 함께 둔다. 기존 1~22절에서 설명한 전체 연구 환경은 원본 저장소를 참고한다.

# 23. PC에서 MuJoCo 실행

압축 해제 후 scripts와 src가 보이는 BR1 폴더를 VSCode에서 연다. PowerShell에서 Python 3.12가 설치되어 있다면 다음을 실행한다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-bridge.txt
.\.venv\Scripts\python.exe scripts/check_br1.py
```

uv를 쓰는 경우 위 설치 명령 대신 다음을 사용한다.

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements-bridge.txt
```

직접 조종은 Windows 터미널에 초점을 둔다. W/S로 전후진, A/D로 좌우 회전, Space로 정지 목표, Q로 종료한다.

```powershell
.\.venv\Scripts\python.exe scripts/run_mppi_lqr.py
```

양방향 시험은 같은 폴더의 터미널 두 개에서 실행한다. 먼저 수신 클라이언트를 시작한다.

```powershell
.\.venv\Scripts\python.exe scripts/mppi_client.py --v 0.03 --omega 0.2
```

두 번째 터미널에서 시뮬레이션을 시작한다.

```powershell
.\.venv\Scripts\python.exe scripts/run_mppi_lqr.py --auto --duration 10
```

GUI 없이 시험하려면 --no-viewer를 추가한다. Ctrl+C로 클라이언트를 종료하면 최신 상태에 대응하는 명령이 300 ms를 넘긴 뒤 목표값이 0으로 돌아간다. 실제 속도는 즉시 0이 되지 않는다. 자동 모드에서 Space는 적용되지 않는다. 한 번에 상태 송신 프로세스 하나와 클라이언트 하나만 실행한다.

# 24. 시뮬레이션 데이터와 로그

- 기존 robot_lqr.py와 scene.xml을 유지했다. MuJoCo 자세로 균형을 잡고, MPPI 입력은 가상 엔코더와 자이로로 계산한다. 좌우 엔코더 부호는 collector에서 처리한다.
- 수평면에서 전방 속도는 엔코더 전방 속도에 바퀴 반경 × Pitch 각속도를 더해 근사한다. 주입한 자이로 Y축 편향을 알고 빼는 실험이다. 초기 직립을 가정하고 Z축 자이로를 적분한다. 실제 센서 편향 및 미끄러짐은 별도 보정이 필요하다.
- runs/sim_*.jsonl에 5 ms마다 측정값, 추정 상태, 명령, 모터 입력과 검증용 reference를 저장한다. reference는 UDP로 송신하지 않는다. reference의 선속도는 차체 원점, x/y는 차축 중점 기준이다. terminal의 [MPPI]와 [REF]를 구분한다.
- 기존 MuJoCo 바퀴 반경은 0.037 m이고 실물 BR1은 0.05855 m다. 시뮬레이션용 모델과 gain을 실물에 이식하지 않는다.

# 25. 팀원 데이터 로깅과 연결

PC 재생, Jetson UDP 수신, 단독 시리얼 수신, UKF 중 한 가지를 선택한다. 아래 python은 패키지를 설치한 인터프리터다. Windows에서는 .\.venv\Scripts\python.exe를 쓰면 된다. 출력 파일은 덮어쓰지 않으므로 매번 새 이름을 지정한다. 수신 측은 먼저 python scripts/mppi_client.py --monitor 를 실행한다.

## 25.1 CSV 재생

```bash
python scripts/br1_state.py --csv examples/synthetic_raw200.csv --log runs/replay.jsonl
```

예제는 합성된 2초 곡선 주행이며 MCU 시간의 32비트 래핑을 포함한다. 실제 기록은 --csv 뒤에 팀의 *_raw200.csv 경로를 지정한다. --fast는 대기 없이 변환한다. 입력 주기를 근사 재생하며 출력은 10 ms 구간당 최대 하나다. 기존 BR25T, BR25X 등 frame_time_us가 없는 레거시 기록은 지원하지 않는다.

## 25.2 Jetson에서 기존 로거와 함께 사용

```bash
python3 scripts/br1_state.py --raw-port 47217 --header /path/to/raw200_actual.csv --log runs/jetson01.jsonl
```

팀의 report/br1_live2_20261226/robot/add_forward.py와 report/br1_plan_drive2_20261227/robot/add_port.py가 적용된 브리지가 127.0.0.1:47217에 JSON 배열을 보낼 때 사용한다. --header에는 같은 로거가 작성한 CSV를 지정한다. 생략하면 동봉한 R16 CSV_COLUMNS 순서다. 헤더와 송신 배열 순서가 같은지 확인한다. 기존 plan_drive.py도 47217을 점유하므로 동시에 사용할 때는 송신 측에서 별도 포트로 복제한 뒤 --raw-port를 맞춘다. 47215/47216은 팀의 UKF/UKF+CNN용으로 남겨 둔다.

팀의 200 Hz 원본 기록은 기존 로거에서 계속 수행한다. 추가 JSONL은 MPPI로 전달한 상태와 유효성, 명령 미리보기 기록이다. 원시 로그 전체를 대체하지 않는다.

## 25.3 단독 시리얼 수신

```bash
python3 -m pip install pyserial
python3 scripts/br1_state.py --serial /dev/ttyACM0 --log runs/serial01.jsonl
```

기존 로거가 포트를 사용하지 않는 경우에만 선택한다. 기본 속도 921600, BR25 v4 기준이다. 팀원의 extract/row/CSV_COLUMNS를 사용한다. 모터 명령을 쓰지 않는다. 기존 시리얼 제어기와 함께 사용할 때는 25.2를 사용한다.

## 25.4 바퀴 기반 위치 계산

report/br1_plan_drive2_20261227/robot/plan_drive.py의 Drive.odo를 따라 ds = −0.05855 Δinner_q_w_rad, dYaw = −1.0134 Δinner_psi_rad로 계산한다. 중간 방향각으로 ds를 적분하며 v와 omega는 인접 표본의 차분이다. 1.0134는 팀의 주행 실험 보정값이다. 실물 직진·좌회전으로 부호와 보정값을 재확인한다. 센서 사양의 윤거 0.239018 m는 이 계산에 중복 적용하지 않는다. 보드에서 계산한 방향각을 사용하기 때문이다.

# 26. UKF / UKF+CNN의 위치 및 속도 수신

팀원 코드 report/br1_live2_20261226/code/live.py의 log_out()이 작성하는 o_px, o_py 및 posterior를 활용한다. 종료 후 저장한 배열은 다음처럼 재생한다.

```bash
python3 scripts/br1_state.py --npz /path/to/shadow_ukf.npz --log runs/ukf01.jsonl
```

이미 팀의 live.py가 실행되는 Jetson에서는 다음 순서로 연동한다.

```bash
python3 scripts/prepare_live.py ~/br1_live2_20261226/code/live.py --port 47218
python3 scripts/br1_state.py --ukf-port 47218 --log runs/live01.jsonl
```

다른 터미널에서 팀의 기존 env.sh와 모델 경로를 사용해 원래 live.py 대신 같은 위치에 생성된 live_mppi.py를 실행한다. 아래는 단일 UKF 예시다.

```bash
source ~/br1_live2_20261226/env.sh
python3 ~/br1_live2_20261226/code/live_mppi.py --arm ukf --port 47215 --out ~/br1_mppi_trial01 --seconds 120 --zero-fallback-s 6
```

기존 47215 수신 프로세스와 중복 실행하지 않는다. UKF+CNN은 팀의 기존 모델과 --arm ukfcnn --port 47216을 사용한다. 출력에는 별도 포트를 배정하거나 한 모델만 연결한다. 원본 live.py는 수정하지 않으며 수신된 상태 기록 시 UDP 송신을 추가한 사본을 만든다. 추가 송신이 추정 지연에 미치는 영향은 Jetson에서 측정해야 한다.

필터 좌표는 long_core.reference와 slope_core.Path의 정의에 따라 명령 전방을 −filter v, 좌회전을 −filter yaw로 해석했다. 공통 평면 상태는 [-o_px, +o_py, -o_x7, -o_u_v/100, -o_x8]이고 pitch는 −radians(o_u_p)로 변환한다. u_v의 단위는 cm/s이고 x8은 편향을 더하기 전의 Yaw rate다. x0/x1 대신 팀이 바퀴 이동으로 보정한 px/py를 쓴다. 경사면 이동거리가 수평 투영 위치와 다를 수 있다. 실측 부호 검증 전에는 관찰용으로 사용한다.

제공 ZIP에 live.py가 참조하는 외부 loader.py, estimation.state_conventions, 일부 설정·모델과 원본 주행 로그가 없다. 이 묶음으로 팀의 전체 실시간 추정 환경이 설치되지는 않는다. 기존 Jetson 환경 또는 실제 shadow_*.npz 파일이 필요하다.

# 27. MPPI 데이터 계약과 동작 범위

| 경로 | 내용 |
|---|---|
| 127.0.0.1 UDP 15001 | 상태 발행 목표 100 Hz, mppi_state = [x, y, yaw, v, omega], m, m, rad, m/s, rad/s |
| 127.0.0.1 UDP 15002 | 명령 수신. 예제 클라이언트는 20 Hz 고정 속도 명령을 보냄 |
| 상태 헤더 | schema_version=1, sequence, stamp_ns, frame_epoch, frame_id=odom, clock, valid, source |
| 명령 헤더 | schema_version=1, 증가하는 sequence, 받은 상태의 stamp_ns, frame_epoch, clock 및 v_cmd, omega_cmd |

기존 MPPI 프로그램은 mppi_client.py의 고정 v,w 자리에 경로 계획 결과를 연결한다. monitor 모드는 송신하지 않는다. 무효 패킷에는 mppi_state가 없을 수 있다. 새 epoch에서 이전 지도와 경로 상태를 무효화하고 다시 정렬한다. 시뮬레이션은 mujoco_sim, BR1은 br1_mcu_unwrapped, 재생은 br1_replay_us_to_ns를 쓴다. 타임스탬프는 모두 ns다. BR1의 시간은 MCU 기준이며 Jetson monotonic과의 오프셋/드리프트 보정은 구현 전이다. 서로 다른 시간축을 직접 빼지 않는다.

실물 경로는 control_ready=false다. 명령 미리보기는 |v|/0.06 + |omega|/0.45 ≤ 0.95로 제한한다. 재생에서는 명령을 받지 않는다. 팀의 ROS 2 Twist 토픽 /cmd_vel_cmdgen, UART 모터 송신은 연결하지 않았다. 실물 제어를 시작하려면 실제 펌웨어 버전, HELIX 감시 및 정지 조건, 시간 동기화, 센서 방향, 목표 속도 추종과 지연을 먼저 검증하고 팀의 안전 로직을 유지해야 한다. 현재 예제에는 경로 최적화와 장애물 회피가 없다.

Perception 명세서의 LocalGrid와 DynamicTracks는 별도 입력이다. roll 및 전체 3D 변환이 제공되지 않아 pose_transform_valid=false다. valid=true는 수치 처리 성공을 나타내며 실제 자율주행 가능 여부를 의미하지 않는다. 주소가 로컬로 제한된 개발용 UDP다.

# 28. 검증 범위

```bash
python scripts/check_br1.py
```

검사 전에 포트 15001/15002 사용 프로그램을 종료한다. 테스트는 합성 BR25 v4 프레임 분할 및 CRC 오류, 32비트 시각 래핑, 상태 무효화, CSV / NPZ 변환, 명령 순서·시간·상한·만료를 검사한다. 실제 기록으로 성능을 평가하려면 별도 원본이 필요하다.

개발 환경에서는 MuJoCo 3.4.0 headless 3초 곡선 주행 중 클라이언트를 종료했다. 601개 제어 샘플에서 최대 절대 Pitch는 약 0.526°였으며 마지막 목표 선속도와 각속도는 모두 0이었다. 실제 구동 속도는 목표값과 차이가 있었다. GUI·Windows 키보드·Jetson·실물 모터는 시험하지 않았다. 팀의 원본 C++ 텔레메트리 테스트는 telemetry_packet_fixture.cpp가 없어 해당 단계까지 실행할 수 없었다.
