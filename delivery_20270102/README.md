# BR1 HLC 입력 통합 인계 — 2027-01-02

본 자료는 Jetson에서 수집한 실행 코드와 진단 로그의 인계본이다. 실제 제어 승인본이 아니다. 기존 소스는 변경하지 않았다. 이 문서가 하위 폴더의 과거 README보다 우선한다.

## 실행 환경 및 준비
Jetson Orin NX, Ubuntu 22.04, ROS2 Humble, 기존 `.venv_perception` (NumPy, SciPy, pyrealsense2, ROS Python 접근), 시스템 Python의 TensorRT 및 팀 UKF/C 커널 환경이 필요하다. 기존 LiDAR SDK/ROS 드라이버 설치를 유지한다. 팀 원본 및 모델은 별도 관리하며 본 압축에 포함하지 않는다. `~/br1_live2_20261226`, `~/br1_latency_20261215`를 팀에서 인수해야 한다. 정확한 설치 패키지 버전과 펌웨어 해시는 이번 수집에 없다.

기존 Jetson `~/BR1_MPPI` 환경에서 실행한다. 신규 장비에 이 압축만 풀어서는 실행되지 않는다. 기존 코드와 설정을 백업한 뒤 필요한 소스를 배치한다. 로봇은 안전하게 지지하고 모터 명령 없이 진단한다. STM32 시리얼 포트는 dashboard만 사용한다.

## 실행 순서 (각각 별도 Jetson 터미널)
T1 LiDAR:
```bash
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
ros2 run ydlidar_ros2_driver ydlidar_ros2_driver_node --ros-args --params-file "$HOME/BR1_MPPI/config/X4_dtr_on.yaml"
```
T2 상태 기록 (운전 옵션 금지):
```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
python -u scripts/br1_dashboard.py
```
T3 UKF+CNN:
```bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
export BR1_TEAM_LIVE="$HOME/br1_live2_20261226"
export BR1_TEAM_LATENCY="$HOME/br1_latency_20261215"
python3 team_estimation/bootstrap.py
python3 team_estimation/h16.py --backend tensorrt
python3 -u team_estimation/run.py --backend tensorrt --ros
```
초기 정지 보정 및 CNN history 확보 후 진행. H16 parity 실패 시 중단.

T4 Perception (60초 인계 시험과 동일한 2Hz 설정):
```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u br1_quality/run_perception_hold.py --live --team-diagnostic --pose-topic /br1/pose_common_diagnostic --output runs/team_diagnostic/perception_stage4.npz --free-hz 2
```
T5 Costmap:
```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u br1_quality/run_costmap.py --input runs/team_diagnostic/perception_stage4.npz
```
T6 상태/로그 확인:
```bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
ros2 topic hz /br1/pose_common_diagnostic
ros2 topic echo /br1/pose_common_diagnostic std_msgs/msg/String --once --full-length
cat runs/team_diagnostic/quality/fusion_status.json
cat runs/team_diagnostic/quality/costmap_status.json
python3 integration/capture.py --seconds 60 --output runs/integration_capture_$(date +%s)
```
종료는 T6→T5→T4→T3→T2→T1 Ctrl+C. 모터 전원/토크 안전 절차는 별도 HW 담당자 지침 준수.

## 인계 파일
- `interface.md`: 진단 입력 계약 및 사용 제한
- `configuration.md`: 시험 설정
- `verification/`: 로그 재검증 및 미완료 항목
- `logs/`: 상태 전체, 지도 대표 표본, 성능 CSV/JSON, WASD 발췌
- `sampling_manifest.json`: 원본 대비 추출 내역
- `examples/replay_reader.py`: 저장 로그 검사 (모터/ROS 미사용)
- `examples/state_map_reader.py`: ROS 상태와 NPZ 지도 읽기 전용 예제
- `versions_manifest.json`: 포함 파일 SHA256 (Git commit/외부 모델 버전 대체 아님)

출발·정지·전환 응답은 담당자 보고 기준 `planning_team`, `feature/br1-command-generator`, `delivery_20270102/` 참조. 해당 자료는 중복 포함하지 않았으며 이 인계본에서 독립 검증하지 않았다.
