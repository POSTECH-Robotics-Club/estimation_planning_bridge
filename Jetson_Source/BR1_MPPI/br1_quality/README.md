# BR1 센서 융합 진단

기존 프로젝트 루트에 br1_quality 폴더를 추가한다. 원래 스크립트와 STM32 코드는 수정하지 않는다.
Python 3.10 이상, NumPy, SciPy, Matplotlib가 필요하다. 실물에서는 기존 ROS 2 Humble, RealSense, .venv_perception 환경을 사용한다.

## Windows 설치와 오프라인 테스트

PowerShell에서 실행한다.

```powershell
Set-Location C:\estimation_planning_bridge\BR1
Expand-Archive "$HOME\Downloads\BR1_Interface_Completion.zip" -DestinationPath . -Force
.\.venv\Scripts\python.exe -m unittest discover -s br1_quality -v
scp -r .\br1_quality pandora@172.27.58.43:~/BR1_MPPI/
```

## Jetson 실행

차체를 지지하고 이동 명령을 잠근다. 기존 T1 LiDAR, T2 br1_dashboard.py --no-camera, T3 csv_pose_adapter.py와 pose_publisher.py를 유지한다.
기존 T4~T6만 Ctrl+C로 종료한다. 동일 파일에 중복 기록하지 않는다. T2를 재시작하면 T3도 새 CSV로 재시작한다.

### T4 융합 및 검증

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash
python -u br1_quality/run_perception_hold.py --live --pose-topic /br1/pose
```

### T5 코스트맵 생성 및 시작 초기화

T4에서 새 융합 출력이 나오는 것을 확인한 뒤 실행한다. 시작 시 기존 `perception_costmap.npz`는 `runs/quality/archive/`로 옮겨 보관한다. 기존 융합 파일은 시작 시각의 파일 상태를 기록하고 건너뛰며, T5 실행 후 새로 갱신된 융합 출력부터 처리한다.

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u br1_quality/run_costmap.py
```

`초기화 완료 · 새 융합 스냅샷 대기` 후 costmap 상태에서 schema PASS 및 sequence 갱신이 확인되면 첫 코스트맵이 생성된 것이다. 갱신이 보이지 않으면 T4의 새 스냅샷과 상태 JSON을 확인한다.

### T6 지도 화면과 누적 지도 초기화

기존 T6 서버를 Ctrl+C로 종료한 다음 실행한다. 서버 재시작 시 글로벌 누적 경로와 점유 기록이 메모리에서 새로 시작한다. T5는 실행 중이어야 한다.

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u br1_quality/costmap_dashboard_hold.py
```

기존 SSH 터널을 통해 Windows에서 http://127.0.0.1:8769/ 를 연다.
터널이 없다면 Windows의 별도 PowerShell에서 다음을 실행한다.

```powershell
ssh -N -L 8769:127.0.0.1:8769 pandora@172.27.58.43
```

이 대시보드는 비용·충돌 영역을 표시한다. 현재 WASD/STM32 제어기가 코스트맵을 구독해 멈추는 연결은 없고, 위험 셀 표시가 모터 정지 명령을 발생시키지 않는다. `valid`와 `drive_ready`는 false로 유지된다.

기존 지도를 수동으로 따로 지우지 않는다. T5가 출력 파일을 시작할 때 정리하고 이전 파일을 archive에 보존한다. 새 지도를 시작할 때는 T5와 T6을 재시작한다. T4는 계속 실행해도 된다.

## 결과

- runs/perception_stage4.npz와 runs/perception_costmap.npz는 기존 경로를 사용한다. health_json에는 마지막 관측 시각과 플래그가 들어간다. 카메라가 끊기면 동일 좌표계에서 이전 점군을 유지한다. 지도 기준 시각과 마지막 뎁스 시각은 구분한다.
- runs/quality/fusion_*.csv와 costmap_*.csv는 실행별 기록이다. 스냅샷이 없는 경우에도 입력 대기 및 오류 행을 남긴다. pose_count는 자세 버퍼 길이다.
- runs/quality/fusion_status.json과 costmap_status.json은 최신 상태다. 최근 발행 최대 100건의 출력 Hz 및 평균·중앙값·p95를 계산한다. 중단된 프로세스의 파일은 과거 기록이므로 time_ns를 확인한다.
- scan_callback_hz는 ROS 콜백 수, camera_buffer_hz는 전역 시각 조건을 통과한 카메라 버퍼 입력 수로 계산한다. 물리 센서 자체의 누락률을 의미하지 않는다.
- live_pct는 실행 중 각 단계의 발행 건수 대비 새 뎁스 반영 비율이다. non_live_pct는 HOLD와 WAIT의 합계 비율이다. T5는 파일을 건너뛸 수 있다. 발행 자체가 끊긴 시간은 이 비율에 포함되지 않는다.
- compute_ms는 T4의 점 변환부터 검증까지 또는 T5 비용 계산 시간이다. write_ms는 저장 시간이다. scan_start_to_file_ms와 scan_end_to_file_ms는 LaserScan 첫 광선과 계산한 마지막 광선에서 파일 발행까지의 추정 지연이다. depth_to_file_ms는 LIVE만 집계한다. 센서와 호스트 시계 정합은 실측 검증 전이다.
- 형식 PASS는 이 진단용 NPZ의 v1 필드, 격자 크기·형, 시각, 순서, 좌표계, 트랙과 라벨의 일관성 검사 결과다. 실측 주행 안전이나 전체 MPPI 전송 규격 인증을 의미하지 않는다. 300 ms는 초기 진단 한계다. 새 Depth 높이 검사에서 충분한 관측 근거가 없으면 Free는 0칸일 수 있다. 동적 ID는 보수적인 진단 추정으로 제공한다. valid와 drive_ready는 항상 false다.

## 오류 코드

여러 조건은 비트 합으로 나타난다. NPZ에는 생성 시 상태를, CSV와 상태 JSON에는 출력 중단과 검증 실패도 기록한다.

|값|의미|
|---|---|
|0|새 뎁스와 LiDAR 반영|
|1|최근 LiDAR 입력 없음|
|2|유효한 자세 부족 또는 보간 실패|
|4|첫 뎁스 대기|
|8|이전 뎁스 유지|
|16|오래된 데이터 또는 시각 이상|
|32|융합 처리 거부|
|64|구조 또는 파일 검사 실패|
|128|새 지도 출력 없음|
|256|T5 중복 또는 순서 역전|

예를 들어 130은 자세 부족으로 출력 대기 중이다. T3에서 읽는 CSV가 T2가 기록하는 파일인지 확인하고 /br1/pose의 valid 값을 확인한다. IMU와 엔코더 개별 고장은 원본 CSV에서 확인한다.

## LiDAR 전용 비교 지도
기존 T4/T5/T6을 모두 종료하고 같은 명령으로 재시작한다. T4는 Depth overlay 이전 LiDAR 격자를 동일 NPZ에 저장하고 T5는 동일 비용 설정으로 별도 비용을 계산한다. T6은 아래에 LiDAR 전용 로컬/누적 지도를 표시한다. 두 누적 지도는 독립이며 T6 재시작 또는 epoch 변경 시 초기화된다. LiDAR 전용 미관측 영역은 Unknown이다. 새 모의 모드는 합성 LiDAR와 Depth를 생성한다. 실제 Jetson 검증은 필요하다.

## 인터페이스 필수 출력 보완 (2026-12-30)

기존 LiDAR 전용 비교 지도 및 Depth HOLD와 같은 파일 경로를 유지한다.
STM32, 모터, WASD 제어 및 주행 중단 조건은 변경하지 않았다.

| 요구 항목 | 구현 |
|---|---|
| LocalGrid | odom 축 정렬, 4×4 m, 0.02 m, int8[200,200], -1/0/100, inflation 전 원본 |
| Header | stamp_ns/sequence/frame_epoch/frame_id/valid/origin_x/origin_y/origin_yaw/resolution/width/height |
| 자세 보정 | 기존 시각별 pose 보간 및 roll/pitch/yaw, LiDAR beam 시간별 변환 유지 |
| 낮은 장애물 | 기존 0.04~0.40 m 높이 필터 유지; Depth 실제 점유가 Free 판단보다 우선 |
| Free | 새 Depth만으로 각 셀 5개 XY 표본 × 19개 높이(4~40 cm)에서 깊이값까지 여유 3.5 cm 및 주변 2×2 픽셀의 유효 거리를 검사. 모든 9개 높이 밴드가 통과해야 Free. LiDAR만으로 Free를 생성하지 않음. 0.5초 뒤 Unknown. |
| Tracks | 센서별 odom XY 클러스터, CV 칼만 필터, Hungarian 연관, 속도 0.08 m/s 이상 및 최소 0.04 m 이동, 3회 이상 관측·0.18초 이상·이동방향 일관성 등 조건. 미검출시 최대 0.7초 coasting. |
| Dynamic ID | 현재 직접 관측된 moving 후보 클러스터의 실제 점유 셀만 ID 연결. 과거 정적/불명확 셀, 둘 이상의 소유 후보, HOLD depth 중첩은 -1. 이전 점유는 보존. |
| Observation age | uint16 ms, 65535=이력 없음/범위 초과. 새 관측으로만 갱신. |
| Observation mask | bit0 LiDAR, bit1 Depth, bit2 충돌 높이 전체의 Free 근거, bit3 과거 정보. 상위 비트 예약. |
| 높이 확장 | free_height_mask uint16[200,200], bit 0~8 각 4 cm 밴드; height_band_edges_m / height_mask_stamp_ns / height_mask_evaluated. 현재 검사 프레임만의 근거이며 미실시 프레임은 evaluated=false. |
| 센서 상태 | NPZ health_json, runs/quality/perception_health.json; 새 맵이 없을 때도 입력 신선도/오류 보고. |
| 공분산 및 신뢰도 | [x,y,vx,vy] 4×4 공분산; confidence = min(1, 최근 검출수/6) × max(0, 1-실측나이/0.7초). 확률로 보정된 값이 아님. |

### PC에서 모의 동작 확인

Windows PowerShell, 기존 Python 환경 사용:

```powershell
cd C:\estimation_planning_bridge\BR1
Expand-Archive "$HOME\Downloads\BR1_Interface_Completion.zip" -DestinationPath . -Force
.\.venv\Scripts\python.exe -m unittest discover -s br1_quality -v
.\.venv\Scripts\python.exe br1_quality\costmap_dashboard_hold.py --demo
```

http://127.0.0.1:8769/ 에서 모의 동적 장애물 및 예측 비용을 확인한다. 모의 데이터임을 화면에 표시하며 실제 센서를 열지 않는다.

### Jetson 출력 확인

위 Windows 폴더에 압축을 풀고 SCP로 전송한 다음 T4~T6을 모두 재시작한다.
T4의 새 높이 검사 기본 최대 2 Hz는 Jetson 연산 부담을 줄이기 위한 설정이다. 전체 지도 갱신 주기와 다르다. 출력 지연을 측정하고 필요하면 `--free-hz 1`로 낮춘다. `--no-free`는 기존 보수적 Unknown 모드로 돌아가기 위한 진단용 옵션이며, 그 상태에서는 새 Free 증거를 만들지 않는다.

별도 Jetson 터미널:

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u br1_quality/inspect_interface.py --watch
```

또는 최신 Health:

```bash
cat ~/BR1_MPPI/runs/quality/perception_health.json
```

### 선택: 동적 장애물 미래 비용 진단

기본 T5는 기존 정적 비용 생성만 진행한다. High-level 팀의 MPPI 계산과 별도로
미래 비용을 표시하고 싶으면 T5를 Ctrl+C로 정지한 후 다음으로 실행한다.

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
python -u br1_quality/run_costmap.py --predict
```

대시보드 하단 슬라이더에서 0~3.95초를 0.05초 간격으로 선택한다. 현재 동적 셀은 자홍색, 미래 위험은 노랑/주황/빨강으로 표시한다. 파일에 dynamic_cost_volume / dynamic_total_cost (uint8[80,200,200]), prediction_times_s, dynamic_peak_cost, dynamic_track_ids 가 추가된다. 현재 원본 점유는 제거하지 않고 두 비용의 최대값을 사용한다. Unknown은 unknown_mask로 별도 확인해야 한다. 비용 0은 Free를 뜻하지 않는다. 파일 저장 및 갱신율이 낮아질 수 있으므로 기본 옵션은 꺼져 있다.

### 아직 검증할 사항

- Free 판단은 표본 기반이며 4 cm 미만 물체, 얇은 물체, 가려짐을 완전히 검출한다고 보장하지 않는다. 실제 외부 파라미터, 카메라 시각, LiDAR/Depth 정합, 검출 최소 폭과 높이 및 바닥 조건을 실험으로 확인해야 한다.
- 센서별 추적 ID는 독립적이다(Depth ID는 1,000,000,000부터). 동일 물체의 LiDAR/Depth ID 통합 및 정적/동적 완전 분리는 되지 않았다. 불명확하면 -1 처리한다. 실제 물체 외형과 속도 오차, 교차/가려짐, 정지 물체 오분류율은 검증이 필요하다.
- 실물 Jetson에서 갱신율, 지연 및 센서 단절 복구를 측정하지 않았다. validity는 기존 진단 정책에 따라 false로 유지하고, tracking_valid도 검증 전 false로 유지한다. 구조 PASS는 주행 승인과 다르다.
- NPZ는 동일 epoch/sequence에서 원자적으로 함께 기록하는 로컬 IPC이다. 전송 규격이 확정되면 ROS/공유 메모리 어댑터를 별도 연결한다.
