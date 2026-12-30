# BR1 센서 융합 진단

기존 프로젝트 루트에 br1_quality 폴더를 추가한다. 원래 스크립트와 STM32 코드는 수정하지 않는다.
Python 3.10 이상, NumPy, SciPy, Matplotlib가 필요하다. 실물에서는 기존 ROS 2 Humble, RealSense, .venv_perception 환경을 사용한다.

## Windows 설치와 오프라인 테스트

PowerShell에서 실행한다.

```powershell
Set-Location C:\estimation_planning_bridge\BR1
Expand-Archive "$HOME\Downloads\BR1_Quality.zip" -DestinationPath . -Force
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

`초기화 완료 · 새 융합 스냅샷 대기` 후 `Seq`가 출력되면 첫 코스트맵이 생성된 것이다. 갱신이 보이지 않으면 T4의 새 스냅샷과 상태 JSON을 확인한다.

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
- 형식 PASS는 이 진단용 NPZ의 v1 필드, 격자 크기·형, 시각, 순서, 좌표계, 트랙과 라벨의 일관성 검사 결과다. 실측 주행 안전이나 전체 MPPI 전송 규격 인증을 의미하지 않는다. 300 ms는 초기 진단 한계다. Free를 추정하지 않아 0칸일 수 있다. 동적 분리는 비활성 상태다. valid와 drive_ready는 항상 false다.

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
기존 T4/T5/T6을 모두 종료하고 같은 명령으로 재시작한다. T4는 Depth overlay 이전 LiDAR 격자를 동일 NPZ에 저장하고 T5는 동일 비용 설정으로 별도 비용을 계산한다. T6은 아래에 LiDAR 전용 로컬/누적 지도를 표시한다. 두 누적 지도는 독립이며 T6 재시작 또는 epoch 변경 시 초기화된다. LiDAR 전용 미관측 영역은 Unknown이다. 기존 모의 모드는 LiDAR 전용 입력을 생성하지 않는다. 실제 Jetson 검증은 필요하다.
