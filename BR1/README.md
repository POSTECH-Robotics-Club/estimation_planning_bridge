# BR1 | 밸런싱 로봇의 상태 추정과 장애물 지도

STM32가 전달하는 자세와 바퀴 상태를 수집하고, LiDAR와 Depth 관측을 odom 좌표계에서 비교한다. 이번 정리의 범위는 **로컬 코스트맵과 글로벌 누적 지도 시각화**까지다. 자동 제동이나 자율주행 기능을 활성화하지 않는다.

[작업 현황](docs/STATUS.md) · [측정 및 수동 주행](docs/OPERATION.md) · [LiDAR 도구](BR1_LIDAR_MAPPING/README.md) · [팀 인터페이스](Perception_MPPI_Interface_v1.0_KR.md)

![합성 관측 15프레임의 로컬 위험 영역과 누적 점유 이력](docs/demo/map.png)

## 로봇 없이 확인하기

Windows PowerShell에서 이 README가 있는 폴더로 이동한다. Python 3.12 환경이 이미 있으면 첫 줄을 생략한다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-costmap.txt
.\.venv\Scripts\python.exe perception\br1_map_review.py --demo
Start-Process .\runs\review\map.png
```

로컬 4×4 m는 1칸 2 cm, 전체 20×20 m는 1칸 5 cm다. 위쪽이 odom +X, 왼쪽이 +Y다. 청록색은 자세와 경로, 빨간색은 점유 지점, 주황색은 충돌 범위, 노란색은 추가 여유, 짙은 회색은 미확인, 흰색은 입력에서 명시된 Free다. 예시는 모의 관측이다.

- 로봇 30×30 cm 기준 외접 반경에 5 cm를 더한 약 26.2 cm를 보존했다. 기존 50 cm 한계까지 남는 여유 폭만 절반으로 줄여 바깥 반경 약 38.1 cm를 사용한다. 이 값은 새 진단 도구에 적용된다. 구형 독립 LiDAR 도구의 설정은 별도다.
- 전체 맵은 원점 기준 ±10 m로 고정된다. 범위 밖 점은 제외하고 개수를 표시한다. epoch가 바뀌면 경로와 이력을 초기화한다. 위치는 이미 odom 좌표로 표현된 셀 중심에서 계산한다.
- 전체 지도에 남은 빨간 점은 과거 관측을 포함한다. 이동한 물체의 흔적도 남는다. 미관측으로 바뀌었다고 통행 가능한 것으로 처리하지 않는다.

## 실측 스냅샷 검토

```bash
python3 perception/br1_map_review.py runs/frame01.npz runs/frame02.npz
python3 perception/br1_map_review.py --live runs/perception_stage4.npz
```

첫 줄은 실제 파일명을 시간순으로 넣어 사용한다. 마지막 epoch의 그림과 history.npz를 runs/review에 저장한다. 단일 최신 NPZ로 과거 경로를 복원할 수 없다. 둘째 줄은 현재 실행 중인 Stage 4 출력을 읽어 PNG를 갱신한다. 300 ms 초과, 미래 시각, 순서 역전 시 중지한다. 중지 후 그림은 마지막 관측이다. Ctrl+C로 종료한다. 두 방식 모두 모터 명령을 보내지 않는다. valid=false인 자료도 진단 목적으로 시각화한다.

입력은 odom, origin_yaw=0, occupancy[행 y, 열 x], origin_x/y, resolution, stamp_ns, sequence, frame_epoch, robot_x/y/yaw가 필요하다. 실측 시 Unix ns를 사용한다. 기존 장비에서는 ROS2 Humble과 ~/ros2_br1_test/install/local_setup.bash 환경에 연결된 X4를 사용했다. /scan과 /br1/pose에 새 메시지가 있어야 한다. RealSense는 한 프로세스만 연다. 구형 dashboard에 --no-camera가 없다면 동시에 실행하지 않는다. 구형 사용 문서의 JETSON_HOST는 실제 호스트명으로 바꾼다.

## 구성과 테스트

| 경로 | 내용 |
|---|---|
| src/simulation, scripts | MuJoCo 모델, LQR, 로깅, 수동 주행, 브리지 |
| perception | 센서 변환, 추적 실험, 전송 및 지도 검토 |
| BR1_LIDAR_MAPPING, config | X4 설정과 별도 LiDAR 진단 프로그램 |
| examples, tests | 합성 입력과 회귀 시험 |
| mapping_replay, random_mapping, mobile_mapping | 이전 데모 |
| jetson_lidar_recovery | SDK 복구 기록. 장비 설치본은 별도 보존 |

```bash
python -m unittest discover -s perception
python -m unittest discover -s tests
python -m unittest discover -s BR1_LIDAR_MAPPING
```

전체 PC 시뮬레이션은 requirements.txt를 사용한다. Jetson의 ROS2, 카메라 SDK, STM32 펌웨어는 별도 환경이다. 팀 실측 team_data.zip은 공개본에서 제외했다. 재생 시 별도로 제공받아야 한다.

## GitHub에 올리기

수집 후 생긴 repo 폴더만 대상으로 한다. 개인 주소, 팀 데이터, 소스 공개 권한, CAD 및 외부 의존성 라이선스를 검토한다. 기존 저장소를 별도 경로에 clone하고 새 브랜치에서 프로젝트를 반영한다. 기존 저장소에서 BR1 하위 폴더를 사용한다면 복사 대상도 그 하위 폴더로 지정한다.

```powershell
$src = (Get-Location).Path
$dst = Join-Path $env:TEMP ("br1-review-" + (Get-Date -Format yyyyMMddHHmmss))
git clone https://github.com/POSTECH-Robotics-Club/estimation_planning_bridge.git $dst
if ($LASTEXITCODE -ne 0) { throw "clone failed" }
Set-Location $dst
git switch -c ("mapping-" + (Get-Date -Format yyyyMMddHHmmss))
if ($LASTEXITCODE -ne 0) { throw "branch failed" }
robocopy $src $dst /E /XD .git .venv .venv_perception runs logs __pycache__
if ($LASTEXITCODE -ge 8) { throw "copy failed" }
git add -A
git diff --cached --stat
git diff --cached
```

변경 내역을 검토한 뒤 별도로 실행한다. 위 복사는 저장소에만 있는 파일을 삭제하지 않는다.

```powershell
git commit -m "BR1 state estimation and global mapping checkpoint"
git push -u origin HEAD
```
