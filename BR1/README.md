# BR1 | 밸런싱 로봇 상태 추정과 지도 개발

메인 경로는 `C:\estimation_planning_bridge\BR1`이다. VS Code에서 **BR1.code-workspace**를 열고 이 폴더를 작업 경로로 사용한다. Git 저장소 루트는 한 단계 위다.

[실물 장비 실행](docs/LIVE.md) · [상태 조회와 수동 조작](docs/OPERATION.md) · [통합 내역](docs/MERGE.md) · [작업 현황](docs/STATUS.md) · [인터페이스](Perception_MPPI_Interface_v1.0_KR.md)

## Windows에서 시작

설치기의 Ready 메시지를 봤다면 설치 단계는 생략한다. VS Code에서 Ctrl+Shift+P → Tasks: Run Task → BR1: Map demo를 선택한다. PowerShell에서도 아래처럼 실행할 수 있다. 실행 정책 변경과 가상환경 활성화는 필요 없다.

```powershell
Set-Location C:\estimation_planning_bridge\BR1
.\.venv\Scripts\python.exe perception\costmap_dashboard.py --demo
```

브라우저에서 http://127.0.0.1:8769/ 를 연다. 모의 데이터가 표시되고 번호가 변하는지 확인한다. Ctrl+C로 종료한다. 이 데모는 STM32, ROS 2, Jetson에 연결하지 않는다.

![모의 장애물의 위험 범위와 누적 이력](docs/demo/map.png)

## 설치 및 테스트

가상환경이 없는 경우에만 첫 줄을 실행한다. 지도만 개발할 때는 두 번째 줄의 requirements.txt를 requirements-costmap.txt로 바꿀 수 있다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\verify.py
Start-Process .\runs\review\map.png
```

전체 PC 의존성을 설치하면 MuJoCo 모델과 기존 시뮬레이션 코드를 사용할 수 있다. ROS 2, RealSense SDK, LiDAR 수정 드라이버와 STM32 펌웨어는 별도 장비 환경이다.

## 어디를 수정할까?

| 파일 | 역할 |
|---|---|
| perception/costmap.py | 메인 충돌 반경과 추가 위험 범위. INFLATION_RADIUS는 0.30 m |
| perception/run_costmap.py | 최신 perception_stage4.npz에서 perception_costmap.npz 생성 |
| perception/global_mapping.py | odom 점유 누적과 epoch 재설정 |
| perception/costmap_dashboard.py, maps.html | 8769번 로컬·전체 지도 서버 및 화면 |
| perception/br1_map_review.py | 여러 프레임을 PNG와 NPZ로 저장 |
| perception/run_perception.py, fusion_demo.py | 센서 취득, 빔 시각 보간, 3차원 자세 변환 |
| perception/csv_pose_adapter.py, pose_publisher.py | CSV에서 /br1/pose 발행 |
| perception/fusion_dashboard.py | 8768번 융합 진단 화면 |
| scripts/br1_dashboard.py | 상태 로깅 및 수동 조작. --no-camera 지원 |
| scripts/br1_costmap.py, config/costmap.yaml | 별도 구형 시뮬레이션 코스트맵 |
| BR1_LIDAR_MAPPING | 독립 LiDAR 지도와 방향 확인 도구 |
| src/simulation, scripts | MuJoCo 모델, LQR 및 MPPI 실험 |

메인 코스트맵 설정을 바꾸면 생성기와 표시 프로그램을 재실행한다. 외곽 반경은 명목 충돌 반경 약 0.262 m보다 커야 한다. 진단용 지도이며 주행 허가나 자동 제동 기능이 없다.

## 지도 해석과 재생

로컬 지도는 4×4 m, 2 cm/셀이다. 누적 지도는 20×20 m, 5 cm/셀이다. 위가 odom +X, 왼쪽이 +Y다. 좌표 원점은 로컬 지도와 함께 이동한다. 누적 지도는 원점 ±10 m 범위를 표시한다. 물체가 사라져도 이력은 남는다. 서버 재시작이나 epoch 변경 시 누적 이력이 초기화된다. 점유와 충돌 비용은 별개이며 미관측 공간은 자유 공간으로 간주하지 않는다.

```powershell
.\.venv\Scripts\python.exe perception\br1_map_review.py --demo
.\.venv\Scripts\python.exe perception\br1_map_review.py runs\frame01.npz runs\frame02.npz
```

두 번째 줄은 실제 파일명을 시간순으로 지정한다. robot_x, robot_y, robot_yaw, origin_x/y, origin_yaw=0, frame_id=odom, frame_epoch, stamp_ns, sequence, resolution과 200×200 occupancy가 필요하다. 최신 파일 한 개로 이전 경로를 복구할 수 없다. 결과는 runs/review에 저장된다.

## Git

```powershell
Set-Location C:\estimation_planning_bridge
git status --short
git diff --stat
```

변경 내역과 공개 권한을 검토한다. 설치 ZIP, private, 장비 로그, 가상환경, 인증 정보를 올리지 않는다. 실제 설치기는 commit과 push를 실행하지 않는다.
