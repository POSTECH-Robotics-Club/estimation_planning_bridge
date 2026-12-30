# BR1 뎁스 유지 모드
기존 BR1 통합본의 루트에 압축을 푼다. 기존 경로와 실행 파일은 유지된다. STM32, WASD, LiDAR 설정은 바뀌지 않는다.
T1~T3는 기존대로 실행한다. T2 카메라 점유를 방지하려면 --no-camera 옵션이 필요하다.
T4~T6 기존 프로그램은 종료하고 각 Jetson 터미널에서 다음 공통 명령을 실행한다.

    cd ~/BR1_MPPI
    source .venv_perception/bin/activate
    source /opt/ros/humble/setup.bash
    source ~/ros2_br1_test/install/local_setup.bash

T4 센서 융합

    python -u perception/run_perception_hold.py --live --pose-topic /br1/pose --output runs/perception_stage4.npz

T5 기존 비용 지도

    python -u perception/run_costmap.py

T6 화면

    python -u perception/costmap_dashboard_hold.py

기존 SSH 8769 포워딩을 통해 http://127.0.0.1:8769/ 접속. 새로고침한다.
T4를 재시작하면 순번이 초기화되므로 T6도 재시작한다. 누적 지도는 서버 메모리에만 저장된다.
복귀할 때는 T4와 T6 파일명에서 _hold를 뺀다. 같은 NPZ에 여러 프로그램을 동시에 쓰지 않는다.

## 동작
- WAIT는 첫 정상 뎁스 점군 대기, LIVE는 새 점군, HOLD는 측정 당시 odom 좌표로 보관한 직전 점군이다. 최근 24장 중 스캔 종료 이전 80 ms 안의 전역 시각 프레임만 사용한다. 0.3~3 m 범위의 점이 하나도 없으면 이전 값을 유지한다.
- 로컬 지도는 마지막 뎁스의 높이 4~40 cm 점을 유지한다. 보라색은 보존된 뎁스 중 현재 라이다와 겹치지 않는 셀이다. 다음 정상 점군은 이전 뎁스 층을 교체한다. 기존 라이다 누적 점과 글로벌 지도 과거 흔적은 남는다. 장면이 바뀌면 과거 장애물이 표시될 수 있다.
- 동일 frame_epoch에서 시간 제한 없이 유지한다. 프로세스 재시작 또는 좌표계 변경 시 초기화한다. 진단용 지도다. 유효한 자세와 라이다가 없으면 업데이트를 중단한다. HOLD는 새 관측이나 주행 가능 판정에 사용하지 않는다.
- NPZ의 depth_stamp_ns는 원래 측정 시각, depth_age_ms는 스캔 기준 경과 시간, depth_points는 보관 점 개수다. health_json의 depth_valid는 새 관측에서만 참이다. diagnostic의 네 번째 열은 새 점 개수로 HOLD에서 0이다. fresh는 최근 최대 100회 발행 중 새 뎁스를 받은 횟수다.
- 카메라 오류 후 재연결을 시도한다. 카메라 재연결 성공 여부는 Jetson에서 확인한다. 원본 영상은 저장하지 않는다.
- 테스트는 프로젝트 루트에서 아래 명령으로 실행한다.

    python -m unittest discover -s perception -p test_depth_hold.py
