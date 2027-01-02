# BR1 통합 진단 패치
기존 BR1_Integration_Current.tar.gz 기준 변경 파일만 포함. 팀 원본/가중치 및 펌웨어 미포함. 기존 프로세스를 정상 종료하고 백업한 후 ~/BR1_MPPI에 압축 해제. 실제 모터 명령 금지. 

T1: 기존 LiDAR 실행 유지.
T2: cd ~/BR1_MPPI; source .venv_perception/bin/activate; source /opt/ros/humble/setup.bash; python -u scripts/br1_dashboard.py
T3: cd ~/BR1_MPPI; source /opt/ros/humble/setup.bash; python3 -u team_estimation/run.py --backend tensorrt --ros
T4: cd ~/BR1_MPPI; source .venv_perception/bin/activate; source /opt/ros/humble/setup.bash; python -u br1_quality/run_perception_hold.py --live --team-diagnostic --pose-topic /br1/pose_common_diagnostic --output runs/team_diagnostic/perception_stage4.npz --free-hz 2
T5: cd ~/BR1_MPPI; source .venv_perception/bin/activate; python -u br1_quality/run_costmap.py --input runs/team_diagnostic/perception_stage4.npz
T6: cd ~/BR1_MPPI; source /opt/ros/humble/setup.bash; python3 integration/capture.py --seconds 60 --output runs/integration_capture_$(date +%s)

진단 지도 frame_id=team_shadow_odom, 상태와 동일 epoch. odom 정합/차축 기준/물리 자세 검증 전에는 valid/control_ready/pose_transform_valid=false. 공분산 12상태 원본만 유지, 파생 5상태 covariance=null. 기존 global map/dashboard는 새 frame 지원하지 않으므로 기존 지도와 혼용 금지. host_receive_estimate 시계, clock_synchronized=false. CSV flush 20ms, poll 2ms, 진단 토픽 새 결과마다 발행, 기존 preview 10Hz 유지. Free 2Hz 후보 설정, 실제 통로 검증 필요. capture 평균 Hz는 초기 대기 포함, 정상 상태 진입 후 시작 권장. 원본 CSV runs/wasd_*.csv와 capture 폴더, runs/team_diagnostic/quality 함께 보관. 출발·정지·전환 자료는 사용자 보고 기준 planning_team feature/br1-command-generator delivery_20270102 참조, 독립 확인하지 않음. numeric 단일 I/O 통합은 해당 소스 미확보로 변경하지 않음.

검증: 기존 상태 12, 지도 17, 신규 어댑터 4 통과. ROS/TensorRT/실기 미실행. 실제 50Hz, 센서 정합, Free 통로, 동적 장애물 정확도, 명령 통합 미완료.
