# HLC 진단 입력 인터페이스

## 상태
ROS2 `std_msgs/msg/String`, JSON `/br1/pose_common_diagnostic` (새 결과마다 발행). `/br1/pose_ukf_cnn_team`은 별도 10Hz 원본 미리보기. `candidate_mppi_state` = [x(m), y(m), yaw(rad), v(m/s), omega(rad/s)]. `x,y,yaw,v,omega`는 동일 후보의 개별 필드. `roll,pitch`는 dashboard 자세 보간(rad). `state_12` 및 `covariance_12`는 팀 원본이며 파생 5상태 공분산은 null. `stamp_ns`는 host_receive_estimate, `sequence`, `frame_id`, `frame_epoch`를 함께 사용한다. `clock_synchronized=false`이며 물리적 시간 정합 미검증. `diagnostic_pose_valid`, `estimate_valid`, `candidate_valid`는 진단 후보 유효성만 의미한다. `valid`, `control_ready`, `pose_transform_valid`는 false, `mppi_state=null`. 실제 제어 금지.

## 지도
`runs/team_diagnostic/perception_stage4.npz`, `perception_costmap.npz` (동일 폴더). NumPy allow_pickle=False. 200×200, 0.02m, 4×4m. `occupancy` int8 [row=y,col=x], -1 unknown, 0 free, 100 occupied. `origin_x/y` 하단 모서리, `origin_yaw` 0. `age_ms` uint16, 65535 미관측/포화, `observation_mask` bit 값 1 LiDAR, 2 depth, 4 free, 8 retained. `dynamic_id` int32 -1 라벨 없음. `tracks_json`, `health_json` JSON 문자열. Costmap `planning_cost` uint8: 253 collision, 254 occupied, 255 unknown, 1~252 inflation, 0 free cost; unknown을 통과 가능으로 취급하지 않는다. `distance_field` m. `free_height_mask`는 해당 프레임의 높이별 관측 증거이며 `height_mask_evaluated`와 함께 해석. `depth_mode` LIVE/HOLD/WAIT 구분.

## 결합 및 제한
상태와 지도 모두 team_shadow_odom, 동일 frame_epoch만 결합한다. 지도 stamp는 스캔 종료 기준, 상태 stamp는 추정 측정 시각 후보. 수신 시각이 아닌 stamp로 비교한다. epoch 변경 시 상태/지도 캐시 폐기. 300ms 초과/미래 데이터 거부, 실제 제어용 valid가 false이면 제어 입력 거부. 진단 예제는 명령을 발행하지 않는다. 좌표축 의도는 +X 전방,+Y 좌측,+Z 상방, yaw 좌회전 양수이나 실물 차축/부호/외부 기준 정합은 미검증. 공통 이름만으로 물리 정합을 보장하지 않는다. Numeric 명령 프로토콜 및 단일 I/O 통합은 본 자료 범위 밖/미확인.
