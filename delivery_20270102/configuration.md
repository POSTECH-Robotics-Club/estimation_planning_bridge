# 시험 설정
- 기준 60초 시험: `integration_capture_1798891547`, TensorRT H16, Free 최대 2Hz, team-diagnostic, 300ms freshness, 자세 보간 최대 간격 80ms.
- 비교 시험: `team_diagnostic_free1`, Free 최대 1Hz. Costmap 상태 파일 미수집. 최종 기준 재현은 2Hz 사용 (1Hz를 개선 확정값으로 채택하지 않음).
- LiDAR: X4, `/dev/ttyUSB0`, 128000 baud, DTR true, 설정 10Hz/실측 약 8Hz, fusion 유효 거리 0.1~5m, yaw -90°, translation [0.0009,-0.0016,0.265] m.
- Depth: 640×480, 30Hz, translation [0.0255,0.0175,0.0205] m, global timestamp 사용, 실제 시간 정합 미검증. 장애물 높이 0.04~0.4m.
- 지도: 200×200, 0.02m. `br1_quality/costmap.py` 실제 활성 설정: 로봇 0.30×0.30m, margin 0.05m, collision radius 약 0.26213m, inflation radius 0.30m, decay 8. `perception/costmap.py`의 0.381066m와 혼용 금지.
- UKF 외부 profile BR1_2026_11_CANDIDATE, H16 모델/정규화/팀 설정 외부 의존. `bootstrap.py`, `h16.py` 참조.
- 실제 장비 보정값, 펌웨어 commit, 외부 의존성 버전/해시는 추가 인수 필요. 기존 코드는 변경하지 않았다.
