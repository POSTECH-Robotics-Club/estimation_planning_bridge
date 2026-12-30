# Stage 8 통합 진단판 (주행 금지)
Windows 프로젝트 루트에서 `.\.venv\Scripts\python.exe perception\stage8.py --frames 20` 실행. 기존 Stage 1~7 유지. Stage 8은 가상 센서 -> Stage 6 -> Stage 7 codec -> NPZ 연결이며 실제 TCP 및 ROS2 live 통합은 별도다. 실제 로봇 제어 명령 없음. valid=false 유지. 20 프레임 측정은 stage8_report.json 참고. 10 Hz 연산 목표 미달; ray sampling 최적화 필요.

## 명세서 검증 체크리스트
| 항목 | 실물 시험 | 현재 상태 |
|---|---|---|
| P01 | 전방/좌측 장애물 및 row-major 확인 | 부분 단위 시험 |
| P02 | 전진/회전 중 고정 장애물 위치 및 속도 오차 | 미검증 |
| P03 | 5/10/20/30/40cm 박스, 사각지대 | 낮은 장애물 모의 시험만 |
| P04 | 허용 pitch 범위, 바닥 오검출 및 위치 오차 | 부분 모의 시험 |
| P05 | Min-Z 진입 후 점유 유지 | 누락 단위 시험만 |
| P06 | 회전 후 age 및 점유 유지 | 미검증 |
| P07 | 일정 속도 장애물 ID, 속도, 반경 | tracker 단위 시험만 |
| P08 | 가려짐 및 재등장 | coasting 단위 시험만 |
| P09 | rolling origin 및 월드 위치 | 단위 시험 |
| P10 | 센서/TF 단절, stale, reset | 부분 단위 시험 |
| P11 | 정상 빈 목록 vs invalid | 미검증 |
| P12 | 동적 장애물과 벽 중첩 | 모의 oracle 시험만 |

실물 재연결: 로봇 지지 및 모터 구동 금지 상태에서 기존 LiDAR 드라이버 실행, /scan 확인, 팀원 pose publisher의 공통 시각/좌표 검증, RealSense 단독 점유 확인 후 run_perception.py --live 실행. Stage 4 live는 Stage 6/7과 아직 연결되지 않음. 장착 yaw -90도 및 extrinsics 실측 필요. 실제 Free 판정, Dynamic ID, watchdog, 재연결, 시간 동기화, 실제 센서 TCP 발행 및 P01~P12 검증 완료 전 주행 금지. 기존 Jetson SDK 수정본 별도 백업 필요.
