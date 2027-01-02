# 검증 결과 및 제한

## 직접 재검증 (제출 로그)
60.0004초, JSONL 6001행, 중복/만료 제외 5988개, 99.7993Hz, age P95 51.129592ms. summary와 일치. 50Hz 진단 출력 기준 충족. 지도 원본 289 Perception +137 Costmap (사용자 시험 출력), 제출 표본 53+43. 제출 96개 모두 team_shadow_odom/585450475/valid=false. 대표 Perception 최대 free 189셀, 대표 Costmap 최대 free 183셀, dynamic 3셀. 표본은 독립적으로 추출되어 일대일 대응을 보장하지 않는다. 원본 289개 전체 분석은 사용자 실행 결과 기준 free 평가 37개, free 포함 232개, 최대 dynamic 3셀. 물리 정확도 검증은 아니다.

## 사용자 실기 보고 및 보존 로그
2Hz 비교 시점 Fusion 4.90Hz, 평균 133.05ms, P95 218.57ms, scan-end→file P95 298.63ms. 1Hz 비교 시점 5.59Hz, 평균 133.33ms, P95 217.04ms, 지연 P95 303.06ms. 이후 보존 status는 별도 시점(2Hz 4.2Hz, 1Hz 5.01Hz). Costmap STALE 반복; 1Hz Costmap status 미수집. LiDAR 약 8Hz, Depth 약 30Hz, LIVE 100% 관측. 상태 출력 99.8Hz는 지도 속도 또는 정확도와 별개. 팀 S4 NumPy replay 사용자 Jetson 결과: 8880행, 4849출력, 동일 시각, 최대 차 5.58e-6, P95 push 4.138ms. Ground truth 정확도는 아님.

## 미완료/실패
- 지도 10~20Hz 목표 미충족; 300ms 만료 발생. 성능 개선은 사용자 요청으로 이번 인계에서 제외.
- 물리 좌표계, 센서/MCU 시각 동기화, epoch 변경 원인, free 공간 및 동적 장애물 정확도, 5~10분 통합 시험 및 disconnect/recovery 검증 미완료.
- Numeric 단일 I/O/명령 통합 및 MPPI 실기 제어 미검증. control_validated=false 유지.
- 외부 모델/SDK/환경 미포함, 신규 장비 설치 검증 미실시. 기존 코드 수정 없음. 예제는 읽기 전용이며 실기 실행 검증하지 않음.
- 원본 지도 전체 및 WASD 전체는 Jetson에 보존; WASD 발췌는 12000행이며 60초 시험과 동시 구간임을 보장하지 않는다.
