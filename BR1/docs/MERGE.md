# 세 폴더 통합 기록

| 자료 | 판단과 반영 내용 |
|---|---|
| estimation_planning_bridge.rar | 저장소 구조 유지. .git 복사 제외. 루트의 잘못 생성된 Git 출력 파일은 소스에서 제외 |
| BR1_RELEASE.rar | 저장소와 공통인 파일은 바이트 단위로 동일. 지도 검토, 문서, 단위 시험 및 예제 유지 |
| BR1.rar | 전용 costmap.py, run_costmap.py, csv_pose_adapter.py, fusion_dashboard.py 복구. --no-camera가 있는 br1_dashboard.py 선택. 자세 다섯 필드를 명시한 run_perception.py 선택 |

## 통합 중 변경 사항

- costmap.py에 누락된 NumPy import를 추가했다. 실제 PC 파일의 외곽 반경 0.30 m를 유지했다. 로봇 0.30×0.30 m 및 여유 0.05 m 기준 명목 충돌 반경은 약 0.262 m다. 셀 면적 보정을 위해 거리장에서 셀 대각선 절반을 뺀다.
- 기존 br1_map_review.py의 History를 global_mapping.py로 분리했다. 로컬 PNG와 브라우저가 같은 비용 계산을 사용한다. 기존 누적 원리와 epoch 초기화 동작을 유지했다.
- 세 압축본에 없던 costmap_dashboard.py와 maps.html을 새로 작성했다. 과거 Jetson 서버 원본과 동일하다고 볼 수 없다. 브라우저는 로컬 4개 보기 및 전체 이력을 제공한다. 실측은 run_costmap.py의 결과를 읽는다. 대시보드가 샘플링한 프레임만 누적한다.
- 가상환경, Git 메타데이터, 캐시를 제외했다. 원본 간 차이 및 수정 전 파일은 배포 ZIP의 private에 있다. 기존 PC 로그 및 팀 데이터도 Git 저장소 밖에 둔다.
- 예전 독립 매핑 도구의 config.json과 config/costmap.yaml은 다른 프로그램용이므로 0.50 m를 유지했다. 위험 반경을 장비 제어의 안전 기준으로 사용하지 않는다.
- 현재 PC 기준으로 정리했다. 기존 Jetson에서 사용한 최신 버전, SDK 패치, 실제 주행 결과는 별도로 비교해야 한다. SDK 재설치나 Jetson 일괄 덮어쓰기는 하지 않는다.

## 이후 작업

이전 폴더에서 다시 복사하지 않는다. BR1에서 변경 후 오프라인 시험을 수행하고 저장소에서 git status와 git diff를 점검한다. 기존 UPDATE_EXISTING.ps1은 구버전용이므로 실행하지 않는다. 실험 중 물체가 없어졌을 때 자동 소거, 실측 Free 검증, 시간 동기화, 동적 장애물 추적, MPPI 주행 통합은 남아 있다.
