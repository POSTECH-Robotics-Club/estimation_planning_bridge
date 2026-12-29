# 이전 독립 LiDAR 도구 안내

현재 배포판은 [README](README.md)부터 확인한다. 팀 로그는 별도다.

## 2. 가상 지도 시험 (로봇 불필요)

기존 .venv가 있으면 그대로 사용합니다. 없다면 Python 3.12 설치 후 아래 두 줄을 실행합니다.
```powershell
cd C:\BR1
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

실행:
```powershell
cd C:\BR1
.\.venv\Scripts\python.exe BR1_LIDAR_MAPPING\br1_mapping.py demo --calibration
```
브라우저 http://127.0.0.1:8766, 원본의 왼쪽(센서 +90°) 장애물이 보정 후 정면으로 표시되는지 확인합니다. 종료는 Ctrl+C.
기본 -90°는 현장 관찰에 따른 교정값이며 실제 장착 방향은 다음 실험에서 확인합니다.

일반 가상 장애물: `demo`. 팀 실측 로그 재생:
```powershell
.\.venv\Scripts\python.exe BR1_LIDAR_MAPPING\br1_mapping.py replay BR1_LIDAR_MAPPING\team_data.zip
```
`BR1_LIDAR_MAPPING/README.md`에 세부 좌표계, 비용/격자/NPZ 필드와 Jetson 실행을 정리했습니다.

## 3. Jetson (추후 재연결)
- 기존 ~/BR1_MPPI를 보존하고 필요한 소스만 백업/비교 후 복사합니다.
- Ubuntu ROS2 Humble 시스템 Python과 기존 RealSense SDK, 수정 LiDAR SDK 설치본은 보존합니다.
- README.md: 측정, WASD, Depth, 텍스트 측정, GitHub 업로드.
- jetson_lidar_recovery/README.md: X4 DTR, 수정 SDK 환경 및 향후 실제 파일 백업.
- 모터/센서 오류 해결 및 실제 방향 검증 전에 주행하지 않습니다. 지도는 진단용이며 자동 제동이 아닙니다.
- 동일 /dev/ttyACM0 포트를 여러 프로그램이 동시에 열지 않습니다.

이 통합본은 PC/Jetson의 현재 디스크를 직접 복사한 완전한 백업은 아닙니다. 실험 로그, 개인 환경, .git/.venv, Jetson 시스템 설치 파일과 펌웨어는 포함하지 않습니다. 기존 독립 가상 지도 데모인 mapping_replay, random_mapping, mobile_mapping은 원본 그대로 보존했습니다. 최신 지도 검증에는 BR1_LIDAR_MAPPING을 사용하십시오. team_data.zip은 이전 제공된 팀 실측 예제이므로 공개 GitHub 업로드 전 공유 권한을 확인하십시오.
