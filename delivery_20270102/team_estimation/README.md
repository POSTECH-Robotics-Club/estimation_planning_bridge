# BR1 팀 UKF + CNN 상태 추정 (MPPI 이전 단계)

## 1. 사용 모델

- 원본: 2026-12-26 `br1_live2_20261226` + 2026-12-15 `br1_latency_20261215` 소스 및 학습된 H16 모델.
- 12상태 UKF, C 가속 커널, 팀 Q/R, IMU/엔코더 시간 순서 및 토크 7 ms 지연, 10 ms CNN residual, 중력 기울기·슬립·gyro bias 추정, 기존 팀 경사 보정과 위치 계산.
- H16: 10 ms 간격 16×8 IMU/엔코더 이력, 8차원 토크 context, 가속도 잔차 3축 (forward, pitch, yaw). 팀 가중치와 정규화 파일, TensorRT plan 및 parity 데이터를 그대로 포함.
- 11월 v4의 32×10 CNN은 별도 시뮬레이션 smoke 모델이므로 혼합하지 않음.
- 기존 STM32, ODrive, WASD, LiDAR, perception 코드는 덮어쓰지 않는다. MPPI 알고리즘 및 모터 송신도 없다.
- `vendor/report`는 팀의 의존 모듈 및 오프라인 참고 소스 보존용이다. 직접 실행할 필요 없음.

## 2. PC → Jetson 배포

Windows에서 ZIP을 풀 때 기존 `C:\estimation_planning_bridge\BR1`에 **team_estimation 폴더만** 추가한다. 예: 다운로드 폴더에서 압축 풀기.

PowerShell:
```powershell
cd C:\estimation_planning_bridge
Expand-Archive "$HOME\Downloads\BR1_TEAM_UKF_CNN.zip" -DestinationPath . -Force
scp -r .\BR1\team_estimation pandora@172.27.58.43:~/BR1_MPPI/
```

Jetson에서 확인:
```bash
cd ~/BR1_MPPI
ls team_estimation
python3 -c "import numpy, scipy; print('numerical libraries OK')"
command -v cc
```

TensorRT는 기존 Jetson 시스템 Python을 사용한다. 필요한 패키지가 기존 환경에 없으면 로봇 담당팀과 확인 후 설치한다. CUDA/TensorRT 버전 차이로 plan 로드 실패 시 우선 NumPy 검증 모드 사용 (TensorRT의 모델별 엔진 재빌드는 담당팀 확인).

## 3. 터미널 2: 기존 상태 모니터 / 수동 WASD

기존 코드 그대로 실행. 밸런싱에 이상이 있으면 먼저 담당팀의 정상 구동 확인을 받고 진행한다. 진단만 할 경우 --drive 생략.

```bash
cd ~/BR1_MPPI
python3 -u scripts/br1_dashboard.py --drive
```

터미널 1, 3~7의 LiDAR, pose, 융합, costmap 실행 방식은 그대로. 기존 `/br1/pose`는 덮어쓰지 않음. 이 단계가 CSV 파일을 기록해야 한다 (기본 200Hz 기록, 기존 코드의 CSV 출력 옵션을 끄지 않음).

## 4. 터미널 8: 팀 모델 검증 및 실행

```bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
python3 team_estimation/h16.py --backend tensorrt
```

H16 PARITY PASS 확인 후, 기존 dashboard가 정상적으로 측정 중이고 로봇을 정지 상태로 유지한 채 시작.

```bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
nice -n 10 python3 -u team_estimation/run.py --backend tensorrt --ros
```

TensorRT가 로드되지 않을 때만 별도로 NumPy 실행 (이전 프로세스 Ctrl+C).
```bash
nice -n 10 python3 -u team_estimation/run.py --backend numpy --ros
```

한 번에 한 estimator 프로세스만 실행. 초기 약 10초 정지 보정 (팀 원래 절차). 실제 모델의 history가 쌓이면 `OK_SHADOW_CNN` / `APPLIED`로 출력. 기존 dashboard를 재시작할 경우 새 CSV 파일부터 자동 추적 및 새 frame_epoch. 파일이 회전해도 같은 세션은 가능한 한 유지. 타임스탬프가 오래되거나 MCU가 inactive면 정상 추정으로 표시하지 않음.

## 5. 터미널 9: 출력 검사

```bash
source /opt/ros/humble/setup.bash
ros2 topic echo /br1/pose_ukf_cnn_team std_msgs/msg/String --once --full-length
```

```bash
cd ~/BR1_MPPI
watch -n 1 'python3 -c '"'"'import json; d=json.load(open("runs/team_ukf_cnn_latest.json")); print({k:d.get(k) for k in ["reason","cnn_status","cnn_calls","cnn_outputs","candidate_valid","candidate_mppi_state","age_ms","processing_p95_ms","control_ready","frame_epoch"]})'"'"''
```

| 확인 항목 | 정상 후보 |
|---|---|
| reason | OK_SHADOW_CNN |
| cnn_status | APPLIED |
| cnn_calls, cnn_outputs | 증가 |
| candidate_valid | true |
| candidate_mppi_state | [x, y, yaw, v, omega] |
| covariance_12 | 12×12 |
| control_ready, valid, pose_transform_valid | false (의도적으로 제어/맵에 미연결) |

대기 이유: `STANDSTILL_ZERO_WAIT` (정지 보정), `UKF_ONLY_HISTORY_WAIT` (CNN 이력), `CSV_TIMEOUT` (dashboard/CSV), `MCU_STATE_INVALID` (하드웨어 상태 invalid), 팀 내부 fault (시간·입력·센서 검증). 문제를 숨기지 않고 상태를 확인한다.

## 6. 실험 근거 및 한계

팀 S4 CSV 및 팀 offline reference와 비교 (이번 PC 환경):
- UKF+CNN: 원본 8,880행 / 출력 4,849개 / 출력 시각 정확히 일치 / 최대 상태 차 5.31e-6 / 실제 모델 호출 4,834회.
- UKF: 출력 4,849개 / 최대 상태 차 7.73e-6.
- NumPy H16 parity 64개 최대 절대 오차 3.34e-6 (정규화 네트워크 출력).
- 팀 기록은 Jetson에서 UKF+CNN fast 평균 push 1.94ms(S4), CNN 단독 100Hz 평균 약 0.404ms. 원본 기록은 evidence/에 포함.
- 현재 통합은 로봇 직접 시험 전 단계. 기존 recorder의 약 200ms flush 지연, UKF의 20ms 이상 관측 lag 및 추가 연산 지연이 있음. 최신 CSV를 읽지만 실제 제어용 실시간 스트림으로 사용하지 않는다. ROS 상태는 10Hz 미리보기, 내부 필터는 100Hz 출력.
- 팀 frame/sign, 현재 로봇의 보정과 odom 정렬, 지연 측정·안정성 확인 전에는 `candidate_mppi_state`를 제어 입력으로 사용하지 않는다. 팀 위치는 wheel travel 기반이며 경사면 거리/슬립 한계가 있어 원래 odom과 독립. 반드시 `team_shadow_odom`으로 구분.
- TensorRT plan은 제공된 장비용이다. 다른 보드/버전에서 호환성과 성능 검증이 필요하다.
- 기존 밸런싱을 복구하거나 제어 파라미터를 변경하는 코드는 포함하지 않는다.

## 7. 팀 실험 재현 (선택)

원본 사용자 제공 압축의 경로 예:
```bash
cd ~/BR1_MPPI
python3 team_estimation/tests/replay_check.py ~/br1_live2_20261226/ref/csv/S4.csv ~/br1_live2_20261226/ref/S4-cnn-torque1.npz --backend numpy
python3 team_estimation/tests/replay_check.py ~/br1_live2_20261226/ref/csv/S4.csv ~/br1_live2_20261226/ref/S4-torque1_live.npz --arm ukf
python3 team_estimation/tests/live_adapter_check.py ~/br1_live2_20261226/ref/csv/S4.csv
```

## 8. GitHub에 추가할 경우

PowerShell (기존 git 저장소에서, 다른 팀 파일/README 변경 없음):
```powershell
cd C:\estimation_planning_bridge
git add BR1/team_estimation
git commit -m "Integrate team December UKF-CNN shadow estimator"
git pull --rebase origin main
git push
```

충돌 시 rebase를 해결하기 전 push하지 않는다. 저장소에는 전체 160MB 원본 압축 및 runs/를 추가하지 않는다.
