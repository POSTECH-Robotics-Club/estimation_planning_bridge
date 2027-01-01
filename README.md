# BR1 실행 매뉴얼



## 0. Jetson_Source 업로드 및 실행 경로 구성 (최초 1회)

Windows의 `C:\estimation_planning_bridge\Jetson_Source` 폴더를 로봇의 Jetson으로 전송한다. 기존 로봇 프로그램을 종료하고 모터가 안전하게 정지한 상태에서 진행한다.

### 0-1. Jetson 계정 및 IP 확인

Jetson 터미널에서 실행한다.

```bash
whoami
hostname -I
```

아래 예시는 `pandora@172.27.58.43` 기준이다. 다른 로봇에서는 실제 계정과 IP로 변경한다.

### 0-2. Windows에서 최신 소스 병합 및 업로드

최신 배포본 `BR1_TEAM_UKF_CNN_RELEASE_20270102.zip`에는 기존 README 업데이트, 실제 팀 H16 CNN/UKF 런타임, 검증 기록 및 Jetson용 동일 소스가 포함된다. 기존 제어 및 센서 코드를 덮어쓰지 않는다.

Windows PowerShell에서 실행한다.

```powershell
cd C:\estimation_planning_bridge
Expand-Archive "$HOME\Downloads\BR1_TEAM_UKF_CNN_RELEASE_20270102.zip" -DestinationPath . -Force
Test-Path .\BR1\team_estimation\h16.py
Test-Path .\Jetson_Source\BR1_MPPI\team_estimation\run.py
```

기존 Jetson에 최신 UKF/CNN만 추가하는 경우 (권장):

```powershell
scp -r .\Jetson_Source\BR1_MPPI\team_estimation pandora@172.27.58.43:~/BR1_MPPI/
```

위 방식은 기존 Dashboard, STM32, LiDAR, Perception 코드 및 설정을 수정하지 않는다. 단일 패키지를 복사했다면 0-4로 이동한다.

새 로봇에 전체 소스 배포가 필요한 경우 아래 명령 후 0-3으로 진행한다.

```powershell
cd C:\estimation_planning_bridge
scp -r .\Jetson_Source pandora@172.27.58.43:~/
ssh pandora@172.27.58.43
```

### 0-3. Jetson에서 기존 코드 백업 및 실행 경로에 복사

SSH 접속 후 Jetson 터미널에서 실행한다.

```bash
cd ~
ls -l ~/Jetson_Source
```

`BR1_MPPI`, `ros2_br1_test/src`, `ydlidar_br1_test`가 모두 있는지 확인한 후 아래 명령을 실행한다.

```bash
bash <<'SH'
set -e
cd "$HOME"
for d in BR1_MPPI ros2_br1_test/src ydlidar_br1_test; do
    test -d "$HOME/Jetson_Source/$d" || { echo "Missing: $d"; exit 1; }
done
stamp=$(date +%Y%m%d_%H%M%S)
for d in BR1_MPPI ros2_br1_test ydlidar_br1_test; do
    if [ -d "$d" ]; then
        cp -a "$d" "${d}_backup_${stamp}"
    fi
done
mkdir -p ~/BR1_MPPI ~/ros2_br1_test/src ~/ydlidar_br1_test
cp -a ~/Jetson_Source/BR1_MPPI/. ~/BR1_MPPI/
cp -a ~/Jetson_Source/ros2_br1_test/src/. ~/ros2_br1_test/src/
cp -a ~/Jetson_Source/ydlidar_br1_test/. ~/ydlidar_br1_test/
SH
```

### 0-4. 실행 환경 확인

```bash
ls /opt/ros/humble
ls ~/BR1_MPPI/.venv_perception/bin/python
ls ~/ros2_br1_test/install/local_setup.bash
ls -l /dev/serial/by-id/
ls ~/BR1_MPPI/team_estimation/run.py
python3 -c "import numpy, scipy; print('numerical libraries OK')"
command -v cc
```

`Jetson_Source`는 소스코드 백업이므로 Python 가상환경 및 빌드 결과물은 포함되지 않을 수 있다. 새로운 Jetson에서는 ROS2 Humble, Python 의존성, RealSense SDK 및 수정된 YDLIDAR SDK/ROS2 드라이버의 설치·재빌드가 필요하다. 기존 빌드가 있더라도 최신 SDK 수정 사항이 반영되었는지 확인한다. STM32 BR25 v4 통신 및 WASD 프로토콜, 시리얼 포트와 센서 장착 파라미터의 호환성을 확인한 후 아래 실행 절차를 진행한다. 최초 T2 실행은 측정 전용 모드로 검증한다.

---

## 1. 실행 환경

- Jetson Orin NX / Ubuntu / ROS2 Humble
- STM32 / ODrive S1 / YDLiDAR X4 / Intel RealSense D435i
- Jetson: `~/BR1_MPPI`
- Windows: `C:\estimation_planning_bridge`

## 2. Jetson 접속

Windows PowerShell에서 터미널 1~6, 8, 9를 각각 열고 접속한다.

```powershell
ssh pandora@172.27.58.43
```

## 3. Terminal 1 — LiDAR

```bash
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash

ros2 run ydlidar_ros2_driver ydlidar_ros2_driver_node --ros-args --params-file "$HOME/BR1_MPPI/config/X4_dtr_on.yaml"
```

정상 메시지: `[BR1] Starting motor before scan command`, `Lidar has started!`

## 4. Terminal 2 — 기존 Dashboard / 상태 수집

기존 `br1_dashboard.py`를 단독 실행한다. 이전 `ukf_cnn_state.run --live` 또는 다른 시리얼 점유 프로세스와 중복 실행하지 않는다.

```bash
pgrep -af 'br1_dashboard.py|ukf_cnn_state|team_estimation/run.py'
sudo fuser -v /dev/ttyACM0
```

기존 프로세스가 없다면 측정 전용으로 실행한다 (우선 권장).

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
python -u scripts/br1_dashboard.py
```

WASD 수동 제어는 기존 밸런싱 정상 확인 및 안전 확보 후에만, 위 명령의 마지막 줄을 다음으로 대체한다. 두 모드를 동시에 실행하지 않는다.

```bash
python -u scripts/br1_dashboard.py --drive
```

T2는 기존 `/br1/pose` 발행 및 `runs/wasd_*.csv` 기록을 담당한다. T8은 최신 CSV를 읽어 팀 UKF/CNN 상태를 독립 추정한다. T2의 CSV 기록 기능을 끄지 않는다. 측정 전용 모드는 WASD 송신을 하지 않지만 STM32 밸런싱 또는 토크까지 해제하는 기능은 아니다.

<img width="1413" height="665" alt="image" src="https://github.com/user-attachments/assets/093941cd-ffb5-4cbb-8550-29d5a6d3c813" />

## 5. Terminal 3 — 기존 Pose Monitor (선택)

```bash
source /opt/ros/humble/setup.bash
ros2 topic hz /br1/pose
```

T3는 구독 및 확인용이며 Pose 발행은 T2가 담당한다.

## 6. Terminal 4 — Perception Fusion

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate
source /opt/ros/humble/setup.bash
source ~/ros2_br1_test/install/local_setup.bash

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python -u br1_quality/run_perception_hold.py --live --pose-topic /br1/pose --no-free
```

LiDAR 및 Depth 수집, 자세 보정, Occupancy Grid, Depth HOLD, 동적 장애물 추적(최신 버전 필요). UKF/CNN 좌표 정합 검증 전에는 기존 `/br1/pose`를 유지한다.

## 7. Terminal 5 — Costmap

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python -u br1_quality/run_costmap.py
```


## 8. Terminal 6 — Costmap Dashboard

```bash
cd ~/BR1_MPPI
source .venv_perception/bin/activate

python -u br1_quality/costmap_dashboard_hold.py

```
<img width="503" height="838" alt="image" src="https://github.com/user-attachments/assets/c3dfa93a-c4bb-42f2-8161-ad9b6f8ba598" />


## 9. Terminal 7 — SSH Port Forwarding

Windows PowerShell에서 실행한다. 기존 터널과 중복 실행하지 않는다.

```powershell
ssh -N -o ExitOnForwardFailure=yes `
-L 8765:127.0.0.1:8765 `
-L 8769:127.0.0.1:8769 `
pandora@172.27.58.43
```

| Dashboard | 접속 주소 |
|---|---|
| State Estimation / WASD | Terminal 2에 출력된 토큰 포함 전체 주소 |
| Costmap | http://127.0.0.1:8769/ |

### WASD 활성화

안전하게 로봇을 지지하고 B1으로 밸런싱 활성화 후 READY를 확인한다. `--drive`로 실행한 경우에만 브라우저에서 ARM을 누르고 주변 공간을 확보하여 짧게 WASD를 시험한다. Space/Esc는 이동 명령 정지이며 모터 토크 해제와 다르다.

## 10. 전체 시스템 구조 및 추가 터미널

### Terminal 8 — 팀 UKF + CNN (실제 H16 모델)

T2가 최신 CSV를 기록하고 로봇을 안전하게 정지시킨 상태에서 실행한다. 기존 팀 C 가속 UKF 및 학습된 H16 CNN을 재사용한다. 새로 CNN을 학습할 필요는 없다.

먼저 TensorRT 엔진과 가중치 parity 확인:

```bash
cd ~/BR1_MPPI
source /opt/ros/humble/setup.bash
python3 team_estimation/h16.py --backend tensorrt
```

`H16 PARITY PASS` 확인 후:

```bash
nice -n 10 python3 -u team_estimation/run.py --backend tensorrt --ros
```

TensorRT 모듈이 있는 Python 환경을 사용한다. 엔진 호환성 문제 시 이전 T8을 종료한 후, 검증용으로만 `--backend numpy`로 변경할 수 있다. 두 인스턴스를 동시에 실행하지 않는다. 최초 정지 보정 및 CNN 이력 축적 시간이 필요하다. 팀 모델 세부 사항은 `BR1/team_estimation/README.md` 참고.

### Terminal 9 — UKF/CNN Monitor

```bash
source /opt/ros/humble/setup.bash
ros2 topic echo /br1/pose_ukf_cnn_team std_msgs/msg/String --once --full-length
ros2 topic hz /br1/pose_ukf_cnn_team
```

| 확인 항목 | 정상 추정 후보 |
|---|---|
| reason | OK_SHADOW_CNN |
| cnn_status | APPLIED |
| cnn_calls, cnn_outputs | 지속 증가 |
| estimate_valid, candidate_valid | true |
| candidate_mppi_state | [x, y, yaw, v, omega] |
| covariance_12 | 12×12 |
| mppi_state | null (의도적) |
| valid, control_ready, pose_transform_valid | false (의도적) |

내부 필터 출력 목표 100Hz, ROS2 상태 미리보기 목표 10Hz. 실제 주파수는 위 명령으로 측정한다. 기존 odom과 구분된 `team_shadow_odom` 좌표계이며, 현재는 MPPI/Perception에 새 추정값을 직접 연결하지 않는다.

```mermaid
flowchart TD
    STM32[STM32 / IMU / Encoder / Torque] --> T2[Terminal 2: 기존 Dashboard]
    T2 --> Pose["/br1/pose"]
    Pose --> T3[Terminal 3: Pose Monitor]
    Pose --> T4[Terminal 4: Perception Fusion]
    T2 --> CSV["runs/wasd_*.csv"]
    CSV --> T8[Terminal 8: 팀 UKF + H16 CNN]
    T8 --> UKF["/br1/pose_ukf_cnn_team"]
    UKF --> T9[Terminal 9: UKF/CNN Monitor]
    T1[Terminal 1: LiDAR] --> T4
    Depth[Depth Camera] --> T4
    T4 --> T5[Terminal 5: Costmap]
    T5 --> T6[Terminal 6: Costmap Dashboard]
    T2 --> T7[Terminal 7: SSH Tunnel]
    T6 --> T7
    T7 --> Browser[Windows Browser: 8765 / 8769]
    UKF -. 좌표 및 지연 검증 후 .-> MPPI[외부 MPPI: 별도 개발]
    T5 -. 검증 후 .-> MPPI
```

## 11. 오류 확인

### LiDAR 및 Pose 수신

```bash
source /opt/ros/humble/setup.bash
ros2 topic list
timeout 5s ros2 topic hz /scan
timeout 5s ros2 topic hz /br1/pose
timeout 5s ros2 topic hz /br1/pose_ukf_cnn_team
ros2 topic info /br1/pose_ukf_cnn_team --verbose
```

### CSV 갱신

```bash
cd ~/BR1_MPPI
CSV="$(ls -t runs/wasd_*.csv | head -n 1)"
watch -n 1 "wc -l '$CSV'; ls -lh '$CSV'"
```

CSV 크기가 증가하지 않으면 Terminal 2의 STM32 수신 상태부터 확인한다. CSV는 T8의 실제 입력이므로 기록을 끄면 안 된다. T8은 최신 세션과 파일 회전을 자동 추적한다. `CSV_TIMEOUT`과 `rows=0`이면 T2 실행 및 파일 갱신 여부를 확인한다. `STANDSTILL_ZERO_WAIT`이면 정지 보정이 끝날 때까지 기다린다.

UKF 출력의 `filter_segment`가 반복 증가하면 센서 유효성, 패킷 손실 및 `reason`을 확인한다. 오래된 행은 제외되며 데이터 시간 간격, MCU 유효성 등에 따라 필터가 초기화될 수 있다. Publisher count는 1이어야 한다. 안전 검증을 우회하지 않는다.

### STM32 연결

```bash
ls -l /dev/ttyACM*
sudo fuser -v /dev/ttyACM0
```

### Jetson 연산 부하

```bash
tegrastats --interval 1000
```

```bash
top -c
```

## 12. 종료 순서

로봇을 안전하게 정지시키고 지지한 상태에서 각 터미널을 Ctrl+C로 종료한다.

Terminal 9 → 8 → 6 → 5 → 4 → 3 → 2 → 1 → 7

Dashboard 종료만으로 STM32 밸런싱이나 모터 토크가 해제되지는 않으므로 별도로 확인한다.

## 13. 현재 개발 상태 (2027-01-02)

| 항목 | 상태 |
|---|---|
| LiDAR 드라이버 수정 및 실제 작동 | 확인 완료 (이전 실험) |
| WASD 및 기본 상태 측정 | 구현 및 이전 실기 확인 |
| LiDAR/Depth 자세 보정, Local/Global Costmap | 구현 및 이전 실기 표시 확인 |
| 동적 장애물 추적 및 예측 | 구현, 실기 정량 검증 미완료 |
| 팀 UKF 12상태 및 실제 H16 CNN 가중치 결합 | 실제 Jetson 추론 확인 |
| TensorRT 추론 및 MPPI 상태 벡터 후보 생성 | 실제 Jetson 확인 |
| 기존 odom과 팀 좌표계 일치, 실시간 지연 및 정확도 | 검증 필요 |
| MPPI 제어기, 자동 모터 명령 송신 | 별도 개발 (미포함) |
| 새로운 로봇 전체 시스템 재현성 | 검증 필요 |

기존 밸런싱, WASD 및 센서 제어 코드는 이번 UKF/CNN 패키지에서 변경하지 않았다. 기존 밸런싱 안정성 문제의 원인 및 복구 여부는 별도 담당팀 확인이 필요하다.

### 13-1. 팀 UKF/CNN 실기 작동 기록

2027-01-02 사용자 제공 Jetson ROS2 단일 상태 메시지 기준:

| 검증 지표 | 값 |
|---|---:|
| reason / cnn_status | OK_SHADOW_CNN / APPLIED |
| backend | tensorrt |
| 처리된 입력 행 | 21,790 |
| CNN 추론 횟수 | 10,235 |
| UKF/CNN 보정 출력 | 10,213 |
| 오래된 입력 제외 행 | 2,970 |
| 처리 시간 P95 | 6.46 ms |
| 관측 source lag | 20.916 ms |
| 해당 출력의 추정 데이터 age | 62.37 ms |

PC에서 팀 S4 실험 데이터와 비교했을 때 4,849개 출력 시각 일치, 12상태 최대 절대 차 약 5.31e-6. 실기 단일 상태 메시지의 누적 카운터와 시간 지표는 확인됐으나 실제 ROS 발행 주파수, 정확도 및 제어 안정성을 보증하지 않는다. 기존 CSV 전달과 관측 lag가 있으므로 제어용 실시간 스트림으로 승인되지 않았다.

상세 실험 근거는 `BR1/team_estimation/evidence/`에 포함한다. 전체 원본 160 MB 압축과 반복 실험 로그는 배포본에 넣지 않는다.

## 14. GitHub 업로드

Windows PowerShell에서 실행한다. ZIP을 0-2 방식으로 해제한 후 저장소 루트 README와 PC/Jetson용 팀 런타임만 추가한다.

```powershell
cd C:\estimation_planning_bridge
git status
git remote -v
git add -- README.md BR1/team_estimation Jetson_Source/BR1_MPPI/team_estimation
git status --short
```

모델의 `.npz` 및 `.plan`이 기존 ignore 규칙에 의해 빠지지 않았는지 확인한다. 누락된 경우 아래처럼 해당 파일만 강제 추가한다.

```powershell
$roots = @("BR1/team_estimation", "Jetson_Source/BR1_MPPI/team_estimation")
foreach ($r in $roots) {
    git add -f -- "$r/vendor/cnn/cnn_h16_weights.npz" "$r/vendor/cnn/cnn_h16_parity.npz" "$r/vendor/cnn/cnn_h16_fp32.plan" "$r/vendor/live/code/cnn_norm.npz"
}
git diff --cached --stat
git status --short
```

스테이징된 파일이 위 업데이트 대상만인지 확인하고 commit/push 한다.

```powershell
git commit -m "Integrate verified team UKF-CNN and update execution manual"
git pull --rebase origin main
git push origin main
```

rebase 충돌 발생 시 해결 후 `git rebase --continue` 실행, 완료된 뒤 push한다. 팀원 변경을 삭제하거나 force push 하지 않는다. 팀 원본 압축, 별도 clone, runs CSV 로그, 가상환경 및 대용량 빌드 결과물은 커밋하지 않는다.
