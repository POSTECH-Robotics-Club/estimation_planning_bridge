# BR1 실시간 상태 측정과 WASD 주행

Jetson에서 `br1_dashboard.py`를 실행하고 노트북 브라우저에서 로봇의 자세, 위치, 바퀴 속도, 모터 토크, RealSense 중앙 깊이를 확인합니다. **처음 실행할 때는 측정 전용 모드**를 사용합니다. 두 모드 모두 CSV를 자동 저장합니다.

| 목적 | Jetson에서 실행할 명령 | 주행 입력 |
|---|---|---|
| 측정값만 확인하고 저장 | `python3 scripts/br1_dashboard.py` | 비활성화 |
| 측정하며 수동 주행 | `python3 scripts/br1_dashboard.py --drive` | 화면에서 별도 허용 |

> [!WARNING]
> 주행 중에는 **키를 떼어도 계속 움직입니다.** Space 또는 Esc로 주행 입력을 해제합니다. STM32의 밸런싱은 계속됩니다. RealSense는 중앙 거리만 표시하며 장애물을 감지해 자동으로 멈추지 않습니다.

## 1. 노트북에서 Jetson 접속

아래 예시는 Windows의 프로젝트 폴더가 `C:\BR1`, Jetson의 실행 폴더가 `~/BR1_MPPI`인 환경을 기준으로 합니다. Jetson에 프로그램이 없다면 먼저 [최초 설치](#setup)를 진행합니다.

**Windows PowerShell**에서 노트북과 Jetson이 같은 네트워크에 연결되어 있는지 확인한 뒤 실행합니다. IP가 바뀌었다면 첫 줄을 수정합니다.

```powershell
$JetsonIP = "172.27.58.43"
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 pandora@$JetsonIP
```

로그인 후 `pandora@Pandora:~$`가 보이면 **Jetson 터미널**에서 실행합니다.

```bash
cd ~/BR1_MPPI
```

아래 두 모드 중 하나만 실행합니다. 대시보드 하나로 측정과 저장이 가능합니다. `br1_diag.py`, `br1_state.py`, 이전 WASD 프로그램은 같은 시리얼 포트와 UDP 포트를 사용하므로 동시에 실행하지 않습니다.

## 2. 측정값만 보기

**Jetson 터미널**

```bash
python3 scripts/br1_dashboard.py
```

1. 터미널에 출력된 `http://127.0.0.1:8765/#...` 주소를 **# 뒤의 인증 문자열까지** 복사합니다.
2. 노트북의 Chrome 또는 Edge에서 엽니다. SSH 터미널은 계속 켜 둡니다.
3. 주행 허용 버튼이 비활성화된 상태에서 센서값을 확인합니다. 하단의 **STM32 전체 텔레메트리**를 펼치면 원시값과 진단값 145개를 확인할 수 있습니다.
4. 기록을 마치면 터미널에서 `Ctrl+C`로 종료합니다.

이 모드는 STM32에 주행 명령을 쓰지 않습니다. 밸런싱을 켜지 않아도 수신되는 센서값을 확인할 수 있습니다. 밸런싱 대기 중에는 `ctrl=1`, `state_valid=0`이 표시될 수 있으며, 유효한 위치 추정값이 없으면 x, y, yaw, v, ω는 `—`로 표시됩니다. 유효한 상태에서 화면에 **기록 전용**이 표시됩니다.

## 3. WASD로 주행하면서 측정하기

측정 전용 프로그램이 실행 중이면 종료하고 기존 브라우저 탭을 닫습니다. 같은 SSH 연결을 사용할 수 있습니다.

**Jetson 터미널**

```bash
cd ~/BR1_MPPI
python3 scripts/br1_dashboard.py --drive
```

1. 실행할 때마다 발급되는 **새 주소**를 노트북 브라우저에서 엽니다.
2. 평평하고 장애물이 없는 시험 공간과 비상 정지 수단을 확보합니다. 초기화 중에는 바퀴가 회전할 수 있습니다. 센서 및 모터 오류가 있으면 주행을 시작하지 않습니다.
3. 팀 BR1 펌웨어 기준으로 `ODrive READY`를 확인합니다. 밸런싱 대기 상태라면 바퀴를 바닥에 놓고 차체를 수직으로 지지한 상태에서 STM32의 파란색 **B1(USER)** 버튼을 한 번 눌러 영점을 잡습니다. 이미 밸런싱 중이면 B1을 다시 누르지 않습니다.
4. 밸런싱이 안정되고 화면에 **키 입력 잠금 · 준비됨**이 표시되면 **연속 주행 허용**을 클릭합니다. `--drive`만으로 밸런싱이 시작되지는 않습니다.
5. 처음에는 W를 한 번 누른 직후 Space로 정지 반응을 확인합니다. 화면의 **송신 / STM32 수신 / 제어 적용**으로 입력이 어디까지 전달됐는지 확인합니다.

| 키 | 동작 |
|---|---|
| W / S | 전진 / 후진 유지 |
| A / D | 좌회전 / 우회전 유지 |
| Space / Esc | 주행 목표를 0으로 바꾸고 입력 잠금 |
| 연속 주행 허용 버튼 | 잠금 해제 후 다음 방향 입력 대기 |

방향을 바꿀 때는 이전 키를 떼고 다음 키를 누릅니다. 두 방향 키를 동시에 누르거나 창을 전환하면 입력이 잠깁니다. 통신 지연이나 센서 이상으로 잠긴 경우 원인을 확인한 뒤 다시 허용합니다. **수신 주파수 자체에는 정지 기준이 없습니다.** 순간적인 통신 단절은 별도로 감시합니다.

### 안전하게 종료하기

1. Space 또는 Esc를 누르고 로봇이 정지했는지 확인합니다.
2. 차체가 넘어지지 않도록 지지하고, 밸런싱 중이라면 팀 펌웨어의 B1 버튼으로 밸런싱을 해제합니다.
3. 터미널에서 `Ctrl+C`를 눌러 CSV를 닫고 브라우저 탭을 닫습니다. SSH 연결 종료는 `exit`입니다.

> 터미널의 `Ctrl+C`는 STM32 밸런싱을 해제하지 않습니다. `Ctrl+Z`는 프로그램을 일시 정지해 포트를 계속 점유할 수 있습니다.

## 4. 측정값과 CSV 확인

두 모드 모두 Jetson의 `~/BR1_MPPI/runs/wasd_<시간값>.csv`에 기록합니다. 터미널 시작 메시지의 `CSV` 뒤에 실제 경로가 표시됩니다.

| 항목 | CSV 열 | 단위와 해석 |
|---|---|---|
| 조작 명령 | `tx_key`, `rx_key`, `applied_key` | 송신, STM32 수신, 제어 적용 |
| 위치와 방향 | `x_m`, `y_m`, `yaw_rad` | 구간 시작점 기준 추정 위치(m), 방향각(rad) |
| 속도 | `v_m_s`, `omega_rad_s` | m/s, rad/s |
| 자세와 IMU | `corrected_pitch_deg`, `ax_g`, `gx_dps` 등 | 기울기(°), 가속도(g), 각속도(°/s) |
| 바퀴와 모터 | `left_wheel_rate_rad_s`, `command_tau_left_nm` 등 | 좌우 바퀴 각속도(rad/s), 토크 명령 및 추정값(N·m) |
| 카메라 | `depth_m` | 중앙 7×7 픽셀의 유효 깊이 중앙값(m). 미측정 시 빈칸 |
| 추정 유효성 | `valid_odom`, `segment` | 유효한 행은 1. 구간이 달라지면 위치 원점이 바뀔 수 있음 |

카메라는 15Hz로 요청하며 각 STM32 행에 최신 깊이를 기록합니다. 동일한 깊이가 여러 행에 반복될 수 있습니다. 카메라와 STM32의 측정 시각을 동기화한 데이터는 아닙니다. 0.4초가 지난 깊이값은 사용하지 않습니다.

**Jetson에서 최근 로그 확인**

```bash
ls -lht ~/BR1_MPPI/runs/wasd_*.csv | head
```

**Windows PowerShell에서 로그 폴더 복사**

```powershell
scp -r pandora@172.27.58.43:~/BR1_MPPI/runs C:\BR1\
```

<a id="setup"></a>
## 5. 최초 설치

Jetson에 프로그램과 모듈이 이미 설치되어 있다면 생략합니다. 로봇 펌웨어가 설치된 팀의 Jetson 환경을 기준으로 합니다.

**Windows PowerShell**에서 `scripts` 폴더 전체를 전송합니다. 저장소를 복제했다면 `br1_dashboard.py`가 들어 있는 `scripts`의 상위 폴더로 이동합니다. 같은 이름의 Jetson 파일이 있으면 덮어쓰므로 현지 수정본을 먼저 보관합니다.

```powershell
Set-Location C:\BR1
ssh pandora@172.27.58.43 "mkdir -p ~/BR1_MPPI"
scp -r .\scripts pandora@172.27.58.43:~/BR1_MPPI/
```

[1단계](#1-노트북에서-jetson-접속)로 접속한 뒤 **Jetson 터미널**에서 확인합니다.

```bash
cd ~/BR1_MPPI
python3 -c "import serial, pyrealsense2; print('OK')"
ls -l /dev/serial/by-id/
```

모듈이 없다면 현재 Python 환경에 설치합니다. 실물 대시보드 실행에는 MuJoCo가 필요하지 않습니다.

```bash
python3 -m pip install --user pyserial pyrealsense2
```

카메라를 단독으로 시험하려면 다른 카메라 사용 프로그램을 종료한 뒤 실행합니다. 시험이 끝나면 2단계 또는 3단계로 진행합니다.

```bash
python3 scripts/br1_dashboard.py --depth-check
```

## 6. 문제 해결

| 증상 | 확인할 사항 |
|---|---|
| 기록 전용으로 표시되고 WASD가 작동하지 않음 | 기존 프로그램을 종료하고 `--drive` 옵션으로 다시 실행한 뒤 새 주소를 엽니다. |
| 입력 잠금이 반복됨 | 브라우저 포커스, 동시 키 입력, 네트워크 지연, `ctrl=3`, `odrive=8`, `valid=1`, `link=1`, `contact=0`, `stop=0`을 확인합니다. 모든 조건이 0.4초간 유지돼야 다시 허용할 수 있습니다. |
| `Connection refused` | 이전 탭을 닫고 SSH 포워딩과 대시보드가 모두 실행 중인지 확인합니다. |
| 시리얼 포트 잠금 또는 `Address already in use` | 아래 명령으로 포트 사용자를 확인합니다. 이전에 직접 실행한 프로그램만 해당 터미널에서 정상 종료합니다. |
| STM32 포트 번호가 바뀜 | ST-LINK가 연결된 실제 포트를 확인한 뒤 실행 명령에 `--serial /dev/ttyACM1`처럼 추가합니다. |
| 깊이가 미측정으로 표시됨 | 카메라 연결과 모듈 설치를 확인하고 대시보드를 종료한 뒤 `--depth-check`로 시험합니다. |

```bash
sudo fuser -v /dev/ttyACM0
sudo ss -ltnp | grep ':8765'
sudo ss -lunp | grep ':15002'
```
