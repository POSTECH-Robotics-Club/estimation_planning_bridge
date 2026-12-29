# BR1 로봇 상태 측정과 WASD 주행

Jetson에서 `br1_dashboard.py`를 실행하고 노트북 브라우저에서 로봇의 자세, 위치, 바퀴 속도, 모터 토크, RealSense 중앙 깊이를 확인합니다. **처음 실행할 때는 측정 전용 모드**를 사용합니다. 브라우저의 두 모드는 CSV를 자동 저장합니다. [터미널 측정](#terminal)은 브라우저 없이도 사용할 수 있습니다.

[최초 설치](#setup) · [GitHub 업로드](#publish)

| 목적 | Jetson에서 실행할 명령 | 주행 입력 |
|---|---|---|
| 브라우저에서 측정값 확인 및 저장 | `python3 scripts/br1_dashboard.py` | 비활성화 |
| 측정하며 수동 주행 | `python3 scripts/br1_dashboard.py --drive` | 화면에서 별도 허용 |
| 터미널에서 직접 측정 | `python3 scripts/br1_text.py` | 비활성화 |
| 대시보드 실행 중 터미널로 조회 | `python3 scripts/br1_text.py --dashboard` | 조회 전용 |

> [!WARNING]
> 주행 중에는 **키를 떼어도 계속 움직입니다.** Space 또는 Esc로 주행 입력을 해제합니다. STM32의 밸런싱은 계속됩니다. RealSense는 중앙 거리만 표시하며 장애물을 감지해 자동으로 멈추지 않습니다.

<a id="connect"></a>
## 1. 노트북에서 Jetson 접속

아래 예시는 Windows 저장소의 프로젝트 폴더가 `C:\estimation_planning_bridge\BR1` 또는 `C:\BR1`, Jetson의 실행 폴더가 `~/BR1_MPPI`인 환경을 기준으로 합니다. Jetson에 프로그램이 없다면 먼저 [최초 설치](#setup)를 진행합니다.

**Windows PowerShell**에서 노트북과 Jetson이 같은 네트워크에 연결되어 있는지 확인한 뒤 실행합니다. IP가 바뀌었다면 첫 줄을 수정합니다.

```powershell
$JetsonIP = "172.27.58.43"
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 pandora@$JetsonIP
```

로그인 후 `pandora@Pandora:~$`가 보이면 **Jetson 터미널**에서 실행합니다.

```bash
cd ~/BR1_MPPI
```

대시보드 사용 시 아래 두 모드 중 하나만 실행합니다. 대시보드 하나로 측정과 저장이 가능합니다. `br1_diag.py`, `br1_state.py`, 이전 WASD 프로그램은 같은 시리얼 포트와 UDP 포트를 사용하므로 동시에 실행하지 않습니다.

## 2. 브라우저에서 측정값만 보기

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

<a id="terminal"></a>
## 4. 터미널에서 텍스트로 확인하기

`br1_text.py`는 주행 명령을 보내지 않습니다. 위치, 자세, 선속도, 각속도, IMU, 좌우 엔코더, 토크 명령과 추정값, ODrive 상태, 중앙 깊이를 출력합니다. 기본 표시 간격은 0.5초입니다.

### 4.1 기존 Jetson에 새 파일만 추가

이미 대시보드가 작동한다면 기존 스크립트는 유지합니다. **Windows PowerShell**에서 아래 명령을 실행합니다. 예시는 GitHub 저장소를 복제한 폴더 기준입니다. 업데이트 ZIP만 받은 경우 [8장](#publish)의 압축 해제 후 첫 줄을 `Set-Location "$HOME\Downloads\BR1_update"`로 바꾸면 됩니다.

```powershell
Set-Location C:\estimation_planning_bridge
scp .\BR1\scripts\br1_text.py pandora@172.27.58.43:~/BR1_MPPI/scripts/
```

### 4.2 브라우저 없이 단독 측정

대시보드 등 STM32 시리얼 포트를 읽는 프로그램이 종료된 상태에서 사용합니다. **Windows PowerShell**에서는 포트 포워딩 없이 SSH로 접속합니다.

```powershell
ssh pandora@172.27.58.43
```

**Jetson 터미널**에서 실행합니다.

```bash
cd ~/BR1_MPPI
python3 scripts/br1_text.py
```

STM32와 RealSense에서 직접 읽어 화면을 갱신합니다. 단독 실행 시 수신 주파수를 표시하며 첫 1초는 계산 중이므로 빈칸일 수 있습니다. 이 프로그램은 별도의 CSV를 생성하지 않습니다.

### 4.3 대시보드와 동시에 측정

1. 첫 번째 터미널에서 2장 또는 3장에 따라 대시보드를 실행합니다.
2. 두 번째 Windows PowerShell에서 `ssh pandora@172.27.58.43`으로 접속합니다. 두 번째 연결에는 `-L` 옵션이 필요하지 않습니다.
3. 두 번째 **Jetson 터미널**에서 아래 명령을 실행합니다.

```bash
cd ~/BR1_MPPI
python3 scripts/br1_text.py --dashboard
```

이 모드는 `runs/wasd_*.csv` 중 최근에 수정된 파일의 마지막 완전한 행을 읽습니다. 시리얼 포트와 카메라를 다시 열지 않습니다. 수신 주파수 대신 파일명과 기록 지연을 표시하며, 1.5초 넘게 지난 행은 현재값으로 표시하지 않습니다.

> 주행 중 브라우저에서 터미널로 포커스를 옮기면 주행 입력이 잠깁니다. 두 창을 나란히 배치하고 조작할 때는 브라우저에 포커스를 유지합니다. 텍스트 창에서 `Ctrl+C`를 눌러도 대시보드와 밸런싱은 계속됩니다.

### 4.4 자주 쓰는 옵션

아래 명령은 `~/BR1_MPPI`에서 실행합니다. 대시보드를 켜 둔 경우에는 CSV 조회 명령을 사용합니다.

| 목적 | Jetson 명령 |
|---|---|
| 현재 상태 한 번만 출력하고 종료 | `python3 scripts/br1_text.py --once` |
| 요약과 원시값 전체를 한 번 확인 | `python3 scripts/br1_text.py --once --all` |
| 0.1초마다 화면 갱신 | `python3 scripts/br1_text.py --interval 0.1` |
| 이전 출력을 지우지 않고 이어 쓰기 | `python3 scripts/br1_text.py --lines` |
| 카메라 없이 STM32만 읽기 | `python3 scripts/br1_text.py --no-camera` |
| STM32 포트 직접 지정 | `python3 scripts/br1_text.py --serial /dev/ttyACM1` |
| 실행 중인 대시보드의 최신 행 전체 확인 | `python3 scripts/br1_text.py --dashboard --once --all` |

`--interval`은 출력 간격만 바꾸며 최솟값은 0.1초입니다. `--all`은 갱신 전의 원시값까지 포함하므로 유효성 플래그를 함께 확인합니다. 요약에서 `—`는 미측정 또는 유효하지 않은 값입니다.

### 4.5 텍스트 파일로 저장

다음 명령은 실행 중인 대시보드의 최신 상태와 원시값을 한 번 읽어 Jetson에 저장합니다. 대시보드 없이 단독으로 저장하려면 `--dashboard`를 빼고 실행합니다.

```bash
cd ~/BR1_MPPI
mkdir -p runs
python3 scripts/br1_text.py --dashboard --once --all > "runs/status_$(date +%Y%m%d_%H%M%S).txt"
```


## 5. 측정값과 CSV 확인

대시보드의 두 모드 모두 Jetson의 `~/BR1_MPPI/runs/wasd_<시간값>.csv`에 기록합니다. 터미널 시작 메시지의 `CSV` 뒤에 실제 경로가 표시됩니다.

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

아래는 노트북에 `C:\BR1` 폴더가 있을 때의 예시입니다. 실험 로그는 Git 저장소 밖에 보관합니다.

```powershell
scp -r pandora@172.27.58.43:~/BR1_MPPI/runs C:\BR1\
```

<a id="setup"></a>
## 6. 최초 설치

Jetson에 프로그램과 모듈이 이미 설치되어 있다면 생략합니다. 로봇 펌웨어가 설치된 팀의 Jetson 환경을 기준으로 합니다.

**Windows PowerShell**에서 `scripts` 폴더 전체를 전송합니다. 저장소를 복제했다면 `br1_dashboard.py`가 들어 있는 `scripts`의 상위 폴더로 이동합니다. 같은 이름의 Jetson 파일이 있으면 덮어쓰므로 현지 수정본을 먼저 보관합니다.

```powershell
Set-Location C:\estimation_planning_bridge\BR1
ssh pandora@172.27.58.43 "mkdir -p ~/BR1_MPPI"
scp -r .\scripts pandora@172.27.58.43:~/BR1_MPPI/
```

[1단계](#connect)로 접속한 뒤 **Jetson 터미널**에서 확인합니다.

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

## 7. 문제 해결

| 증상 | 확인할 사항 |
|---|---|
| 텍스트 창에서 포트 점유 오류 | 대시보드 실행 중에는 `python3 scripts/br1_text.py --dashboard`로 전환합니다. |
| 대시보드의 새 CSV 기록 대기 | 대시보드가 같은 프로젝트 폴더에서 실행 중인지, `runs`의 최신 CSV가 갱신되는지 확인합니다. |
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

<a id="publish"></a>
## 8. GitHub에 README와 텍스트 측정 프로그램 올리기

대상은 [POSTECH-Robotics-Club/estimation_planning_bridge](https://github.com/POSTECH-Robotics-Club/estimation_planning_bridge)입니다. 아래는 이미 BR1 대시보드가 올라간 저장소에 두 파일만 반영하는 방법입니다. 모든 명령은 **노트북 Windows PowerShell**에서 같은 창에 순서대로 실행합니다.

| 저장소 위치 | 내용 |
|---|---|
| `README.md` | GitHub 첫 화면에 표시할 사용 설명서 |
| `BR1/scripts/br1_text.py` | 터미널 측정 프로그램 |

### 8.1 파일 준비

`BR1_update.zip`을 Windows 다운로드 폴더에 저장한 경우 아래 명령으로 풉니다. 압축을 이미 풀었다면 `$Update`를 그 폴더 경로로 설정하고 압축 해제 명령은 건너뜁니다.

```powershell
$Update = Join-Path $HOME 'Downloads\BR1_update'
Expand-Archive -LiteralPath "$HOME\Downloads\BR1_update.zip" -DestinationPath $Update -ErrorAction Stop
Get-Item "$Update\README.md", "$Update\BR1\scripts\br1_text.py"
```

### 8.2 원격 저장소 복제 및 변경 브랜치 생성

기존 `C:\BR1`과 로컬 작업 폴더를 보존하기 위해 원격 저장소를 새 경로에 복제합니다. GitHub 로그인이 필요할 수 있습니다. 오류가 발생하면 다음 단계로 진행하지 말고 오류부터 확인합니다.

```powershell
$Repo = 'https://github.com/POSTECH-Robotics-Club/estimation_planning_bridge.git'
$Branch = 'br1-text-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$Work = Join-Path $HOME $Branch
git clone $Repo $Work
if ($LASTEXITCODE -ne 0) { throw 'Git clone failed' }
Set-Location -LiteralPath $Work -ErrorAction Stop
git switch -c $Branch
if ($LASTEXITCODE -ne 0) { throw 'Branch creation failed' }
git remote -v
```

### 8.3 두 파일 복사 및 검토

```powershell
if (-not (Test-Path '.\BR1\scripts\br1_dashboard.py')) { throw 'Check the BR1 folder in the repository' }
Copy-Item "$Update\README.md" '.\README.md' -ErrorAction Stop
Copy-Item "$Update\BR1\scripts\br1_text.py" '.\BR1\scripts\br1_text.py' -ErrorAction Stop
git add -- README.md BR1/scripts/br1_text.py
git diff --cached --stat
git status --short
```

저장소 루트의 기존 README가 새 버전으로 교체됩니다. 두 경로 이외에 변경이 없는지 확인합니다. 변경할 내용이 없으면 이미 같은 버전이므로 여기서 마칩니다.

### 8.4 커밋 및 업로드

```powershell
git commit -m "BR1 터미널 측정 프로그램 추가 및 대시보드 사용법 갱신"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
git push -u origin $Branch
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
git log -1 --oneline
git ls-remote --heads origin $Branch
```

GitHub에서 새 브랜치의 **Compare & pull request**를 선택하고 변경 파일을 확인한 뒤 **Create pull request**를 누릅니다. 팀 검토 후 기본 브랜치에 병합하면 저장소 첫 화면에 새 README가 표시됩니다. 이 과정은 Jetson에 파일을 자동 배포하지 않습니다. 기존 Jetson에도 추가하려면 같은 PowerShell 창에서 다음 명령을 실행합니다.

```powershell
scp "$Work\BR1\scripts\br1_text.py" pandora@172.27.58.43:~/BR1_MPPI/scripts/
```
