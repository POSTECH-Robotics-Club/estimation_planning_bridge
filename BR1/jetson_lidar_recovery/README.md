# LiDAR X4 Jetson 복구 내용 보존

이 폴더는 2026-12-29 실험에서 사용한 환경과, 다음 연결 때 실제 수정 파일을 보존하는 방법을 기록한다. PC에는 이번 통합본의 소스/설정이 저장된다. 실제 Jetson 수정 SDK 및 ROS2 빌드의 완전한 복사본이 아니며, 확인되지 않은 SDK 패치를 지어내거나 자동 재설치하지 않는다.

- LiDAR: YDLIDAR X4, /dev/ttyUSB0 (CP210x), 128000 baud, 5K sample, 10Hz 설정, intensity false.
- DTR 실험에서 모터 동작이 DTR 상태에 의존했고 원래 드라이버는 스캔 시작 실패 또는 checksum/timeout을 냈다.
- SDK 1.2.20, 소스 ~/YDLidar-SDK, 이전 확인한 커밋 42a82ed.
- 수정 SDK 시험 설치 경로 ~/ydlidar_br1_test. ROS2 Humble 수정 시험 워크스페이스 오버레이 ~/ros2_ws/install_br1.
- SDK에서 모터 시작과 스캔 명령 순서를 수정하고, ROS2 드라이버가 수정된 정적 SDK 라이브러리를 연결하도록 시험했다. 실제 성공한 파일과 파라미터는 다음 연결 때 원본 그대로 백업해야 한다.
- config/X4_dtr_on.yaml은 기존 복구 설정과 동일한 DTR-on 후보 설정이다. 성공한 실기기의 모든 실제 설정을 읽어 검증한 것은 아니다.

## 재연결 시 수정 소스 백업하기 (로봇 정지, 주행 명령 없음)

Jetson 사용자 터미널에서:

```bash
cd ~
STAMP=$(date +%Y%m%d_%H%M%S)
B="$HOME/br1_lidar_backup_$STAMP"
mkdir -p "$B"
git -C "$HOME/YDLidar-SDK" status --short > "$B/sdk_status.txt"
git -C "$HOME/YDLidar-SDK" diff --binary > "$B/sdk.patch"
git -C "$HOME/YDLidar-SDK" rev-parse HEAD > "$B/sdk_commit.txt"
git -C "$HOME/ros2_ws/src/ydlidar_ros2_driver" diff --binary > "$B/ros_driver.patch"
git -C "$HOME/ros2_ws/src/ydlidar_ros2_driver" rev-parse HEAD > "$B/ros_driver_commit.txt"
cp -a "$HOME/YDLidar-SDK/src/YDlidarDriver.cpp" "$B/"
cp -a "$HOME/ros2_ws/src/ydlidar_ros2_driver/CMakeLists.txt" "$B/"
cp -a "$HOME/BR1_MPPI/config" "$B/br1_config"
tar -czf "$B.tar.gz" -C "$HOME" "$(basename "$B")"
echo "$B.tar.gz"
```

Windows PowerShell에서 Jetson이 출력한 정확한 압축 파일명을 사용하여 복사한다.
```powershell
scp pandora@JETSON_HOST:~/br1_lidar_backup_YYYYMMDD_HHMMSS.tar.gz C:\BR1\jetson_lidar_recovery\
```

현재 Jetson에 연결되지 않은 상태에서는 위 백업을 수행할 수 없다.
기존 성공한 SDK 및 ROS2 드라이버를 원본으로 유지하고, 새 빌드를 무작정 설치하지 않는다.
원본 설정과 패치/바이너리 링크를 확인한 뒤에만 다음 LiDAR 실행을 진행한다.
