# Balancing Robot — Perception → MPPI 인터페이스 명세서

**버전:** v1.0 (팀 간 협의용 기준안)  
**작성일:** 2026-12-02  
**대상:** Perception / State Estimation / High-level Control 팀  
**목적:** Perception 팀이 제공해야 하는 환경 정보와 데이터 계약을 정의하고, 각 팀이 독립적으로 구현·검증할 수 있도록 한다.

> 본 문서는 현재까지 공유된 하드웨어 정보와 High-level 팀의 설계안을 바탕으로 작성했다. `필수`는 본 인터페이스의 구현 요구사항, `권장`은 초기 통합 이후 확장 가능한 항목이다. 수치로 제시된 갱신 주기, 데이터 만료 시간 및 안전 여유는 실측된 성능이나 팀 전체의 최종 합의가 아닌 초기 목표값이다.

## 1. 목적 및 역할 분담

High-level Controller는 사전 지도를 이용해 글로벌 경로를 생성하고, MPPI(Model Predictive Path Integral Control)를 이용해 미등록 정적 장애물과 동적 장애물을 회피하는 Local Controller를 구현한다. MPPI는 여러 미래 제어 입력 시퀀스를 샘플링하여 로봇의 미래 상태를 예측하고, 경로 추종 및 충돌 위험 등의 비용을 평가하여 선속도·각속도 명령을 결정한다.

Perception 팀은 **현재 환경에 대한 관측 결과**를 제공한다. MPPI에 Raw LiDAR Scan, Depth Image 또는 Point Cloud를 직접 전달하는 것이 기본 요구사항은 아니다. 센서 좌표 변환 및 환경 인식을 수행한 결과를 받는 것이 목적이다.

| 항목 | 담당 |
|---|---|
| LiDAR 및 Depth Camera 데이터 취득, 보정, 시간 정렬 | Perception (State Estimation 협업) |
| 바닥 및 로봇 자체 제거, 장애물 검출, 2D 점유 지도 작성 | Perception |
| 미관측 영역 구분, 장애물 정보 유지 및 소거 | Perception |
| 동적 장애물 분류, 위치·속도·외형 추정 및 Tracking | Perception |
| 로봇 상태 및 자세 추정, 좌표 변환 정보 제공 | State Estimation |
| 사전 Global Map, Global Path 및 Goal 관리 | High-level |
| Footprint, Inflation, 거리장, 미래 장애물 예측 및 비용 함수 | High-level |
| MPPI 속도 명령 생성, 최종 명령 충돌 검사 | High-level |
| 속도 명령 추종, 밸런싱, 하드웨어 안전 로직 | Low-level |

```mermaid
flowchart TD
    L[LiDAR 360 deg] --> P[Perception]
    D[Front Depth Camera] --> P
    S[State Estimation: timestamped pose] --> P
    P --> G[Local Occupancy Grid + masks]
    P --> T[Dynamic Obstacle Tracks]
    G --> H[High-level: MPPI]
    T --> H
    S --> H
    M[Global Map and Reference Path] --> H
    H --> C[STM32: v_cmd and omega_cmd]
```

## 2. 현재 공유된 하드웨어 정보

### 2.1 로봇 사양

| 항목 | 값 | 비고 |
|---|---:|---|
| 플랫폼 | 2-wheel self-balancing robot | 좌우 독립 모터 |
| 상위 연산 장치 | Jetson Orin NX Super | Perception / MPPI 실행 환경으로 계획 |
| 하위 제어 장치 | STM32 | LQR 기반 제어, Sensor Fusion 연동 예정 |
| 바퀴 직경 | 117.1 mm | 기존 설계값 |
| 바퀴 반경 | 58.55 mm | 직립 시 차축의 지면 높이로 가정 |
| 윤거(Track width) | 239.018 mm | 기존 설계값 |
| 전체 질량 | 3.998659 kg | 기존 CAD/문서 기준 |
| 전체 폭 | 약 311 mm | 기존 CAD Bounding Box 기준 |
| 전체 길이 | 약 240.3 mm | 기존 CAD Bounding Box 기준 |
| 전체 높이 | 약 420 mm | 기존 CAD Bounding Box 기준 |
| 초기 선속도 명령 범위 | ±0.06 m/s | 이전 R14 설정, 실제 운용 한계 아님 |
| 초기 각속도 명령 범위 | ±0.45 rad/s | 이전 R14 설정, 실제 운용 한계 아님 |

로봇의 외형 치수는 차축 중심 기준 전후 오프셋까지 확정된 Footprint가 아니다. 실제 Footprint 및 Pitch에 따른 최대 수평 투영 영역은 High-level 팀에서 검증할 예정이다.

### 2.2 센서 장착 위치

모든 좌표는 **좌우 바퀴 차축의 중점**을 원점으로 한다. +X 전방, +Y 좌측, +Z 위쪽이다. 아래 위치는 2026-12-02 팀에서 전달한 장착 좌표이며, 센서의 정확한 광학/스캔 원점인지 최종 확인이 필요하다.

| 센서 | X (mm) | Y (mm) | Z (mm) | 직립 시 지면 높이 (mm) |
|---|---:|---:|---:|---:|
| LiDAR | 0 | +2.5 | +278 | 336.55 |
| Depth Camera | +25.5 | +17.5 | +20.5 | 79.05 |

SI 단위 병진 벡터:

```yaml
# axle-centered base_link, meters
lidar_translation: [0.0, 0.0025, 0.278]
depth_translation: [0.0255, 0.0175, 0.0205]
```

| 항목 | LiDAR | Depth Camera |
|---|---|---|
| 모델 (기존 프로젝트 자료 기준) | YDLIDAR X4 | Intel RealSense D435 |
| 장착 방향 | 상부, 수평 360° 스캔 가정 | 정면, 수평 장착 |
| 지면 기준 높이 | 336.55 mm | 79.05 mm |
| 명목 FOV | 360° 단일 평면 | 수평 약 87°, 수직 약 58° |
| 명목 측정 거리 참고 | 약 0.12~10 m (실제 유효 거리 미확정) | 권장 약 0.3~3 m; 팀 보고 실제 최대 유효 거리 3 m 미만 |
| 명목 측정 주기 참고 | 스캔 약 6~12 Hz | 설정에 따라 달라짐 |

명목 센서 수치는 이전 논의에서 사용한 모델 사양 참고값으로, 본 문서 작성 시 최신 데이터시트나 실기 설정을 다시 검증하지 않았다. 실제 장치 모델, 해상도, Depth Min-Z, 유효 거리, 스캔 속도, 타임스탬프 방식은 Perception 팀에서 확인한다.

**추가 확인:** LiDAR 0° 방향 및 각도 증가 방향, LiDAR 좌표가 실제 스캔 원점인지, 카메라 좌표가 실제 Depth Optical Frame 원점(Left IR 기준, Depth를 RGB로 정렬하면 원점 변경 가능)인지, 센서 장착 Roll/Pitch/Yaw 오차. 센서 무게중심 좌표와 측정 원점은 구별한다.

### 2.3 공통 좌표계

축 방향은 팀 전체에서 +X 전방, +Y 좌측으로 변경했다. 본 명세서는 오른손 좌표계(+Z 위쪽), 양의 Yaw = 좌회전, 양의 Pitch = 전방 기울어짐을 사용한다. 내부 펌웨어 부호와 다를 경우 인터페이스에서 변환한다.

| Frame | 정의 |
|---|---|
| `base_link` | 차축 중점 원점, 차체와 함께 Pitch/Roll 회전 |
| `base_footprint` | 차축 중점의 지면 투영점, 수평 +X 전방/+Y 좌측, Yaw만 반영 |
| `odom` | 주행 중 연속적인 수평 고정 좌표계; Local Grid 및 Tracks의 기준 |
| `map` | 사전 지도 및 글로벌 위치의 좌표계; `map ↔ odom` 변환은 State Estimation/Localization과 협의 |

Depth Optical Frame이 X 오른쪽, Y 아래쪽, Z 전방이고 실제 장착이 수평 정면이라면 다음 회전 변환을 사용한다.

```text
R_base_link_from_depth = [[ 0,  0,  1],
                          [-1,  0,  0],
                          [ 0, -1,  0]]
p_base_link = R_base_link_from_depth @ p_depth + t_depth
p_odom = R_odom_from_base_link(t) @ p_base_link + t_odom_from_base_link(t)
```

실제 센서 Extrinsic calibration 결과가 있다면 그 값을 우선한다. LiDAR의 회전 변환은 0° 방향 확인 후 설정한다. 이미 좌표 변환된 센서 데이터에 중복 변환을 적용하지 않는다.

### 2.4 센서 배치가 환경 인식에 미치는 영향

- 직립/수평 스캔 시 상단 LiDAR는 약 33.7 cm 높이의 평면을 측정한다. 해당 높이까지 도달하지 않는 낮은 장애물은 검출하지 못할 수 있다.
- 전방 Depth Camera는 낮은 장애물 인식을 보완하지만 측면·후방 및 최소 측정 거리 안쪽에 사각지대가 존재한다. 높은 장애물도 FOV, 가려짐, 표면 특성에 따라 검출되지 않을 수 있다.
- 카메라 높이 79.05 mm, 수직 FOV 58° 가정 시 하단 광선이 지면과 만나는 수평 거리는 약 0.143 m이다. 실제 지면 관측 시작점은 Min-Z와 센서 설정 등의 영향을 받으므로 이 값을 유효 감지 거리로 사용하지 않는다.
- Pitch가 5°이면 차축 위 278 mm의 LiDAR 원점은 전후로 약 24.2 mm 이동한다. 이는 초기 Grid 해상도 20 mm보다 크다. 스캔 평면 자체도 기울어져 바닥을 검출할 수 있다.
- 따라서 두 센서 모두 측정 시각의 자세로 3D 변환해야 한다. 단순히 2D 스캔을 평면에 회전시키는 것만으로는 부족하다. 변환으로 관측하지 못한 공간까지 복원되지는 않는다.
- 장애물 위치의 유지 및 관측 불확실성 표현이 필수적이다. LiDAR가 장애물을 보지 못했다고 Depth에서 확인한 낮은 장애물을 삭제하지 않는다.

## 3. 출력 인터페이스 개요

| 출력 | 형식 | 초기 목표 주기 | 우선순위 |
|---|---|---|---|
| `LocalGrid` | Header + 200×200 int8 점유 격자 | 10 Hz, 가능하면 20 Hz | 필수 |
| `DynamicTracks` | Header + 가변 길이 장애물 리스트 | 10 Hz, 가능하면 20 Hz | 동적 회피 구현 시 필수 |
| `dynamic_id` | LocalGrid와 같은 크기의 int32 라벨 배열 | LocalGrid와 동일 | 동적 점유 분리 시 필수 |
| `age_ms` | LocalGrid와 같은 크기의 uint16 관측 경과 시간 배열 | LocalGrid와 동일 | 강력 권장 |
| `observation_mask` | LocalGrid와 같은 크기의 uint8 비트마스크 | LocalGrid와 동일 | 권장 |
| `PerceptionHealth` | 센서별 유효성 및 최근 관측 정보 | 10 Hz 또는 각 메시지와 함께 | 필수 의미 정보, 별도 메시지는 선택 |

최초 정적 회피 통합에서는 `LocalGrid`만 구현해도 된다. 동적 장애물 예측까지 통합할 때는 `DynamicTracks`와 동적 점유의 분리 방법이 필요하다. 최종 사각지대 대응을 위해 관측 나이 및 관측 종류도 제공하는 것을 권장한다. 선택 Layer를 제공하지 않는 경우 0 배열로 대체하지 않고 필드 부재를 명시한다.

## 4. LocalGrid 상세 규격

### 4.1 공간 규격

| 필드 | 자료형 | 값/의미 |
|---|---|---|
| `schema_version` | uint16 | 1 |
| `stamp_ns` | uint64 | 지도 스냅샷의 기준 시각, 공통 시간축 |
| `sequence` | uint64 | 메시지 순서 번호 |
| `frame_id` | string | `odom` |
| `frame_epoch` | uint32 | odom 리셋 발생 시 변경; State Estimation과 공유 |
| `valid` | bool | 지도 생성 및 좌표 변환 유효 여부 |
| `resolution` | float32 | 0.02 m/cell |
| `width` / `height` | uint32 | 200 / 200 |
| `origin_x` / `origin_y` | float64 | (0,0) 격자의 최소 X/Y 모서리, m |
| `origin_yaw` | float32 | 0 rad (odom 축 정렬) |
| `occupancy` | int8[height,width] | 필수, Row-major |
| `age_ms` | uint16[height,width] | 권장, Row-major |
| `dynamic_id` | int32[height,width] | 동적 분리 시 필수, Row-major |
| `observation_mask` | uint8[height,width] | 권장, Row-major |

지도는 4×4 m의 Rolling Window로 로봇 주변을 유지한다. 로봇의 Yaw에 따라 지도 자체를 회전시키지 않고 odom의 X/Y축에 정렬한다. 로봇 중심 근처에서 윈도우를 격자 단위로 이동시키는 방식을 권장한다. 이동할 때 기존 격자의 상태와 관측 시각을 함께 이동시키고 새로 유입된 격자는 Unknown으로 초기화한다. 실제 origin은 매 메시지에 포함한다.

초기 지도 크기와 해상도는 센서의 모든 방향에서 4 m를 관측할 수 있다는 뜻이 아니다. 현재 0.06 m/s 명령 및 4 s 예측 구간에서 로봇의 이상적 최대 직진 거리는 0.24 m이므로 초기 지도는 충분한 여유가 있지만, 움직이는 장애물과 가려짐, 향후 속도 변경에 따라 조정할 수 있다.

### 4.2 Occupancy 값 정의

| 값 | 의미 | 처리 규칙 |
|---:|---|---|
| -1 | Unknown | 관측되지 않음, 가려짐, 유효 거리 밖, 근거리 사각 또는 판단 불충분 |
| 0 | Free | 합의한 장애물 높이/크기 조건에서 공간이 비어 있다는 충분한 관측 근거가 있음 |
| 100 | Occupied | 로봇과 충돌할 수 있는 장애물 점유 영역 |

중간 확률값은 v1.0에서 사용하지 않는다. 센서 내부 확률 지도는 유지 가능하되 출력 단계에서 위 세 가지로 변환한다. `Free`는 지면까지 안전하다는 절대적 보증이 아니라, 합의한 운용 환경과 검출 대상에 대한 관측 결과이다. 높이 33.7 cm의 LiDAR 광선 통과만으로 낮은 장애물의 부재를 보증할 수 없으므로 해당 광선만으로 Full-height Free를 생성하지 않는다.

- 실제 장애물의 위치/영역을 전달하고 로봇 크기나 MPPI 안전거리만큼 미리 확장하지 않는다(Inflation 금지).
- 벽, 박스, 사람 및 차체 높이 범위와 겹치는 돌출물 등 실제 충돌 가능 영역을 XY로 투영한다.
- 바닥 제거 기준, 검출 최소 장애물 높이/폭, 로봇 Self-filter 범위, 평탄 바닥 및 계단/낭떠러지 처리 범위는 협의한다. 단순 2D Occupancy로 낭떠러지 검출을 보증하지 않는다.
- 지도 밖은 Unknown으로 취급한다. 시작 위치의 자기 몸체를 제거했다고 해당 공간을 관측된 Free로 바꾸지 않는다. 초기 회전/전진 가능 구역은 설치 시 별도로 확인한다.

### 4.3 배열 순서와 좌표 변환

```python
# grid.shape == (height, width)
i = floor((x_odom - origin_x) / resolution)  # X, column
j = floor((y_odom - origin_y) / resolution)  # Y, row
value = occupancy[j, i]
flat_index = j * width + i
```

격자 중심은 `origin_x + (i+0.5)*resolution`, `origin_y + (j+0.5)*resolution`이다. 각 Layer는 같은 origin, 해상도, 크기, 시각, 배열 순서를 갖는다. 이미지 표시용 Y축 반전은 표시 과정에서만 적용한다.

예: origin=(-0.8,-1.2), resolution=0.02 m일 때 odom 위치 (0.45, -0.69)는 i=62, j=25, flat index=5062이다. (부동소수점 경계 오차를 피하기 위해 셀 중앙 근처의 테스트 좌표를 사용했다.)

### 4.4 Observation Age (권장)

`age_ms[j,i]`는 지도 스냅샷 시각과 **현재 격자값을 지지하는 마지막 유효 관측 시각**의 차이이다. 단위 ms, uint16. `65535`는 관측 이력 없음/표현 범위 초과로 예약한다. 유효한 최대 표현값은 65534 ms이다.

- 지도 재발행, Rolling Window 이동, 센서의 단순 재투영만으로 age를 0으로 초기화하지 않는다.
- 새 관측이 현재 점유/자유 판단을 실제로 지지하는 경우에만 갱신한다.
- Free 정보가 오래되어 신뢰하기 어려워지면 Unknown으로 전환한다. Occupied 정보는 단순 시간 만료 또는 측정 거리 밖 진입만으로 Free가 되지 않는다.
- age Layer가 없는 초기 버전에서는 미관측/오래된 자유 공간을 보수적으로 Unknown으로 처리해야 한다.

### 4.5 Observation Mask (권장)

초기 8-bit 마스크 제안. 비트는 현재 메시지에서 의미가 일치하도록 정의하며, 미사용 비트는 0이다.

| bit | 값 | 의미 |
|---:|---:|---|
| 0 | 1 | LiDAR의 유효 평면 관측 근거가 존재 |
| 1 | 2 | Depth의 유효 관측 근거가 존재 |
| 2 | 4 | 충돌 관련 높이 범위의 Free 판단을 지지하는 관측 근거가 있음 |
| 3 | 8 | 현재 센서 갱신 주기 내 직접 관측되지 않고 과거 정보가 유지됨 |
| 4~7 | — | 예약 |

마스크는 기하학적 FOV만 나타내는 것이 아니라 실제 유효 관측 근거를 표현한다. bit 2의 판정은 합의된 최소 검출 장애물과 높이 범위를 기준으로 한다. 마스크는 Occupancy를 대체하지 않는다. 센서별 별도 Layer를 내부에서 유지하는 것은 권장하지만, 원본 센서별 전체 지도는 디버깅 목적 외에는 필수가 아니다.

### 4.6 Dynamic ID Layer (동적 분리 시 필수)

`dynamic_id[j,i]`는 해당 점유 셀에 연결된 동적 장애물의 Tracking ID이다. `-1`은 ID 없음, `0~2^31-1`은 유효 ID이다. 기본 `occupancy`는 동적 장애물을 포함한 현재 전체 점유를 보존한다.

- 라벨은 `occupancy=100`인 셀에만 부여한다.
- 동적 장애물만으로 점유가 설명된 셀에 한해 ID를 부여한다. 벽과의 중첩 등 정적 장애물 가능성이 남아 있는 셀은 `-1`로 둔다.
- ID는 동일 frame_epoch의 DynamicTracks와 연결되어야 한다. 분류/연결이 불확실한 경우 `-1`로 두어 고정 장애물처럼 보수적으로 처리한다.
- MPPI는 유효한 Track과 연동된 셀만 미래 시점의 고정 장애물 집합에서 제외하고, 해당 영역을 Track 기반 예측 점유로 대체할 수 있다. 현재 점유는 그대로 검사한다. 제거된 배경이 Free라고 가정하지 않으며 미확인 배경은 Unknown 정책을 적용한다.
- Lost/stale Track 또는 ID 불일치 시 기존 Occupied를 유지하고 안전 측으로 처리한다.
- Perception이 별도 static/dynamic occupancy 레이어를 제공하는 대안도 가능하나, 중첩 처리·배경 관측·ID 대응이 동등하게 정의되어야 한다. 기본 v1.0은 ID Layer 방식이다.

### 4.7 데이터 예시

아래는 구조를 설명하기 위한 YAML 유사 표기이며, 배열 부분은 실제 전체 데이터로 채운다.

```yaml
local_grid:
  schema_version: 1
  stamp_ns: 10500000000
  sequence: 105
  frame_id: odom
  frame_epoch: 0
  valid: true
  resolution: 0.02
  width: 200
  height: 200
  origin_x: -0.8
  origin_y: -1.2
  origin_yaw: 0.0
  occupancy: int8[200,200]       # 실제 값 40,000개
  age_ms: uint16[200,200]       # 선택
  dynamic_id: int32[200,200]    # 동적 분리 기능 사용 시
  observation_mask: uint8[200,200] # 선택
```

## 5. DynamicTracks 상세 규격

현재 2D 지도만으로는 동적 장애물의 미래 위치를 평가할 수 없다. Perception은 장애물별 추적 상태를 전달하고, High-level에서 미래 위치를 예측한다. Perception이 미래 시점별 Costmap 전체를 생성할 필요는 없다.

### 5.1 메시지 및 Track 필드

| 필드 | 자료형 | 의미 |
|---|---|---|
| `schema_version` | uint16 | 1 |
| `stamp_ns` | uint64 | 리스트 스냅샷의 기준 시각 |
| `sequence` | uint64 | 메시지 순서 번호 |
| `frame_id` | string | `odom` |
| `frame_epoch` | uint32 | LocalGrid와 동일 기준 |
| `valid` | bool | 추적 파이프라인의 유효 여부 |
| `obstacles` | Track[] | 가변 길이 목록 |

각 Track:

| 필드 | 자료형 | 단위 / 규약 | 우선순위 |
|---|---|---|---|
| `id` | int32 | 0 이상, 추적 중 유지, epoch 내 재사용 금지 권장 | 필수 |
| `stamp_ns` | uint64 | 해당 위치/속도의 상태 기준 시각 | 필수 |
| `last_observed_ns` | uint64 | 가장 최근 실제 검출로 업데이트된 시각 | 필수 |
| `x`, `y` | float32 | m, odom 기준 수평 외형 중심 | 필수 |
| `vx`, `vy` | float32 | m/s, odom 기준 실제 환경 속도 | 필수 |
| `radius` | float32 | m, 수평 점유 외형 전체를 감싸는 반경, 양수 | 필수 |
| `velocity_valid` | bool | 속도 추정 사용 가능 여부 | 필수 |
| `tracking_state` | enum | `tentative`, `confirmed`, `coasting` | 필수 |
| `confidence` | float32 | [0,1], 의미와 산출 방식 별도 명시 | 권장 |
| `covariance` | float32[4,4] | [x,y,vx,vy] 순서의 추정 공분산 | 권장 |
| `class` | string | person, unknown 등; 안전성은 분류에만 의존하지 않음 | 선택 |

속도는 로봇 기준 상대속도가 아닌 **ego-motion을 보정한 odom 기준 속도**여야 한다. 로봇이 제자리 회전하거나 전진할 때 정지한 장애물의 odom 속도는 가능한 한 0에 가까워야 한다. 장애물 중심과 반경은 동일한 형상 기준으로 정의한다. 보이지 않는 부분 때문에 실제 크기를 과소평가하지 않도록 추정한 외형의 한계와 불확실성을 제공한다. radius에는 로봇 Footprint나 MPPI 추가 안전거리를 포함하지 않는다.

`tentative`는 초기 추적, `confirmed`는 검출 및 데이터 연관이 확인된 추적, `coasting`은 잠시 가려져 최근 측정 없이 예측으로 유지 중인 추적이다. 속도 미확정일 때 `velocity_valid=false`로 전달하고 속도를 0으로 확정하지 않는다. High-level에서는 이를 보수적으로 점유 장애물로 처리하고 예측 불확실성을 확대한다.

### 5.2 예시

```yaml
dynamic_tracks:
  schema_version: 1
  stamp_ns: 10500000000
  sequence: 105
  frame_id: odom
  frame_epoch: 0
  valid: true
  obstacles:
    - id: 1
      stamp_ns: 10500000000
      last_observed_ns: 10450000000
      x: 1.50
      y: 0.80
      vx: -0.20
      vy: 0.10
      radius: 0.25
      velocity_valid: true
      tracking_state: confirmed
      confidence: 0.95
```

장애물이 검출되지 않으면 `valid: true, obstacles: []`를 주기적으로 발행한다. 이는 추적된 장애물이 없다는 의미이지, 관측되지 않은 공간까지 장애물이 없다는 뜻이 아니다. 추적 실패 또는 입력/좌표 변환이 불량하면 `valid: false`로 전달한다.

Track은 LocalGrid(4×4 m) 밖이라도 센서의 유효 관측 범위 내에서는 가능하면 유지한다. 움직이는 장애물이 잠시 가려졌거나 FOV 밖으로 나간 경우 즉시 삭제하지 말고 Track age/상태를 보고한다. Lost 판정, 유지 시간 및 속도 유효성 기준은 실제 센서 데이터를 기반으로 협의한다. 삭제 시 이전 점유 셀을 무조건 Free로 만들지 않는다.

### 5.3 MPPI에서 사용하는 방식 (참고)

초기에는 등속도 모델로 예측한다.

```text
p_i(t_future) = p_i(track_stamp) + v_i * (t_future - track_stamp)
```

위치/속도 추정 불확실성이 있다면 예측 시간에 따라 확대되는 점유 영역에 반영한다. 예측 모델, 안전거리, 충돌 비용 및 로봇 Footprint는 High-level에서 관리한다. 동적 장애물의 움직임은 완전히 예측할 수 없으므로 최종 명령 안전 검사와 재계획을 함께 사용한다.

## 6. Perception 처리 요구사항

### 6.1 센서 처리 파이프라인

1. 센서별 원본 데이터 및 측정 Timestamp 취득, 유효 거리/결측치 확인.
2. 센서 Extrinsic 및 State Estimation의 측정 시각 자세/위치를 이용해 odom으로 변환. LiDAR 회전 스캔 중 자세가 유의하게 변하면 빔별 시각을 이용한 deskew 검토.
3. 로봇 자체에 해당하는 Point 제거(Self-filter), 바닥면 검출 및 제거. 바닥과 낮은 장애물이 함께 제거되지 않도록 검증.
4. 충돌 가능 높이 영역의 장애물 검출 및 XY 격자 투영. 실제 외형이 확인되지 않은 영역을 임의로 Free로 만들지 않음.
5. 센서별 관측의 높이 및 유효 범위를 고려한 점유/자유/미관측 갱신. 가려진 영역은 Unknown 또는 검증된 과거 정보로 관리.
6. Rolling Window 갱신, 동적 장애물 추적 및 ID 연결, 관측 정보 유지/소거 처리.
7. 동일 좌표계 및 공통 시간축으로 LocalGrid / DynamicTracks / Health 발행.

동적 추적에는 정지한 로봇뿐 아니라 회전/전진하는 로봇에서의 ego-motion 보정도 검증해야 한다. State Estimation에서 제공하는 Pitch뿐 아니라 Roll 및 Yaw, 시각별 위치가 필요할 수 있다. 이는 Perception과 State Estimation 사이의 내부 의존 인터페이스이다.

### 6.2 특히 중요한 예외 상황

| 상황 | 요구되는 처리 |
|---|---|
| Depth에서 낮은 장애물을 검출, LiDAR는 해당 위치에서 무반사 | 낮은 장애물의 Occupied를 유지; LiDAR 평면 통과로 소거하지 않음 |
| 장애물이 카메라 최소 측정 거리 안으로 들어감 | 기존 Occupied 유지 또는 충분한 소거 근거가 없으면 Unknown; Free 금지 |
| 카메라가 회전해 장애물이 FOV 밖으로 나감 | 해당 위치의 odom 좌표 및 관측 시각 유지; 가려짐 표시 가능 |
| 이전 장애물 위치가 새로운 유효 관측으로 비어 있음이 확인됨 | 실제 관측에 근거하여 Occupied 소거 |
| 동적 장애물이 이동하고 배경이 보이지 않음 | 배경을 Unknown으로 유지 |
| Depth 이미지의 0값, invalid, out-of-range, LiDAR 무응답 | 센서 정의에 따라 처리; 결측값 자체를 Free 근거로 사용하지 않음 |
| Pitch로 LiDAR가 바닥을 측정 | 올바른 자세 변환 후 바닥 제거; 낮은 실제 장애물 보존 |
| 두 센서 관측이 상충 | 실제 장애물 점유를 우선하고, 관측 높이/시각/신뢰도를 기반으로 소거 |
| odom reset 또는 좌표계 불연속 | epoch 변경, 이전 지도 및 추적 상태 무효화/재변환, 재초기화 |
| 센서 또는 State Estimation 데이터 단절 | Health에 보고하고 유효성/데이터 나이 규칙 적용; 새 관측처럼 재발행하지 않음 |

## 7. 시간 동기화, 갱신 주기 및 데이터 유효성

| 항목 | 초기 설계 목표 (실측 후 수정) |
|---|---|
| LocalGrid / DynamicTracks 발행 | 10 Hz, 가능하면 20 Hz |
| MPPI Control Frequency | 20 Hz (50 ms) |
| MPPI Model Time Step / Horizon | 0.05 s / 4 s (80 steps) |
| 메시지 최대 데이터 나이 | 300 ms 초기값 (Grid/Tracks 공통) |
| State Estimation 출력 | 100 Hz 목표, 팀 간 별도 협의 |

LiDAR의 실제 스캔 속도가 10 Hz보다 낮더라도 지도를 10~20 Hz로 재발행하거나 Depth와 융합해 갱신할 수 있다. 단, 발행 빈도와 새로운 센서 관측 빈도는 구별한다. 발행 주기 목표를 만족하기 위해 오래된 관측의 Timestamp를 새 시각으로 바꾸지 않는다.

- 모든 메시지의 `stamp_ns`는 동일 공통 시간축의 ns 단위 정수이다. LocalGrid는 지도 스냅샷 기준 시각이며, Track은 위치 및 속도가 정의되는 시각이다. 개별 센서 실측 시각과 마지막 검출 시각은 별도로 유지한다.
- Jetson 내부에서 ROS 2를 사용하지 않는다면 공통 monotonic clock을 사용할 수 있다. ROS 2를 사용한다면 시스템/ROS clock 및 시뮬레이션 시간 사용 여부를 명시하고 모든 메시지와 TF가 같은 시간축을 사용해야 한다. 서로 다른 clock의 ns 값을 그대로 비교하지 않는다.
- STM32 센서/자세 Timestamp는 State Estimation이 공통 시간축으로 변환하거나 변환 정보를 제공한다. 수신 시각만으로 측정 시각을 대체하지 않는다.
- LocalGrid와 Tracks는 비동기로 발행할 수 있지만 같은 odom/epoch를 사용한다. 같은 ID 연결이 유효한 시간 관계인지 검사할 수 있어야 한다. 동적 라벨이 붙은 셀과 Track이 일치하지 않으면 해당 셀을 보수적으로 Occupied로 유지한다.
- `sequence`는 스트림별로 증가시키며 재시작 또는 epoch 변경 처리를 정의한다. High-level은 오래된 패킷, 중복, NaN/Inf, 잘못된 shape, 다른 frame/epoch를 검사한다.
- 300 ms는 초기 메시지 수신/상태 기준 검사 설정값이지 안전이 입증된 허용 지연이 아니다. 셀별 age 및 Track의 `last_observed_ns`에 의한 실제 관측 노후화는 별도로 검사한다. 신뢰할 수 없는 관측에서 전진을 계속하지 않는다.

### 7.1 PerceptionHealth

센서 상태는 최소한 아래 의미 정보를 전달한다. 별도 메시지 또는 LocalGrid/Tracks와 함께 전달하는 Header 확장으로 구현할 수 있다.

```yaml
perception_health:
  stamp_ns: 10500000000
  frame_epoch: 0
  valid: true
  lidar_valid: true
  depth_valid: true
  pose_transform_valid: true
  tracking_valid: true
  lidar_last_measurement_ns: 10420000000
  depth_last_measurement_ns: 10480000000
  error_code: 0
```

측정 이력이 없는 시각은 명시적으로 absent 처리하거나 협의한 sentinel을 사용한다. `error_code`의 의미/종류는 구현팀이 정의하여 공유한다. `valid=true`는 파이프라인 출력이 유효하다는 뜻이지 전체 지도 영역의 주행 안전을 보증하지 않는다. 한 센서 장애 시 남은 센서만으로 제한 동작하는 경우 해당 상태와 Unknown 영역을 명시한다. 최종 주행 가능 여부는 High-level 및 Low-level 안전 로직이 결정한다.

## 8. 전송 형식 및 연산 환경

본 명세는 물리적 의미와 논리 데이터 형식을 정의한다. ROS 2 사용 여부, 실제 메시지 패키지명, QoS 및 프로세스 간 통신 방식은 아직 확정되지 않았다. 모든 데이터를 Jetson 내부에서 공유하고 STM32로는 최종 속도 명령 및 Low-level에 필요한 상태 정보만 전송한다.

ROS 2를 사용할 경우 기본 점유 배열과 메타데이터는 `nav_msgs/msg/OccupancyGrid`와 대응 가능하다. age, ID, mask, epoch, valid 및 Health는 별도 사용자 정의 메시지 또는 동기화 가능한 확장 메시지가 필요하다. ROS 2를 사용하지 않는 경우 동일한 필드를 갖는 Python/C++ 구조체와 공유 메모리 또는 IPC로 구현 가능하다.

| 데이터 | 한 프레임의 배열 Payload |
|---|---:|
| occupancy (int8) | 40,000 B |
| age_ms (uint16) | 80,000 B |
| dynamic_id (int32) | 160,000 B |
| observation_mask (uint8) | 40,000 B |
| 필수 점유 + 동적 ID | 200,000 B |
| 모든 배열 합계 | 320,000 B |

전체 배열 사용 시 10 Hz에서 3.2 MB/s, 20 Hz에서 6.4 MB/s (십진 단위, 헤더/복사/직렬화 비용 제외)이다. Tracks는 장애물 수에 따라 달라진다. JSON/YAML 문자열은 설명·테스트용이며 실시간 40,000개 배열의 텍스트 직렬화는 기본 전송 방식으로 권장하지 않는다.

배열 수신 측 기준: 동일 shape, C-contiguous row-major, dtype 일치, snapshot 중 데이터가 바뀌지 않도록 소유권/동기화 처리. 바이트 전송이 필요하면 endianness(초기 제안 little endian), 정렬, 버전 및 길이 검사까지 합의한다. 최신 메시지 중심 처리로 대기열에 오래된 데이터가 쌓이지 않게 한다.

## 9. MPPI 내부 처리 및 책임 범위 (Perception 참고)

MPPI는 LocalGrid의 실제 점유와 Unknown을 구분하고, 로봇 Footprint 및 상태/예측 불확실성을 이용하여 충돌 여부와 장애물 접근 비용을 계산한다. 초기에는 원형 충돌 반경 0.25 m를 시뮬레이션용으로 사용하며 실제 안전 반경으로 확정하지 않았다. 실제 Footprint와 밸런싱 운동에 따른 수평 투영 영역을 검증할 예정이다.

- 정적 지도: 원본 점유 정보로 거리장 및 Inflation을 생성한다. 사전 지도와 합칠 때 지도 원점 및 map↔odom 변환을 일치시킨다. 새 관측 또는 Unknown이 사전 지도와 충돌하는 경우 별도 갱신 정책을 적용한다.
- 동적 지도: 유효 Track의 예측 위치와 크기 및 불확실성을 각 Rollout의 미래 시각에 맞춰 평가한다. 전체 시간별 Costmap을 실제로 생성하지 않고 분석적으로 거리를 계산할 수도 있다.
- Unknown: 초기 실제 운용에서는 미확인 영역으로의 새로운 이동을 제한한다. 기존에 로봇이 점유하는 영역, 초기 확인 공간, 제자리 회전으로 새로 관측할 공간의 정책은 안전 검증 후 구체화한다.
- 후진: 후방 낮은 장애물에 대한 관측 한계 때문에 초기에는 원칙적으로 제한하며, 검증된 공간 및 안전 조건에서만 허용한다.
- 최종 제어: MPPI가 생성한 명령 시퀀스 중 첫 선속도·각속도 명령만 STM32에 전송한다. 장애물 회피 후보가 없거나 데이터가 유효하지 않으면 안전 정지 요청을 수행한다. 정지 명령은 순간 정지나 외부에서 접근하는 장애물에 대한 무충돌을 보증하지 않는다.

Perception 팀이 MPPI 비용 가중치, Inflation 반경, 로봇 동역학, 미래 제어 입력 시퀀스, Global Planner, 최종 안전 제어를 구현할 필요는 없다.

## 10. 통합 검증 계획 및 제출물

### 10.1 테스트 케이스

가능하면 동일한 로그를 두 팀에서 재생하여 좌표와 시간의 해석이 일치하는지 먼저 검증한다. 아래는 기능 합격 조건이며 정량 허용 오차는 실제 센서 성능 측정 후 합의한다.

| ID | 시험 | 합격 확인 사항 |
|---|---|---|
| P01 | 단일 장애물 및 인공 격자 | X/Y 부호, origin, row-major 및 격자 인덱스 일치 |
| P02 | 로봇 전진/제자리 회전, 고정 장애물 | odom 장애물 위치가 로봇과 함께 회전/이동하지 않음; 가짜 장애물 속도 최소화 |
| P03 | 높이 5/10/20/30/40 cm 박스 등 | 전방 검출 가능 범위와 측후방 사각지대 기록; 낮은 장애물 미검출을 Free로 오인하지 않음 |
| P04 | 직립 및 실제 허용 범위 내 Pitch 변화 | 바닥 오검출, 낮은 장애물 제거 여부 및 위치 오차 기록 |
| P05 | 낮은 장애물에 접근하여 Depth Min-Z 진입 | 관측값 소실 직후 Occupied가 근거 없이 Free로 바뀌지 않음 |
| P06 | 낮은 장애물을 본 후 로봇 회전 | 과거 장애물의 odom 위치 유지, age 증가; LiDAR에 의한 잘못된 clearing 없음 |
| P07 | 동적 장애물의 일정 속도 이동 | ID 유지, odom 속도 방향·단위 일치, radius가 관측 외형을 포함 |
| P08 | 동적 장애물 가려짐/재등장 | coasting 및 마지막 실제 검출 시각 구분; 배경 Unknown 보존 |
| P09 | Rolling Window 이동 | origin과 배열 동시 갱신, 기존 장애물의 월드 위치 유지 |
| P10 | 센서/TF 단절, stale 데이터, odom reset | 유효성 및 epoch 변경 전달; 오래된 메시지/좌표 혼용 방지 |
| P11 | 장애물 없음 / 추적 실패 | 정상 빈 리스트와 invalid 추적 시스템을 구분 |
| P12 | 동적 장애물과 벽의 겹침 | 동적 ID 분리 후 정적 벽의 점유가 제거되지 않음 |

실기 시험은 HW/Low-level 팀과 안전 조건을 협의하고, 필요하면 로봇 고정/보조 지지 상태에서 센서 관측부터 검증한다. 센서 사각지대에 물체를 두고 실제 로봇을 무조건 주행시키는 시험을 요구하지 않는다.

### 10.2 Perception 팀에서 공유해 줄 결과물

- 실제 센서 모델/설정 및 Extrinsic 정보, 좌표 변환 규약, Clock 정의.
- LocalGrid / DynamicTracks / Health 메시지 또는 구조체 정의 및 샘플 송신 코드.
- 실제 또는 모의 데이터 예제: 정상 지도, 낮은 장애물, 미관측 영역, 이동 장애물, 빈 장애물 리스트, 센서 invalid.
- 가능하면 원본 센서와 추정 자세를 동기화한 짧은 재생용 로그 및 대응 LocalGrid/Tracks 결과.
- 실측 갱신 주기, 센서 측정부터 출력까지의 지연(중앙값 및 상위 지연 등), 유효 관측 범위, 장애물 검출 최소 크기, 오검출/미검출 조건.
- 위 시험 케이스의 결과와 현재 구현이 지원하지 않는 기능/예외 상황.

## 11. 구현 우선순위

| 단계 | 구현 범위 | 통합 목표 |
|---|---|---|
| P0 | 공통 frame/time 정의, 센서 원점 확인, 모의 LocalGrid | 두 팀 독립 개발 시작 |
| P1 | 실제 LocalGrid, 3값 점유, 자세 보정, 유효성 보고 | 정적 장애물 MPPI 연동 |
| P2 | 관측 정보 유지, 사각지대 처리, age/mask | 불완전 센서 관측 대응 |
| P3 | DynamicTracks 및 dynamic_id | 시간 기반 동적 장애물 회피 |
| P4 | 불확실성, 가려짐 대응, 지연·성능 검증 | 실제 통합 시험 및 튜닝 |

P2 이전에는 관측 근거가 부족한 영역을 Free로 출력하지 않는다. P3 이전에는 동적 장애물의 미래 위치를 추정할 수 없으므로 현재 관측 기반의 제한적인 회피만 가능하며, 동적 회피 완료로 판단하지 않는다.

## 12. 협의가 필요한 항목 (미확정)

- [ ] LiDAR의 실제 모델/0° 방향/각도 증가 방향 및 스캔 원점, 유효 거리와 실제 스캔 주파수.
- [ ] Depth Camera의 실제 Depth Optical Frame 원점 및 RGB 정렬 여부, 해상도/FPS/Min-Z/유효 거리.
- [ ] State Estimation의 odom 자세 출력, Roll/Pitch/Yaw 및 시간 보간 가능 여부, odom reset 처리.
- [ ] 최소 검출해야 하는 장애물 높이/폭과 지면 조건, 장애물 외형/높이 투영 기준, Free 판정 근거.
- [ ] 센서별 clearing/persistence, Free aging, Track 유지 시간과 신뢰도 및 속도 유효성 판정 기준.
- [ ] ROS 2 또는 대체 IPC 선택, 메시지/토픽 이름, Clock 및 전송 상세 규격.
- [ ] 10~20 Hz 목표 주기와 300 ms 초기 데이터 나이 제한의 실측 검증 및 변경.
- [ ] 실제 최종 속도 범위, Footprint 및 안전거리 변경에 따른 지도 사양 재검토 (High-level + Low-level).

## 13. 최종 요약 (Perception 팀 요청사항)

**필수 기본 출력:** odom 기준, 4×4 m / 2 cm / 200×200 `int8` Local Occupancy Grid. Free=0, Occupied=100, Unknown=-1. Inflation 전의 점유 정보와 Timestamp, Sequence, Origin, Resolution, Frame, Valid를 함께 제공한다. 센서 자세 보정, 낮은 장애물 보존, 미관측 영역 구분은 반드시 수행한다.

**동적 회피 출력:** 동일 odom 기준의 Dynamic Obstacle Tracks (ID, x, y, vx, vy, radius, 기준 시각, 마지막 관측 시각, 속도 유효성, 추적 상태)와 LocalGrid의 동적 셀 연결 정보. 가능하면 공분산과 신뢰도를 추가한다.

**권장 확장:** 셀별 관측 나이와 관측 종류/높이 범위를 나타내는 Observation Mask. 센서 상태 및 자세 변환 유효성은 반드시 전달한다.

**High-level 담당:** 사전 지도 및 글로벌 경로, 미래 장애물 위치 예측, Footprint 및 Inflation, MPPI Cost Function 및 속도 명령 최적화. Perception 팀은 미래 Costmap 전체나 MPPI 비용 계산을 구현할 필요가 없다.

본 문서는 인터페이스 기준안으로 사용하고, 위 미확정 항목에 대한 회신 후 전송 세부 형식과 정량 검증 기준을 확정한다.
