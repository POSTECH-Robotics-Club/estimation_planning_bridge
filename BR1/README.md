> **BR1 연동판** · [빠른 시작](QUICKSTART_KO.md) · 이 압축본은 실행용 발췌본이며 1~22절은 전체 연구 저장소의 설명입니다.

# Self-Balancing Robot State Estimation

MuJoCo 기반 2륜 self-balancing robot의 상태추정(state estimation) 연구 코드를 팀원 간 공유하기 위한 패키지입니다.

이 저장소의 핵심 목적은 다음 세 가지입니다.

1. MuJoCo + LQR 기반 nominal simulation과 dataset 생성
2. identified affine Kalman filter / nonlinear UKF baseline 구축 및 검증
3. nominal process-model mismatch를 학습하는 causal CNN을 이용한 보정 가능성 평가

현재 package는 **source code + MuJoCo assets 중심**입니다. 대용량 dataset, trained checkpoint, experiment output은 기본 zip에 포함하지 않을 수 있습니다.

---

## 1. Research Structure

현재 코드는 하나의 직선 pipeline이라기보다 공통 baseline에서 두 learning/evaluation branch로 나뉩니다.

```text
                         ┌───────────────────────────────┐
                         │       MuJoCo + LQR            │
                         └──────────────┬────────────────┘
                                        │
                                        ▼
                         aligned nominal dataset
                                        │
                                        ▼
                         nominal dynamics identification
                         x[k+1] = A x[k] + B u[k] + c
                                        │
                  ┌─────────────────────┴─────────────────────┐
                  │                                           │
                  ▼                                           ▼
        identified affine KF                       nonlinear UKF baseline
                  │
                  ▼
       onset / innovation diagnostics
                  │
         ┌────────┴─────────┐
         │                  │
         ▼                  ▼
 general residual CNN   randomized MuJoCo dataset
         │                  │
         ▼                  ▼
 CNN-corrected KF       process-residual dataset
 validation                 │
                            ▼
                  IMU + encoder CNN v1
                            │
                            ▼
                  CNN vs History Ridge
                            │
                            ▼
                    held-out test
```

중요한 점은 CNN이 robot state를 직접 출력하도록 설계된 것이 아니라는 것입니다.

> CNN의 기본 연구 역할은 **nominal process model이 놓치는 residual을 causal하게 예측하는 것**입니다.

---

## 2. Repository Layout

권장 공유 구조는 다음과 같습니다.

```text
state_estimation_code_sharing/
├── README.md
├── requirements.txt
│
├── scripts/
│   ├── run_headless_lqr.py
│   ├── lqr_gain_calculator.py
│   ├── collect_ukf_slip_dataset.py
│   ├── collect_cnn_randomized_dataset.py
│   ├── fit_nominal_dynamics.py
│   ├── replay_affine_kf_torque_v1.py
│   ├── replay_nominal_ukf_v2.py
│   ├── evaluate_affine_kf_heldout_test.py
│   ├── analyze_first5ms_dynamics_residual.py
│   ├── fit_onset_residual_correction.py
│   ├── evaluate_affine_kf_onset_corrected.py
│   ├── analyze_innovation_covariance_channels.py
│   ├── calibrate_selective_q_validation.py
│   ├── print_onset_validation_summary.py
│   ├── build_cnn_process_residual_dataset.py
│   ├── train_cnn_process_residual.py
│   ├── train_cnn_process_residual_v1_imu_encoder.py
│   ├── compare_cnn_v1_history_ridge_validation.py
│   ├── evaluate_cnn_v1_heldout_test.py
│   └── evaluate_cnn_corrected_kf_validation.py
│
├── src/
│   ├── estimation/
│   │   ├── __init__.py
│   │   ├── ukf.py
│   │   ├── robot_dynamics.py
│   │   ├── balancing_robot_ukf.py
│   │   └── mujoco_bridge.py
│   │
│   └── simulation/
│       ├── scene.xml
│       ├── robot_cad.xml
│       ├── robot_lqr.py
│       └── meshes/
│           └── balancing_robot_combined/
│
├── examples/
├── datasets/        # generated locally
├── models/          # generated locally
└── runs/            # evaluation outputs
```

`src/simulation/`이 MuJoCo model의 canonical location입니다.

모든 command는 가능하면 repository root에서 실행하십시오.

---

## 3. Installation

Python virtual environment 사용을 권장합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate

python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

현재 공유 환경에서 확인한 package version:

```text
numpy==2.2.6
pandas==2.3.1
scipy==1.15.3
matplotlib==3.10.5
mujoco==3.4.0
torch==2.12.1
scikit-learn==1.7.2
joblib==1.5.3
```

CNN 학습은 CPU에서도 가능하지만 CUDA 사용을 권장합니다. 대부분의 CNN script는 `--device auto`를 지원합니다.

---

## 4. First Check: MuJoCo + LQR Smoke Test

Estimator나 CNN을 실행하기 전에 simulation model과 LQR controller가 정상인지 먼저 확인합니다.

```bash
mkdir -p runs

python3 scripts/run_headless_lqr.py \
  --duration 3 \
  --control-hz 200 \
  --print-hz 10 \
  --log-hz 50 \
  --speed 0 \
  --yaw 0 \
  --initial-pitch-deg 2 \
  --initial-pitch-axis y \
  --log-csv runs/smoke_lqr.csv
```

정상적인 경우:

- `src/simulation/scene.xml` load 성공
- `robot_cad.xml`과 STL mesh load 성공
- 2개의 wheel actuator 정상
- 약 `+2 deg`의 초기 pitch가 LQR에 의해 `0 deg` 부근으로 안정화
- `runs/smoke_lqr.csv` 생성

공유본 검증에서는 2 deg 초기 pitch가 3 s 내에 거의 0 deg로 수렴했습니다.

---

## 5. Canonical State Convention

Estimator에서 사용하는 6-state convention:

```text
x = [s, v, theta, omega, b_g, b_s]
```

| State | Meaning | Unit |
|---|---|---|
| `s` | forward position | m |
| `v` | true body-forward velocity | m/s |
| `theta` | pitch angle | rad |
| `omega` | pitch angular velocity | rad/s |
| `b_g` | gyro bias | rad/s |
| `b_s` | slip-induced encoder velocity error | m/s |

Simulation에서 slip label은 다음처럼 정의합니다.

```text
b_s = wheel_forward_velocity_true - body_forward_velocity_true
```

즉 `b_s`는 wheel encoder 기반 속도와 실제 body forward velocity의 차이를 나타냅니다.

---

## 6. Measurement Convention

기본 6-state KF/UKF measurement model:

```text
gyro       : z_g = omega + b_g + n_g
encoder    : z_e = v + b_s + n_e
vision pos : z_p = s + n_p
vision vel : z_v = v + n_v
```

Simulation baseline에서는 observability 및 estimator 검증을 위해 pseudo-vision measurement를 사용할 수 있습니다.

반면 `train_cnn_process_residual_v1_imu_encoder.py`는 hardware-oriented v1으로서 vision을 predictor input에서 제외합니다.

---

## 7. Critical Timing / Control Alignment

이 프로젝트에서 가장 중요한 구현 규칙 중 하나입니다.

`collect_ukf_slip_dataset.py`의 기본 row semantics:

```text
row k:
    measurement / ground-truth state = interval k의 END 시점
    actuator torque                  = interval k 동안 적용된 평균 torque
```

따라서 원본 collector CSV는 다음 transition을 나타냅니다.

```text
state at row k-1
      │
      │ torque stored in row k
      ▼
state at row k
```

즉 transition `k-1 -> k`에는 **row k의 torque**가 대응합니다.

KF replay에서는 이를 `end-row` alignment라고 부릅니다.

```text
--control-column actuator_torque_sum_nm
--control-alignment end-row
```

반면 `fit_nominal_dynamics.py`는 transition `x[k] -> x[k+1]`에 row `k`의 control을 사용합니다. 따라서 원본 end-row dataset의 torque를 그대로 넣어 dynamics identification을 하면 한 step misalignment가 발생할 수 있습니다.

System identification용 dataset에는 다음처럼 next-transition control column을 만들어 사용하는 것을 권장합니다.

```bash
python3 - <<'PY'
import pandas as pd

src = "datasets/ukf_nominal_v001.csv"
out = "datasets/ukf_nominal_v001_aligned.csv"

df = pd.read_csv(src)

df["actuator_torque_for_next_transition_nm"] = (
    df.groupby("episode", sort=False)["actuator_torque_sum_nm"].shift(-1)
)

df = df.dropna(subset=["actuator_torque_for_next_transition_nm"]).copy()
df.to_csv(out, index=False)

print("saved:", out)
PY
```

이 aligned file에서는:

```text
row k state  -- row k control --> row k+1 state
```

가 됩니다.

> Control alignment를 확인하지 않고 데이터를 한 row shift하거나 그대로 fitting하지 마십시오.  
> 이 오류는 dynamics identification과 KF replay 결과를 모두 왜곡할 수 있습니다.

---

## 8. Wheel / Actuator Sign Convention

현재 CAD/MuJoCo model의 기본 forward convention:

```text
wheel_forward_velocity
    = wheel_radius * (-left_joint_rate + right_joint_rate) / 2

forward_actuator_torque
    = -left_actuator_force + right_actuator_force
```

MuJoCo XML, wheel joint axis, actuator definition을 변경했다면 positive-pulse test로 sign을 다시 확인하십시오.

---

# 9. Baseline Workflow

## 9.1 Nominal Dataset Collection

```bash
mkdir -p datasets

python3 scripts/collect_ukf_slip_dataset.py \
  --model src/simulation/scene.xml \
  --out datasets/ukf_nominal_v001.csv \
  --episodes 30 \
  --duration 10 \
  --control-hz 200 \
  --cmd-mode random_step \
  --max-speed 0.08 \
  --max-yaw 0 \
  --init-yaw-deg 0 \
  --seed 0
```

이 dataset은 다음 용도로 사용됩니다.

- sign / timing verification
- nominal dynamics identification
- affine KF replay
- nonlinear UKF replay
- held-out estimator evaluation

---

## 9.2 Create Transition-Aligned Identification Dataset

위 Section 7의 alignment step을 수행하여:

```text
datasets/ukf_nominal_v001_aligned.csv
```

을 생성합니다.

---

## 9.3 Fit Nominal Affine Dynamics

식별하는 model:

```text
x[k+1] = A_d x[k] + B_d u[k] + c + w[k]
```

예시:

```bash
mkdir -p models

python3 scripts/fit_nominal_dynamics.py \
  --csv datasets/ukf_nominal_v001_aligned.csv \
  --out-dir models/nominal_dynamics_v001 \
  --states state_position_true_m,state_velocity_true_m_s,state_pitch_true_rad,state_pitch_rate_true_rad_s \
  --controls actuator_torque_for_next_transition_nm \
  --rollout-horizon 200
```

주요 output:

```text
models/nominal_dynamics_v001/
├── nominal_dynamics.npz
├── identification_report.json
└── prediction / rollout metrics and plots
```

`fit_nominal_dynamics.py`는 one-step prediction과 multi-step rollout을 함께 확인하기 위한 script입니다.

---

## 9.4 Affine KF Replay

Original end-row collector CSV를 replay하는 예시:

```bash
python3 scripts/replay_affine_kf_torque_v1.py \
  --csv datasets/ukf_nominal_v001.csv \
  --model models/nominal_dynamics_v001/nominal_dynamics.npz \
  --out runs/kf_affine/replay.csv \
  --control-column actuator_torque_sum_nm \
  --control-alignment end-row \
  --warmup-steps 20
```

Affine KF state:

```text
[s, v, theta, omega] : identified affine dynamics
b_g                   : gyro-bias augmented state
b_s                   : slip augmented state
```

---

## 9.5 Held-Out Affine KF Evaluation

```bash
python3 scripts/evaluate_affine_kf_heldout_test.py \
  --identification-report models/nominal_dynamics_v001/identification_report.json \
  --model models/nominal_dynamics_v001/nominal_dynamics.npz \
  --out-dir runs/kf_affine_heldout_test \
  --warmup-steps 50 \
  --q-scale 1.0 \
  --control-column actuator_torque_sum_nm \
  --control-alignment end-row
```

평가 항목:

```text
posterior state RMSE
NIS
NEES
95% coverage
```

시간 구간별 metric:

```text
overall
onset      : 0–50 ms after command change
recovery   : 50–100 ms
steady     : >100 ms
```

---

## 9.6 Nonlinear UKF Comparison Baseline

```bash
python3 scripts/replay_nominal_ukf_v2.py --help
```

`replay_nominal_ukf_v2.py`는 `src/estimation/robot_dynamics.py`의 nonlinear physical model을 사용하는 comparison baseline입니다.

주요 목적:

- UKF numerical implementation 검증
- dynamics sign / scale 검증
- Q/R 및 observability 검토
- identified affine model과 analytic nonlinear model 비교

현재 learning pipeline의 primary dynamics model과 동일하다고 가정하지 마십시오.

---

# 10. Onset / Transient Diagnostics

Command change 직후 process mismatch를 분석하는 script:

```text
analyze_first5ms_dynamics_residual.py
fit_onset_residual_correction.py
evaluate_affine_kf_onset_corrected.py
analyze_innovation_covariance_channels.py
calibrate_selective_q_validation.py
print_onset_validation_summary.py
```

`fit_onset_residual_correction.py`는 baseline과 onset correction을 validation-safe하게 비교하기 위한 code입니다.

개념적으로:

```text
M0 : baseline affine KF
M1 : onset mean correction + baseline Q
M2 : onset mean correction + onset-specific Q
```

실제 command option은 다음으로 확인하십시오.

```bash
python3 scripts/fit_onset_residual_correction.py --help
python3 scripts/evaluate_affine_kf_onset_corrected.py --help
```

---

# 11. Randomized Process-Residual Dataset

## 11.1 Domain-Randomized MuJoCo Collection

```bash
python3 scripts/collect_cnn_randomized_dataset.py \
  --model src/simulation/scene.xml \
  --out datasets/cnn_randomized_train_v001.csv \
  --episodes 200 \
  --duration 10 \
  --control-hz 200 \
  --cmd-mode random_step \
  --max-speed 0.08 \
  --max-yaw 0 \
  --init-yaw-deg 0 \
  --body-mass-scale-min 0.90 \
  --body-mass-scale-max 1.10 \
  --body-inertia-scale-min 0.85 \
  --body-inertia-scale-max 1.15 \
  --friction-min 0.50 \
  --friction-max 1.20 \
  --slope-deg-min -5 \
  --slope-deg-max 5 \
  --actuator-command-scale-min 0.90 \
  --actuator-command-scale-max 1.10 \
  --disturbance-prob 0.70 \
  --disturbance-force-max-n 1.5 \
  --disturbance-pitch-moment-max-nm 0.05 \
  --seed 1000
```

Randomization label인 `domain_*`, disturbance ground-truth column은 diagnostic용입니다. 기본 CNN predictor input으로 사용하지 않습니다.

---

## 11.2 Build Process-Residual Targets

```bash
python3 scripts/build_cnn_process_residual_dataset.py \
  --csv datasets/cnn_randomized_train_v001.csv \
  --model models/nominal_dynamics_v001/nominal_dynamics.npz \
  --out datasets/cnn_randomized_train_v001_process_residual.csv \
  --warmup-steps 20 \
  --control-column actuator_torque_sum_nm \
  --control-alignment end-row
```

이 script는 randomized plant trajectory에 fixed nominal identified model을 적용하여 process residual target을 생성합니다.

---

# 12. Learning Branch A — General Process-Residual CNN

`train_cnn_process_residual.py`는 broader simulation sensor interface를 사용하는 general process-residual CNN입니다.

기본 개념:

```text
r[k] = x_true[k] - f_nominal(x_true[k-1], u[k])
```

CNN input은 `k-1`까지의 causal sensor history와 현재 control context입니다. 현재 measurement `z[k]`는 residual prediction에 사용하지 않습니다.

예시:

```bash
python3 scripts/train_cnn_process_residual.py \
  --identification-report models/nominal_dynamics_v001/identification_report.json \
  --model models/nominal_dynamics_v001/nominal_dynamics.npz \
  --correction-model models/onset_correction_v001/onset_residual_correction.npz \
  --out-dir models/cnn_process_residual_v001 \
  --history 32 \
  --epochs 100 \
  --batch-size 512
```

이 trainer는 `evaluate_cnn_corrected_kf_validation.py`의 dependency이므로 현재 코드에서 제거하면 안 됩니다.

---

## 12.1 CNN-Corrected KF Validation

`evaluate_cnn_corrected_kf_validation.py`는 estimator-level integration test입니다.

동일한 measurement, Q, R, initial covariance, Kalman update를 사용하고 process mean correction만 바꿉니다.

```text
M0_NOMINAL
x^- = A x^+ + B u + c

M1_LINEAR
x^- = A x^+ + B u + c + g D Δu

M2_CNN
x^- = A x^+ + B u + c + r_CNN
```

예시:

```bash
python3 scripts/evaluate_cnn_corrected_kf_validation.py \
  --identification-report models/nominal_dynamics_v001/identification_report.json \
  --model models/nominal_dynamics_v001/nominal_dynamics.npz \
  --correction-model models/onset_correction_v001/onset_residual_correction.npz \
  --cnn-checkpoint models/cnn_process_residual_v001/cnn_process_residual.pt \
  --out-dir runs/cnn_kf_validation_v001 \
  --warmup-steps 50
```

이 script는 validation episode만 replay하도록 설계되어 있습니다.

---

# 13. Learning Branch B — CNN v1: IMU + Encoder

`train_cnn_process_residual_v1_imu_encoder.py`는 현재 hardware-oriented v1 trainer입니다.

목표는 real robot에서 vision이 없어도 확보 가능한 signal로 process residual을 예측할 수 있는지 검증하는 것입니다.

## 13.1 Temporal Sensor Inputs

IMU-equivalent inputs:

```text
gyro_x_meas_rad_s
gyro_y_meas_rad_s
gyro_z_meas_rad_s
acc_x_meas_m_s2
acc_y_meas_m_s2
acc_z_meas_m_s2
```

Wheel encoder inputs:

```text
enc_l_vel_meas_rad_s
enc_r_vel_meas_rad_s
```

Current controller context:

```text
speed_setpoint_m_s
lqr_motor_vel_cmd_rad_s
ctrl_l_rad_s
ctrl_r_rad_s
```

Default targets:

```text
target_process_residual_velocity_m_s
target_process_residual_pitch_rate_rad_s
```

기본 predictor에는 다음 정보가 들어가지 않습니다.

```text
vision_*
state_* truth
target_*
nominal_pred_*
domain_*
disturbance_* labels
```

---

## 13.2 Causality Convention

Target residual `r_k`가 transition `(k-1 -> k)`에 대응할 때:

```text
sensor history : rows [k-H, ..., k-1]
current context: row k command / setpoint
measurement z[k]: NOT USED by CNN
```

즉 CNN prediction은 KF measurement update 전에 사용할 수 있는 구조입니다.

```text
x[k-1]^+
    │
    ├─ nominal prediction
    ├─ causal CNN residual prediction
    ▼
x[k]^-
    │
    └─ measurement z[k]
    ▼
x[k]^+
```

---

## 13.3 Train CNN v1

```bash
python3 scripts/train_cnn_process_residual_v1_imu_encoder.py \
  --csv datasets/cnn_randomized_train_v001_process_residual.csv \
  --out-dir models/cnn_process_residual_v1_imu_encoder \
  --history 32 \
  --epochs 100 \
  --batch-size 512 \
  --device auto \
  --save-validation-predictions
```

Default 200-episode split:

```text
140 train
30 validation
30 untouched test
```

Trainer는 test split을 저장하지만 test performance를 열지 않습니다.

---

## 13.4 CNN vs Same-Information History Ridge

CNN의 성능 향상이 단순 history 정보량 때문인지 확인하기 위해 Ridge baseline과 비교합니다.

Ridge는 CNN과 동일하게:

```text
flattened sensor history [k-H ... k-1]
+ current controller context
```

만 사용합니다.

```bash
python3 scripts/compare_cnn_v1_history_ridge_validation.py \
  --csv datasets/cnn_randomized_train_v001_process_residual.csv \
  --cnn-checkpoint models/cnn_process_residual_v1_imu_encoder/cnn_process_residual_v1_imu_encoder.pt \
  --out-dir runs/cnn_v1_ridge_validation \
  --save-validation-predictions
```

Ridge artifact는 기본적으로 다음 위치에 저장됩니다.

```text
runs/cnn_v1_ridge_validation/ridge_history_v1.joblib
```

---

## 13.5 One-Time Held-Out Test

Validation decision과 Ridge alpha가 모두 freeze된 뒤에만 test set을 엽니다.

```bash
python3 scripts/evaluate_cnn_v1_heldout_test.py \
  --csv datasets/cnn_randomized_train_v001_process_residual.csv \
  --cnn-checkpoint models/cnn_process_residual_v1_imu_encoder/cnn_process_residual_v1_imu_encoder.pt \
  --ridge-artifact runs/cnn_v1_ridge_validation/ridge_history_v1.joblib \
  --out-dir runs/cnn_v1_heldout_test \
  --confirm-open-test
```

`--confirm-open-test`가 없으면 held-out test를 실행하지 않습니다.

> Test 결과를 본 뒤 architecture, feature, alpha, history length 등을 다시 tuning했다면 해당 test set은 더 이상 final test가 아닙니다.

---

# 14. Two CNN Implementations: Do Not Confuse Them

| File | Role |
|---|---|
| `train_cnn_process_residual.py` | general/full residual CNN; estimator-level CNN correction branch에서 사용 |
| `train_cnn_process_residual_v1_imu_encoder.py` | IMU + encoder + controller signal만 사용하는 hardware-oriented v1 |

현재 `evaluate_cnn_corrected_kf_validation.py`는 `train_cnn_process_residual.py`의 model implementation을 import합니다.

따라서 **CNN v1 held-out branch와 general CNN-KF integration branch는 현재 완전히 동일한 checkpoint pipeline이 아닙니다.**

이 차이는 향후 두 branch를 통합할 때 명시적으로 해결해야 합니다.

---

# 15. Script Reference

## Simulation / Data Collection

| Script | Role |
|---|---|
| `run_headless_lqr.py` | MuJoCo + LQR smoke test / logging |
| `lqr_gain_calculator.py` | LQR gain 계산 및 controllability check |
| `collect_ukf_slip_dataset.py` | aligned nominal sensor/control dataset 생성 |
| `collect_cnn_randomized_dataset.py` | domain-randomized dataset 생성 |

## Model / State Estimation

| Script | Role |
|---|---|
| `fit_nominal_dynamics.py` | affine `A, B, c, Q` identification |
| `replay_affine_kf_torque_v1.py` | six-state identified affine KF replay |
| `evaluate_affine_kf_heldout_test.py` | held-out RMSE / NIS / NEES / coverage |
| `replay_nominal_ukf_v2.py` | nonlinear physical-model UKF comparison baseline |

## Onset / Consistency Diagnostics

| Script | Role |
|---|---|
| `analyze_first5ms_dynamics_residual.py` | onset 직후 dynamics residual 분석 |
| `fit_onset_residual_correction.py` | onset residual correction fitting |
| `evaluate_affine_kf_onset_corrected.py` | onset-corrected estimator evaluation |
| `analyze_innovation_covariance_channels.py` | innovation / covariance channel 분석 |
| `calibrate_selective_q_validation.py` | selective process-noise calibration |
| `print_onset_validation_summary.py` | onset validation 결과 요약 |

## Learning

| Script | Role |
|---|---|
| `build_cnn_process_residual_dataset.py` | nominal model residual label 생성 |
| `train_cnn_process_residual.py` | general residual CNN |
| `train_cnn_process_residual_v1_imu_encoder.py` | current IMU + encoder CNN v1 |
| `compare_cnn_v1_history_ridge_validation.py` | CNN vs same-information Ridge validation |
| `evaluate_cnn_v1_heldout_test.py` | one-time held-out CNN/Ridge test |
| `evaluate_cnn_corrected_kf_validation.py` | general CNN process correction의 KF-level validation |

---

# 16. `src/estimation` Library

## `ukf.py`

Scaled Unscented Kalman Filter numerical core.

## `robot_dynamics.py`

6-state nonlinear balancing-robot dynamics와 process-noise model.

## `balancing_robot_ukf.py`

Robot-specific UKF wrapper. Gyro, encoder, vision, optional learned slip measurement 등을 estimator에 연결합니다.

## `mujoco_bridge.py`

MuJoCo model/data에서 estimator용 signed encoder velocity, actuator torque, gyro quantity 등을 읽기 위한 adapter.

---

# 17. Data Leakage Rules

Learning result를 해석할 때 다음 원칙을 유지합니다.

1. Normalization statistics는 train episode에서만 계산
2. Ridge model은 train에서 fit
3. Ridge alpha / model selection은 validation에서 결정
4. Held-out test는 decision freeze 이후에만 open
5. CNN은 target transition의 current measurement `z[k]`를 사용하지 않음
6. `state_*_true`, `target_*`, `domain_*`, disturbance ground-truth label을 predictor input에 사용하지 않음
7. Test 결과를 본 뒤 tuning했다면 새로운 independent test set 필요

---

# 18. What Is Not Included

이 source-sharing package에는 대용량 artifact가 기본적으로 포함되지 않을 수 있습니다.

```text
datasets/*.csv
models/*.npz
models/*.pt
models/*.joblib
large runs/*
```

따라서 일부 evaluation command는 필요한 dataset/model이 없으면 즉시 실행되지 않습니다.

결과 재현까지 공유하려면 최소한 다음 artifact를 별도로 전달하는 것을 권장합니다.

```text
small nominal dataset
identification_report.json
nominal_dynamics.npz
onset_residual_correction.npz
general CNN checkpoint
CNN v1 checkpoint
Ridge artifact
representative metrics / split manifest
```

---

# 19. Sim-to-Real Notes

Simulation result를 실제 robot에 연결하기 전에 반드시 확인해야 하는 항목:

```text
IMU axis / sign / unit
encoder direction / gear ratio / wheel radius
controller command vs actual applied torque
sensor timestamps
control-loop timing
k-1 -> k alignment
communication / logging delay
real actuator dynamics
floor friction / wheel slip
plant parameter mismatch
```

현재 CNN v1의 intended signal mapping은 다음과 같습니다.

| Simulation signal | Real-system counterpart |
|---|---|
| `gyro_{x,y,z}_meas_rad_s` | IMU gyro |
| `acc_{x,y,z}_meas_m_s2` | IMU accelerometer |
| `enc_l_vel_meas_rad_s` | left wheel encoder velocity |
| `enc_r_vel_meas_rad_s` | right wheel encoder velocity |
| `speed_setpoint_m_s` | controller speed setpoint |
| `lqr_motor_vel_cmd_rad_s` | LQR/controller internal command |
| `ctrl_l_rad_s`, `ctrl_r_rad_s` | left/right motor command context |

Vision/D435i 계열 signal은 CNN v1의 필수 predictor input이 아닙니다. Vision을 추가할 경우 별도 configuration으로 분리하여 비교하는 것이 좋습니다.

---

# 20. Recommended Onboarding Order

처음 코드를 받은 팀원은 다음 순서로 보는 것을 권장합니다.

```text
1. requirements 설치
2. run_headless_lqr.py smoke test
3. collect_ukf_slip_dataset.py로 작은 dataset 생성
4. sign + row alignment 확인
5. transition-aligned CSV 생성
6. fit_nominal_dynamics.py
7. replay_affine_kf_torque_v1.py
8. replay_nominal_ukf_v2.py와 비교
9. onset / innovation diagnostics 확인
10. randomized dataset 생성
11. process-residual dataset 생성
12. CNN v1 training
13. CNN vs Ridge validation
14. decision freeze
15. held-out test
16. general CNN-KF integration branch 확인
```

처음부터 200 episode / 100 epoch training을 돌리지 말고, 2–3 episode smoke dataset으로 pipeline이 정상 연결되는지 먼저 확인하십시오.

---

# 21. Reproducibility Checklist

새 experiment를 공유할 때 최소한 다음 정보를 남기십시오.

```text
code / git version
MuJoCo XML version
random seed
dataset path
episode split
control frequency
row/control alignment
state columns
control columns
identified model path
Q / R configuration
CNN checkpoint
CNN history length
CNN feature list
validation / test policy
domain-randomization condition
hardware condition (if real robot)
```

결과 숫자만 남기지 말고 동일 결과를 다시 만들 수 있는 configuration과 artifact를 함께 보존하는 것을 원칙으로 합니다.

---

# 22. Cleanup Before Sharing

최종 zip/Git repository에는 generated cache나 OS metadata를 넣지 않는 것을 권장합니다.

```bash
find . -type d -name "__pycache__" -prune -exec rm -rf {} +
find . -type f -name "*.pyc" -delete
find . -type f -name "*:Zone.Identifier" -delete
```

Estimator package는 `src/estimation/`을 canonical location으로 유지하십시오. 동일한 파일이 top-level `estimation/`에 중복되어 있다면 공유본에서는 중복본을 제거하는 것을 권장합니다.

---

# 23. PC에서 MuJoCo 실행

압축 해제 후 scripts와 src가 보이는 BR1 폴더를 VSCode에서 연다. PowerShell에서 Python 3.12가 설치되어 있다면 다음을 실행한다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-bridge.txt
.\.venv\Scripts\python.exe scripts/check_br1.py
```

uv를 쓰는 경우 위 설치 명령 대신 다음을 사용한다.

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements-bridge.txt
```

직접 조종은 Windows 터미널에 초점을 둔다. W/S로 전후진, A/D로 좌우 회전, Space로 정지 목표, Q로 종료한다.

```powershell
.\.venv\Scripts\python.exe scripts/run_mppi_lqr.py
```

양방향 시험은 같은 폴더의 터미널 두 개에서 실행한다. 먼저 수신 클라이언트를 시작한다.

```powershell
.\.venv\Scripts\python.exe scripts/mppi_client.py --v 0.03 --omega 0.2
```

두 번째 터미널에서 시뮬레이션을 시작한다.

```powershell
.\.venv\Scripts\python.exe scripts/run_mppi_lqr.py --auto --duration 10
```

GUI 없이 시험하려면 --no-viewer를 추가한다. Ctrl+C로 클라이언트를 종료하면 최신 상태에 대응하는 명령이 300 ms를 넘긴 뒤 목표값이 0으로 돌아간다. 실제 속도는 즉시 0이 되지 않는다. 자동 모드에서 Space는 적용되지 않는다. 한 번에 상태 송신 프로세스 하나와 클라이언트 하나만 실행한다.

# 24. 시뮬레이션 데이터와 로그

- 기존 robot_lqr.py와 scene.xml을 유지했다. MuJoCo 자세로 균형을 잡고, MPPI 입력은 가상 엔코더와 자이로로 계산한다. 좌우 엔코더 부호는 collector에서 처리한다.
- 수평면에서 전방 속도는 엔코더 전방 속도에 바퀴 반경 × Pitch 각속도를 더해 근사한다. 주입한 자이로 Y축 편향을 알고 빼는 실험이다. 초기 직립을 가정하고 Z축 자이로를 적분한다. 실제 센서 편향 및 미끄러짐은 별도 보정이 필요하다.
- runs/sim_*.jsonl에 5 ms마다 측정값, 추정 상태, 명령, 모터 입력과 검증용 reference를 저장한다. reference는 UDP로 송신하지 않는다. reference의 선속도는 차체 원점, x/y는 차축 중점 기준이다. terminal의 [MPPI]와 [REF]를 구분한다.
- 기존 MuJoCo 바퀴 반경은 0.037 m이고 실물 BR1은 0.05855 m다. 시뮬레이션용 모델과 gain을 실물에 이식하지 않는다.

# 25. 팀원 데이터 로깅과 연결

PC 재생, Jetson UDP 수신, 단독 시리얼 수신, UKF 중 한 가지를 선택한다. 아래 python은 패키지를 설치한 인터프리터다. Windows에서는 .\.venv\Scripts\python.exe를 쓰면 된다. 출력 파일은 덮어쓰지 않으므로 매번 새 이름을 지정한다. 수신 측은 먼저 python scripts/mppi_client.py --monitor 를 실행한다.

## 25.1 CSV 재생

```bash
python scripts/br1_state.py --csv examples/synthetic_raw200.csv --log runs/replay.jsonl
```

예제는 합성된 2초 곡선 주행이며 MCU 시간의 32비트 래핑을 포함한다. 실제 기록은 --csv 뒤에 팀의 *_raw200.csv 경로를 지정한다. --fast는 대기 없이 변환한다. 입력 주기를 근사 재생하며 출력은 10 ms 구간당 최대 하나다. 기존 BR25T, BR25X 등 frame_time_us가 없는 레거시 기록은 지원하지 않는다.

## 25.2 Jetson에서 기존 로거와 함께 사용

```bash
python3 scripts/br1_state.py --raw-port 47217 --header /path/to/raw200_actual.csv --log runs/jetson01.jsonl
```

팀의 report/br1_live2_20261226/robot/add_forward.py와 report/br1_plan_drive2_20261227/robot/add_port.py가 적용된 브리지가 127.0.0.1:47217에 JSON 배열을 보낼 때 사용한다. --header에는 같은 로거가 작성한 CSV를 지정한다. 생략하면 동봉한 R16 CSV_COLUMNS 순서다. 헤더와 송신 배열 순서가 같은지 확인한다. 기존 plan_drive.py도 47217을 점유하므로 동시에 사용할 때는 송신 측에서 별도 포트로 복제한 뒤 --raw-port를 맞춘다. 47215/47216은 팀의 UKF/UKF+CNN용으로 남겨 둔다.

팀의 200 Hz 원본 기록은 기존 로거에서 계속 수행한다. 추가 JSONL은 MPPI로 전달한 상태와 유효성, 명령 미리보기 기록이다. 원시 로그 전체를 대체하지 않는다.

## 25.3 단독 시리얼 수신

```bash
python3 -m pip install pyserial
python3 scripts/br1_state.py --serial /dev/ttyACM0 --log runs/serial01.jsonl
```

기존 로거가 포트를 사용하지 않는 경우에만 선택한다. 기본 속도 921600, BR25 v4 기준이다. 팀원의 extract/row/CSV_COLUMNS를 사용한다. 모터 명령을 쓰지 않는다. 기존 시리얼 제어기와 함께 사용할 때는 25.2를 사용한다.

## 25.4 바퀴 기반 위치 계산

report/br1_plan_drive2_20261227/robot/plan_drive.py의 Drive.odo를 따라 ds = −0.05855 Δinner_q_w_rad, dYaw = −1.0134 Δinner_psi_rad로 계산한다. 중간 방향각으로 ds를 적분하며 v와 omega는 인접 표본의 차분이다. 1.0134는 팀의 주행 실험 보정값이다. 실물 직진·좌회전으로 부호와 보정값을 재확인한다. 센서 사양의 윤거 0.239018 m는 이 계산에 중복 적용하지 않는다. 보드에서 계산한 방향각을 사용하기 때문이다.

# 26. UKF / UKF+CNN의 위치 및 속도 수신

팀원 코드 report/br1_live2_20261226/code/live.py의 log_out()이 작성하는 o_px, o_py 및 posterior를 활용한다. 종료 후 저장한 배열은 다음처럼 재생한다.

```bash
python3 scripts/br1_state.py --npz /path/to/shadow_ukf.npz --log runs/ukf01.jsonl
```

이미 팀의 live.py가 실행되는 Jetson에서는 다음 순서로 연동한다.

```bash
python3 scripts/prepare_live.py ~/br1_live2_20261226/code/live.py --port 47218
python3 scripts/br1_state.py --ukf-port 47218 --log runs/live01.jsonl
```

다른 터미널에서 팀의 기존 env.sh와 모델 경로를 사용해 원래 live.py 대신 같은 위치에 생성된 live_mppi.py를 실행한다. 아래는 단일 UKF 예시다.

```bash
source ~/br1_live2_20261226/env.sh
python3 ~/br1_live2_20261226/code/live_mppi.py --arm ukf --port 47215 --out ~/br1_mppi_trial01 --seconds 120 --zero-fallback-s 6
```

기존 47215 수신 프로세스와 중복 실행하지 않는다. UKF+CNN은 팀의 기존 모델과 --arm ukfcnn --port 47216을 사용한다. 출력에는 별도 포트를 배정하거나 한 모델만 연결한다. 원본 live.py는 수정하지 않으며 수신된 상태 기록 시 UDP 송신을 추가한 사본을 만든다. 추가 송신이 추정 지연에 미치는 영향은 Jetson에서 측정해야 한다.

필터 좌표는 long_core.reference와 slope_core.Path의 정의에 따라 명령 전방을 −filter v, 좌회전을 −filter yaw로 해석했다. 공통 평면 상태는 [-o_px, +o_py, -o_x7, -o_u_v/100, -o_x8]이고 pitch는 −radians(o_u_p)로 변환한다. u_v의 단위는 cm/s이고 x8은 편향을 더하기 전의 Yaw rate다. x0/x1 대신 팀이 바퀴 이동으로 보정한 px/py를 쓴다. 경사면 이동거리가 수평 투영 위치와 다를 수 있다. 실측 부호 검증 전에는 관찰용으로 사용한다.

제공 ZIP에 live.py가 참조하는 외부 loader.py, estimation.state_conventions, 일부 설정·모델과 원본 주행 로그가 없다. 이 묶음으로 팀의 전체 실시간 추정 환경이 설치되지는 않는다. 기존 Jetson 환경 또는 실제 shadow_*.npz 파일이 필요하다.

# 27. MPPI 데이터 계약과 동작 범위

| 경로 | 내용 |
|---|---|
| 127.0.0.1 UDP 15001 | 상태 발행 목표 100 Hz, mppi_state = [x, y, yaw, v, omega], m, m, rad, m/s, rad/s |
| 127.0.0.1 UDP 15002 | 명령 수신. 예제 클라이언트는 20 Hz 고정 속도 명령을 보냄 |
| 상태 헤더 | schema_version=1, sequence, stamp_ns, frame_epoch, frame_id=odom, clock, valid, source |
| 명령 헤더 | schema_version=1, 증가하는 sequence, 받은 상태의 stamp_ns, frame_epoch, clock 및 v_cmd, omega_cmd |

기존 MPPI 프로그램은 mppi_client.py의 고정 v,w 자리에 경로 계획 결과를 연결한다. monitor 모드는 송신하지 않는다. 무효 패킷에는 mppi_state가 없을 수 있다. 새 epoch에서 이전 지도와 경로 상태를 무효화하고 다시 정렬한다. 시뮬레이션은 mujoco_sim, BR1은 br1_mcu_unwrapped, 재생은 br1_replay_us_to_ns를 쓴다. 타임스탬프는 모두 ns다. BR1의 시간은 MCU 기준이며 Jetson monotonic과의 오프셋/드리프트 보정은 구현 전이다. 서로 다른 시간축을 직접 빼지 않는다.

실물 경로는 control_ready=false다. 명령 미리보기는 |v|/0.06 + |omega|/0.45 ≤ 0.95로 제한한다. 재생에서는 명령을 받지 않는다. 팀의 ROS 2 Twist 토픽 /cmd_vel_cmdgen, UART 모터 송신은 연결하지 않았다. 실물 제어를 시작하려면 실제 펌웨어 버전, HELIX 감시 및 정지 조건, 시간 동기화, 센서 방향, 목표 속도 추종과 지연을 먼저 검증하고 팀의 안전 로직을 유지해야 한다. 현재 예제에는 경로 최적화와 장애물 회피가 없다.

Perception 명세서의 LocalGrid와 DynamicTracks는 별도 입력이다. roll 및 전체 3D 변환이 제공되지 않아 pose_transform_valid=false다. valid=true는 수치 처리 성공을 나타내며 실제 자율주행 가능 여부를 의미하지 않는다. 주소가 로컬로 제한된 개발용 UDP다.

# 28. 검증 범위

```bash
python scripts/check_br1.py
```

검사 전에 포트 15001/15002 사용 프로그램을 종료한다. 테스트는 합성 BR25 v4 프레임 분할 및 CRC 오류, 32비트 시각 래핑, 상태 무효화, CSV / NPZ 변환, 명령 순서·시간·상한·만료를 검사한다. 실제 기록으로 성능을 평가하려면 별도 원본이 필요하다.

개발 환경에서는 MuJoCo 3.4.0 headless 3초 곡선 주행 중 클라이언트를 종료했다. 601개 제어 샘플에서 최대 절대 Pitch는 약 0.526°였으며 마지막 목표 선속도와 각속도는 모두 0이었다. 실제 구동 속도는 목표값과 차이가 있었다. GUI·Windows 키보드·Jetson·실물 모터는 시험하지 않았다. 팀의 원본 C++ 텔레메트리 테스트는 telemetry_packet_fixture.cpp가 없어 해당 단계까지 실행할 수 없었다.

---

## Final Note

이 repository에서 가장 중요한 것은 특정 neural network architecture 하나가 아니라 다음 세 가지입니다.

```text
1. 정확한 state / sensor / control convention
2. leakage 없는 train-validation-test methodology
3. nominal model mismatch가 estimator 성능에 미치는 영향을 재현 가능하게 검증하는 pipeline
```

새로운 model이나 sensor를 추가할 때도 이 세 원칙을 먼저 유지한 뒤 성능 비교를 진행하십시오.
