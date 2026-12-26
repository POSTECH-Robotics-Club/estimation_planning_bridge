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

# 23. MuJoCo–MPPI Integration Bridge

State Estimation 팀과 High-level Control 팀의 통합 테스트를 위해 기존 MuJoCo + LQR simulation에 실시간 상태 발행 및 속도 명령 수신 기능을 추가하였습니다.

기존 `RobotLqr`의 gain 및 motor control logic은 변경하지 않고, 기존 collector의 kinematics / pseudo sensor 함수를 재사용합니다. High-level은 motor torque를 직접 결정하지 않고 목표 선속도와 Yaw 각속도를 Low-level에 전달합니다.

```text
MuJoCo model + RobotLqr
        │
        ▼
get_kinematics / make_sensor_measurements
        │
        ▼
run_mppi_lqr.py
        │ Robot State (UDP 15001)
        ▼
state_mppi_bridge.py ◄─────► High-level / MPPI client
        ▲                         │
        └── v_cmd, omega_cmd ──────┘ (UDP 15002)
```

현재 implementation은 simulation 및 interface 개발을 위한 Ground Truth 기반 bridge입니다. UKF / CNN의 실시간 추정 결과를 사용하지 않으며, autonomous navigation algorithm 자체를 구현한 것은 아닙니다.

Interface design의 기준 문서는 repository root의 [Perception_MPPI_Interface_v1.0_KR.md](Perception_MPPI_Interface_v1.0_KR.md)입니다. 그 문서에서 확정되지 않은 State message schema 및 IPC 방식은 초기 통합 테스트를 위한 제안 규격으로 구현하였습니다.

## 23.1 Added Scripts

| File | Responsibility |
|---|---|
| `scripts/run_mppi_lqr.py` | 기존 LQR simulation 실행, keyboard control, sensor / state 출력, 외부 command 반영 |
| `scripts/state_mppi_bridge.py` | UDP/JSON 통신, State packet 발행, Command 수신 및 validation |
| `scripts/mppi_client.py` | State packet 수신 및 일정한 속도 명령을 보내는 High-level test client |

`src/simulation/robot_lqr.py`, `scripts/run_headless_lqr.py`, `scripts/collect_ukf_slip_dataset.py`는 기존 implementation을 재사용합니다.

---

# 24. Running the Integration Test

모든 실행 명령은 repository root에서 실행합니다. Python 3.12 및 MuJoCo 3.4.0 조합을 권장합니다.

## 24.1 Windows Setup

PowerShell에서 `uv`를 사용하는 경우:

```powershell
uv python install 3.12
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe mujoco==3.4.0 numpy==2.2.6 scipy==1.15.3 pandas==2.3.1 matplotlib==3.10.5
```

위 package는 simulation / bridge 실행용입니다. 전체 estimator 및 CNN 연구 workflow에 필요한 package는 Section 3과 `requirements.txt`를 참고하십시오.

설치 확인:

```powershell
.\.venv\Scripts\python.exe -c "import mujoco, numpy, scipy; print('OK')"
```

VSCode에서 Python interpreter를 `.venv\Scripts\python.exe`로 선택합니다. 이후 예시의 `python`은 가상환경의 Python을 사용한다는 의미이며, PowerShell에서는 가상환경을 활성화하거나 `.\.venv\Scripts\python.exe`로 대체할 수 있습니다.

## 24.2 Keyboard Control

```bash
python scripts/run_mppi_lqr.py
```

| Key | Action |
|---|---|
| W / Up | Forward |
| S / Down | Backward |
| A / Left | Turn left |
| D / Right | Turn right |
| Space | Set target velocity to zero |
| Q / Esc | Exit |

Keyboard input은 Windows terminal의 `msvcrt`를 사용합니다. Simulation viewer가 아닌 terminal에 focus를 두어야 합니다.

기본 목표 속도는 0.05 m/s, 기본 목표 각속도는 0.4 rad/s입니다. `--speed`, `--turn-rate`로 변경할 수 있으며 keyboard command는 다음 입력까지 유지됩니다. Keyboard mode의 속도는 UDP command 제한과 별도로 동작합니다.

## 24.3 High-level Command Mode

Terminal 1 — MuJoCo + LQR:

```bash
python scripts/run_mppi_lqr.py --auto
```

Terminal 2 — High-level test client:

```bash
python scripts/mppi_client.py --v 0.05 --omega 0.2
```

개별 동작 확인:

```bash
python scripts/mppi_client.py
python scripts/mppi_client.py --v 0.05
python scripts/mppi_client.py --v -0.05
python scripts/mppi_client.py --omega 0.4
python scripts/mppi_client.py --omega -0.4
python scripts/mppi_client.py --v 0.03 --omega 0.2
```

한 번에 하나의 client를 실행합니다. `--auto` 모드에서는 외부 command를 사용하며 keyboard의 주행 command는 적용되지 않습니다.

Linux 등 GUI 없는 환경에서 smoke test:

```bash
python scripts/run_mppi_lqr.py --auto --no-viewer --duration 5
```

`--duration`은 simulation time 기준 실행 시간이며 기본값 0은 시간 제한이 없음을 의미합니다. `--print-hz`는 terminal 출력 주기를 설정합니다 (기본값 5 Hz). 종료는 Ctrl+C 또는 viewer 종료를 사용합니다.

---

