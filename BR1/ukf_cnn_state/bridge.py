"""Configuration, sensor checks and team UKF initialization."""
from pathlib import Path
import json
import math
import numpy as np
from .cnn import num
from .team_estimation import BalancingRobotUKF, RobotParams, SensorNoise

U32=2**32
DEFAULT_CONFIG=Path(__file__).with_name("config.example.json")

def load_config(path=DEFAULT_CONFIG):
    c=json.loads(Path(path).read_text(encoding="utf-8"))
    RobotParams(**c["robot_params"])
    SensorNoise(gyro_std=c["gyro_std"],encoder_velocity_std=c["encoder_velocity_std"])
    for k in ("forward_wheel_signs","torque_signs","cnn_joint_signs"):
        if len(c[k])!=2 or any(v not in (-1,1) for v in c[k]):
            raise ValueError(k)
    for k in ("pitch_sign","gyro_pitch_sign"):
        if c[k] not in (-1,1): raise ValueError(k)
    if c["gyro_pitch_field"] not in ("gx_dps","gy_dps","gz_dps"):
        raise ValueError("gyro_pitch_field")
    m=np.asarray(c["cnn_imu_axis_matrix"],dtype=float)
    if m.shape!=(3,3) or not np.allclose(m@m.T,np.eye(3)) or not np.isclose(np.linalg.det(m),1):
        raise ValueError("cnn_imu_axis_matrix must be a proper rotation")
    if c["torque_source"] not in ("held","odrive"):
        raise ValueError("torque_source")
    if not 0.005<=c["max_gap_s"]<=.05:
        raise ValueError("max_gap_s")
    return c

def integer(row,k):
    # Preserve integer nanosecond stamps exactly; never round through float.
    v=row[k]
    try: return int(v)
    except (ValueError, TypeError):
        f=num(row,k)
        if f!=int(f): raise ValueError(k)
        return int(f)

def gate(row):
    for k in ("state_valid","imu_data_valid","left_encoder_fresh","right_encoder_fresh",
              "valid_odom","pose_valid"):
        if num(row,k)!=1: raise ValueError(k+" invalid")
    for k in ("airborne_detected","left_axis_error","right_axis_error","stop_reason",
              "landing_recovery_active","bench_zero_torque_only","contact_state"):
        if num(row,k)!=0: raise ValueError(k+" nonzero")
    for k,v in (("wire_version",4),("control_state",3),("odrive_status",8),("imu_init_stage",4)):
        if num(row,k)!=v: raise ValueError(k+" not ready")

def torque(row,c):
    if c["torque_source"]=="held":
        flags=("left_held_torque_valid","right_held_torque_valid")
        keys=("held_tau_left_nm","held_tau_right_nm")
    else:
        flags=("left_torque_feedback_fresh","right_torque_feedback_fresh")
        keys=("odrive_left_torque_estimate_nm","odrive_right_torque_estimate_nm")
    if any(num(row,k)!=1 for k in flags):
        raise ValueError("torque not fresh/valid")
    return sum(num(row,k)*s for k,s in zip(keys,c["torque_signs"]))

def pose_step(xy, ds, yaw0,yaw):
    h=yaw0+math.remainder(yaw-yaw0,2*math.pi)/2
    return np.asarray(xy)+ds*np.array([math.cos(h),math.sin(h)])

class FilterBase:
    def __init__(self,cfg,cnn=None):
        self.cfg=cfg
        self.params=RobotParams(**cfg["robot_params"])
        self.noise=SensorNoise(gyro_std=cfg["gyro_std"],encoder_velocity_std=cfg["encoder_velocity_std"])
        self.cnn=cnn
        self.sequence=0
        self.segment=0
        self.reset()

    def reset(self):
        self.ukf=self.prev=None
        self.xy=None
        self.segment+=1
        if self.cnn: self.cnn.clear()

    def new_filter(self,mean,dt):
        return BalancingRobotUKF(dt,self.params,sensor_noise=self.noise,initial_mean=mean)

