"""Atomic JSON output and replay/fixture generators."""
import csv,json,os,tempfile
from pathlib import Path

def read_rows(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)

def synthetic(n):
    """Fabricated protocol-shaped stationary test; not real model validation."""
    epoch=1
    for i in range(n):
        yield dict(frame_epoch=epoch,sequence=i,frame_time_us=(2**32-10000+i*5000)%2**32,
            pose_stamp_ns=1_000_000_000+i*5_000_000,
            x_m=0,y_m=0,yaw_rad=0,v_m_s=0,omega_rad_s=0,roll_rad=0,
            gyro_x_meas_rad_s=0,gx_dps=0,gy_dps=0,gz_dps=0,ax_g=0,ay_g=0,az_g=1,
            corrected_pitch_deg=0,left_wheel_rate_rad_s=0,right_wheel_rate_rad_s=0,
            held_tau_left_nm=0,held_tau_right_nm=0,left_held_torque_valid=1,right_held_torque_valid=1,
            state_valid=1,imu_data_valid=1,left_encoder_fresh=1,right_encoder_fresh=1,
            valid_odom=1,pose_valid=1,airborne_detected=0,left_axis_error=0,right_axis_error=0,
            stop_reason=0,landing_recovery_active=0,bench_zero_torque_only=0,contact_state=0,
            wire_version=4,control_state=3,odrive_status=8,imu_init_stage=4)

def atomic_json(path,p):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,
                                        prefix=path.name+".",suffix=".tmp",delete=False) as f:
            tmp=Path(f.name)
            json.dump(p,f,ensure_ascii=False,allow_nan=False)
        os.replace(tmp,path)
    finally:
        if tmp is not None and tmp.exists(): tmp.unlink()

