"""Input feature ordering and sensor unit/axis conversion."""
import math
import numpy as np

SEQ = ("gyro_x_meas_rad_s","gyro_y_meas_rad_s","gyro_z_meas_rad_s",
       "acc_x_meas_m_s2","acc_y_meas_m_s2","acc_z_meas_m_s2",
       "enc_l_vel_meas_rad_s","enc_r_vel_meas_rad_s")

def num(row, key):
    x = float(row[key])
    if not math.isfinite(x):
        raise ValueError(f"nonfinite {key}")
    return x

def sensor_vector(row, cfg):
    # Sign/axis mapping is a hypothesis until aligned with real hardware.
    m = np.asarray(cfg["cnn_imu_axis_matrix"], dtype=float)
    gyro = m @ np.radians([num(row,k) for k in ("gx_dps","gy_dps","gz_dps")])
    accel = m @ (9.81*np.array([num(row,k) for k in ("ax_g","ay_g","az_g")]))
    wheels = np.asarray(cfg["cnn_joint_signs"])*[num(row,k) for k in
              ("left_wheel_rate_rad_s","right_wheel_rate_rad_s")]
    return np.r_[gyro,accel,wheels].astype(np.float32)

