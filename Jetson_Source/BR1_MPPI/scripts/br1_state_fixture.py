"""Synthetic BR25 v4 bytes for PC regression, never opens a serial device."""
import math
import struct
import time
import br1_wire_v4 as fmt
from br1_estimator import RADIUS_M,YAW_GAIN


def synthetic(i, *, speed=.03, omega=.20, start=2**32-100_000, pitch=1.0, roll=2.0, **updates):
    d=dict.fromkeys(fmt.CSV_COLUMNS,0)
    d.update(wire_version=4,sequence=i%2**32,
             frame_time_us=(start+i*5000)%2**32,time_ms=i*5,
             control_state=3,state_valid=1,imu_data_valid=1,imu_init_stage=4,
             odrive_status=8,left_encoder_fresh=1,right_encoder_fresh=1,
             inner_q_w_rad=-speed*.005*i/RADIUS_M,
             inner_psi_rad=-omega*.005*i/YAW_GAIN, corrected_pitch_deg=pitch,
             left_wheel_rate_rad_s=-speed/RADIUS_M,right_wheel_rate_rad_s=-speed/RADIUS_M,
             ax_g=0.,ay_g=math.sin(math.radians(roll)),az_g=math.cos(math.radians(roll)),
             accel_norm_g=1.,gz_dps=-math.degrees(omega))
    d.update(updates)
    return d


def encode(d):
    flags=sum(int(d.get(k,0))<<i for i,k in enumerate(
        ["active","quiet_torque_filter_active","torque_saturated_left","torque_saturated_right",
         "accel_correction_used","imu_data_valid","airborne_detected","landing_recovery_active"]))
    a=fmt.V4_PREFIX.pack(b"BR25",4,fmt.HEADER_SIZE+2,
        d["sequence"],d["time_ms"],0,0,0,0,0,0,0,
        d["control_state"],d["stop_reason"],0,flags,d["contact_state"],0,0,0,
        0,0,0,d["imu_init_stage"],*[d[k] for k in fmt.FLOAT_COLUMNS[:29]],0,0)
    ext=[d[k] for k in fmt.EXTENSION_COLUMNS]
    ext[fmt.EXT_FLAGS_INDEX]=sum(int(d.get(k,0))<<i for i,k in enumerate(fmt.ESTIMATION_BITS))
    raw=a+fmt.EXTENSION.pack(*ext)
    return raw+struct.pack("<H",fmt.crc16_ccitt(raw))


class DemoPort:
    def __init__(self):
        self.i=0
        self.next=time.monotonic()
    @property
    def in_waiting(self): return 0
    def read(self,_):
        time.sleep(max(0,self.next-time.monotonic()))
        frame=encode(synthetic(self.i))
        self.i+=1
        self.next+=.005
        return frame
    def write(self,_): raise AssertionError("demo never writes")
