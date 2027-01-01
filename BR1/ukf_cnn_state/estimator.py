"""One UKF: residual added before measurement update; no CSV in live path."""
import math,time
import numpy as np
from .bridge import FilterBase, gate, integer, torque, pose_step, U32
from .cnn import num
from .team_estimation import ControlInput, SensorMeasurements, BalancingRobotUKF
from .team_estimation.robot_dynamics import V,OMEGA

class FastUKF(FilterBase):
    def __init__(self,cfg,cnn=None):
        super().__init__(cfg,cnn)
        self.stable=0

    def reset(self):
        super().reset()
        self.stable=0

    def packet(self,reason,stamp=0,epoch=None,replay=True,**extra):
        self.sequence+=1
        return dict(schema_version=1,sequence=self.sequence,frame_epoch=epoch,
                    filter_segment=self.segment,frame_id="odom",stamp_ns=stamp,
                    clock="host_receive_estimate",clock_synchronized=False,
                    source="br1_ukf_cnn_state",diagnostic_only=True,replay=replay,
                    valid=False,pose_transform_valid=False,control_ready=False,
                    estimate_valid=False,candidate_valid=False,reason=reason,
                    calibration_status=self.cfg["calibration_status"],**extra)

    def step(self,row,replay=True,now_ns=None):
        stamp=0; epoch=None
        try:
            stamp=integer(row,"pose_stamp_ns")
            epoch=integer(row,"frame_epoch")
            if stamp<=0 or (not replay and not 0<=(now_ns or time.time_ns())-stamp<=150_000_000):
                raise ValueError("INPUT_STALE")
            gate(row)
            seq=integer(row,"sequence"); clock=integer(row,"frame_time_us")
            if not (0<=seq<U32 and 0<=clock<U32): raise ValueError("BAD_COUNTER")
            yaw=num(row,"yaw_rad"); roll=num(row,"roll_rad")
            wheel=[num(row,k) for k in ("x_m","y_m","yaw_rad","v_m_s","omega_rad_s")]
            pitch=self.cfg["pitch_sign"]*math.radians(num(row,"corrected_pitch_deg"))
            gyro=self.cfg["gyro_pitch_sign"]*math.radians(num(row,self.cfg["gyro_pitch_field"]))
            enc=self.params.wheel_radius*.5*sum(num(row,k)*s for k,s in zip(
                ("left_wheel_rate_rad_s","right_wheel_rate_rad_s"),self.cfg["forward_wheel_signs"]))
            tau=torque(row,self.cfg)
            key=(epoch,seq,clock,stamp,yaw,tau)
            continuous=False; dt=None; missed=0
            if self.prev:
                e,n,t,old_stamp,old_yaw,old_tau=self.prev
                if key[:3]==self.prev[:3]: return None
                dt=(clock-t)%U32/1e6
                dn=(seq-n)%U32
                continuous=(e==epoch and 1<=dn<=8 and .001<=dt<=self.cfg["max_gap_s"] and stamp>old_stamp)
                # Count inferred missed measurements only when timing indicates an actual gap,
                # since firmware packet sequence may advance by >1 for adjacent measurements.
                missed=max(0,round(dt/.005)-1)
            if not continuous:
                self.reset()
                self.ukf=self.new_filter(np.array([0,enc,pitch,gyro,0,0]),.005)
                self.xy=np.array(wheel[:2])
                self.prev=key
                if self.cnn: self.cnn.step(row,self.cfg,None,False,None)
                return self.packet("INITIALIZING",stamp,epoch,replay)
            r,status=(self.cnn.step(row,self.cfg,dt,not missed,old_tau) if self.cnn else (None,"NO_CHECKPOINT"))
            u=ControlInput(torque_sum=old_tau)
            f=self.ukf
            z=SensorMeasurements(gyro=gyro,encoder_velocity=enc)
            s0=f.mean[0]
            # Integrate over bounded short gap with increased process noise; CNN history
            # is restarted for missing timing; never apply a 5 ms residual over a long gap.
            def process(x):
                y=f.dynamics.step(x,u,dt)
                if r is not None:
                    y[V]+=r[0]; y[OMEGA]+=r[1]
                return y
            q=f.dynamics.process_covariance(f.process_noise,dt)*(1+missed)
            f.filter.predict(process,q)
            update,_=f.update(z)
            state=f.mean; cov=f.covariance
            if not np.isfinite(state).all() or not np.isfinite(cov).all():
                raise ValueError("NONFINITE_UKF")
            self.xy=pose_step(self.xy,state[0]-s0,old_yaw,yaw)
            self.prev=key
            self.stable+=1
            p=self.packet("OK_RESEARCH",stamp,epoch,replay,
                x=float(self.xy[0]),y=float(self.xy[1]),yaw=yaw,roll=roll,
                pitch=float(state[2]),v=float(state[1]),omega=wheel[4],
                longitudinal_state=BalancingRobotUKF.state_dict(state),
                longitudinal_covariance=cov.tolist(),wheel_state=wheel,
                stm32_pitch_rad=pitch,nis=float(update.nis),dt_s=dt,short_gap_samples=missed,
                cnn_status=status,cnn_residual=r.tolist() if r is not None else None,
                mppi_state=[float(self.xy[0]),float(self.xy[1]),yaw,float(state[1]),wheel[4]],
                stable_samples=self.stable,
                sensor_health={k:num(row,k) for k in (
                    "state_valid","imu_data_valid","left_encoder_fresh","right_encoder_fresh",
                    "valid_odom","pose_valid","odrive_status","control_state","stop_reason",
                    "left_axis_error","right_axis_error","airborne_detected","contact_state")})
            p["candidate_valid"]=p["estimate_valid"]=True
            return p
        except (ValueError,TypeError,KeyError,OverflowError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as e:
            if self.prev is not None: self.reset()
            return self.packet(str(e),stamp,epoch,replay,cnn_status="RESET")
