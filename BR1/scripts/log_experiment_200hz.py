#!/usr/bin/env python3
"""Receive BR_25 beta-dynamics 200 Hz binary telemetry and save CSV."""
from __future__ import annotations
import argparse, csv, struct, time
from binascii import crc_hqx
from datetime import datetime
from pathlib import Path
DEFAULT_BAUD = 921_600
MAGIC = b"BR25"
VERSION = 4
LEGACY_PACKET = struct.Struct("<4sHH9I7Bb4H30fH")
PACKET = LEGACY_PACKET  # API alias for v2/v3 tools and fixtures.
V4_PREFIX = struct.Struct("<4sHH9I7Bb4H29f2H")
EXTENSION = struct.Struct("<2I2HI4H5I2H4I10H5I10BH2BH14fI")
EVENT = struct.Struct("<IHh")
EXT_FLAGS_INDEX = 45
EXT_EVENT_COUNT_INDEX = 46
MAX_EVENTS = 12
HEADER_SIZE = V4_PREFIX.size + EXTENSION.size
MAX_PACKET_SIZE = HEADER_SIZE + MAX_EVENTS * EVENT.size + 2
assert LEGACY_PACKET.size == 182 and HEADER_SIZE == 360

FLOAT_COLUMNS=[
 "filtered_pitch_deg","corrected_pitch_deg","corrected_pitch_rate_dps",
 "accel_pitch_deg","accel_norm_g","ax_g","ay_g","az_g",
 "gx_dps","gy_dps","gz_dps","imu_sample_dt_ms",
 "left_wheel_delta_rad","right_wheel_delta_rad",
 "left_wheel_rate_rad_s","right_wheel_rate_rad_s",
 "inner_q_w_rad","inner_q_w_dot_rad_s","inner_beta_rad","inner_beta_dot_rad_s",
 "inner_psi_rad","inner_psi_dot_rad_s","raw_tau_left_nm","raw_tau_right_nm",
 "command_tau_left_nm","command_tau_right_nm",
 "odrive_left_torque_estimate_nm","odrive_right_torque_estimate_nm",
 "pitch_zero_deg","test_injected_tau_nm_per_wheel"]
CSV_COLUMNS=[
 "host_time_s","sequence","time_ms","imu_sample_count","imu_read_attempt_count",
 "imu_overrun_count","telemetry_drop_count","torque_update_count","airborne_event_count",
 "test_trial_count","control_state","stop_reason","experiment_id","contact_state",
 "airborne_reason_mask","test_state","test_direction","lqr_r_value","filter_tau_ms",
 "test_pulse_ms","active","quiet_torque_filter_active","torque_saturated_left",
 "torque_saturated_right","accel_correction_used","imu_data_valid","airborne_detected",
 "landing_recovery_active"]+FLOAT_COLUMNS


EXTENSION_COLUMNS = [
    "control_time_us", "control_sequence", "control_dt_us", "missed_control_ticks",
    "imu_complete_us", "imu_acquisition_us", "imu_errors", "imu_recoveries",
    "imu_recovery_failures", "last_i2c_error",
    "left_encoder_rx_us", "right_encoder_rx_us", "left_encoder_sequence",
    "right_encoder_sequence", "left_encoder_age_us", "right_encoder_age_us",
    "command_rx_us", "command_count", "left_held_tx_us", "right_held_tx_us",
    "left_held_tx_sequence", "right_held_tx_sequence", "can_event_drops",
    "link_event_drops", "uart_errors", "uart_overruns", "uart_invalid_frames",
    "uart_discarded_windows", "uart_rearm_errors", "odrive_init_attempts",
    "left_axis_error", "right_axis_error", "startup_axis_error", "startup_disarm_reason",
    "startup_active_errors", "odrive_status", "startup_failure_reason",
    "startup_failure_node", "startup_requested_state", "startup_axis_state",
    "startup_procedure_result", "startup_flags", "command_sequence",
    "received_key_mask", "control_key_mask", "estimation_flags", "event_count",
    "zeroing_reject_mask", "zeroing_sample_count",
    "q_w_dot_unfiltered_rad_s", "beta_dot_unfiltered_rad_s", "psi_dot_unfiltered_rad_s",
    "q_w_ref_rad", "q_w_dot_ref_rad_s", "beta_ref_rad", "psi_ref_rad", "psi_dot_ref_rad_s",
    "held_tau_left_nm", "held_tau_right_nm", "left_encoder_raw_rad", "right_encoder_raw_rad",
    "track_width_m", "nominal_pitch_zero_deg", "frame_time_us",
]
ESTIMATION_BITS = [
    "imu_initialized", "state_valid", "state_uses_predicted_imu", "reference_valid",
    "wheel_position_feedback_enabled", "left_encoder_fresh", "right_encoder_fresh",
    "left_held_torque_valid", "right_held_torque_valid", "command_seen", "rx_armed",
    "keyboard_link_alive", "left_torque_feedback_fresh", "right_torque_feedback_fresh",
    "bench_zero_torque_only",
]
EVENT_COLUMNS = [
    "packet_sequence", "time_us", "event_kind", "event_sequence", "detail",
    "torque_nm", "command_count", "ping_id",
]
EVENT_NAMES = {
    1: "TORQUE_LEFT_TX_OK", 2: "TORQUE_RIGHT_TX_OK",
    3: "TORQUE_LEFT_TX_FAILED", 4: "TORQUE_RIGHT_TX_FAILED",
    5: "WASD_ECHO", 6: "PONG",
}
DIAGNOSTIC_COLUMNS = ["can_rx0_drops", "imu_accel_chip_id", "imu_gyro_chip_id",
                      "imu_failed_device", "imu_init_stage", "max_active_control_dt_us",
                      "max_active_imu_dt_us"]
CSV_COLUMNS += ["wire_version"] + EXTENSION_COLUMNS + ESTIMATION_BITS + DIAGNOSTIC_COLUMNS

ODRIVE_STATUS = {
    0: "OFF", 1: "STARTING", 2: "WAITING_HEARTBEAT",
    3: "MOTOR_CALIBRATION", 4: "MOTOR_CALIBRATION",
    5: "ENCODER_OFFSET_CALIBRATION", 6: "ENCODER_OFFSET_CALIBRATION",
    7: "ENTERING_CLOSED_LOOP", 8: "READY", 9: "CAN_INIT_FAILED",
    10: "HEARTBEAT_TIMEOUT", 11: "AXIS_ERROR", 12: "CALIBRATION_FAILED",
    13: "CLOSED_LOOP_FAILED", 14: "TX_FAILED", 15: "BUS_OFF", 16: "CAN_NO_ACK",
    17: "CAN_DEGRADED", 18: "ENCODER_STREAM_MISSING",
}


def event_path(path: Path) -> Path:
    return path.with_name(path.stem + "_events.csv")


def events_for_packet(packet):
    if packet[1] != VERSION:
        return ()
    return packet[-1]


def event_row(packet_sequence, event):
    time_us, word, sequence = event
    kind = word >> 28
    detail = (word >> 24) & 0xF if kind != 6 else 0
    payload = word & 0xFFFFFF
    torque = ""
    if 1 <= kind <= 4:
        signed_payload = payload - 0x1000000 if payload & 0x800000 else payload
        torque = signed_payload / 1_000_000
    return [packet_sequence, time_us, EVENT_NAMES.get(kind, kind), sequence, detail, torque,
            payload if kind == 5 else "", (word & 0x0FFFFFFF) if kind == 6 else ""]


def diagnostic_text(packet) -> str:
    values = dict(zip(CSV_COLUMNS, row(packet, 0.0)))
    if packet[1] != VERSION:
        return ""
    status = ODRIVE_STATUS.get(values["odrive_status"], values["odrive_status"])
    if values["bench_zero_torque_only"]:
        status += " / ZERO TORQUE TEST"
    if values["startup_flags"] & 1:
        error = values["startup_disarm_reason"] | values["startup_axis_error"]
        procedure = values["startup_procedure_result"]
        label = " (POLE_PAIR_CPR_MISMATCH)" if procedure == 5 else ""
        return (f"ODrive {status}, node={values['startup_failure_node']}, "
                f"request={values['startup_requested_state']}, proc={procedure}{label}, "
                f"error=0x{error:08X}")
    if values["stop_reason"] == 1:
        return (f"BMI088 INIT FAILED, stage={values['imu_init_stage']}, "
                f"I2C=0x{values['last_i2c_error']:X}")
    if values["control_state"] == 2:
        return f"ZEROING {values['zeroing_sample_count']}/120, gate=0x{values['zeroing_reject_mask']:X}"
    return f"ODrive {status}"


def import_serial():
    try:
        import serial
        return serial
    except ImportError as exc:
        raise SystemExit("Install pyserial with python -m pip install pyserial") from exc


def crc16_ccitt(data: bytes) -> int:
    return crc_hqx(data, 0xFFFF)


def auto_port():
    import_serial()
    from serial.tools import list_ports
    ports=list(list_ports.comports())
    if not ports: raise SystemExit("No serial port. Check Nucleo ST-LINK USB.")
    st=[p for p in ports if p.vid==0x0483 or "ST-LINK" in (p.description or "").upper()]
    p=sorted(st or ports,key=lambda x:x.device)[0]
    print(f"Auto port: {p.device} ({p.description})")
    return p.device


def extract(buffer: bytearray):
    while True:
        start = buffer.find(MAGIC)
        if start < 0:
            if len(buffer) > 3:
                del buffer[:-3]
            return
        if start:
            del buffer[:start]
        if len(buffer) < 8:
            return
        version, size = struct.unpack_from("<HH", buffer, 4)
        legacy = version in (2, 3) and size == LEGACY_PACKET.size
        v4 = (version == VERSION and HEADER_SIZE + 2 <= size <= MAX_PACKET_SIZE
              and (size - HEADER_SIZE - 2) % EVENT.size == 0)
        if not legacy and not v4:
            del buffer[0]
            continue
        if len(buffer) < size:
            return
        raw = bytes(buffer[:size])
        if crc16_ccitt(raw[:-2]) != struct.unpack_from("<H", raw, size - 2)[0]:
            del buffer[0]
            continue
        if legacy:
            packet = LEGACY_PACKET.unpack(raw)
        else:
            extension = EXTENSION.unpack_from(raw, V4_PREFIX.size)
            frame_time_us = extension[-1]
            events = tuple(((frame_time_us + offset) & 0xFFFFFFFF, word, seq)
                           for word, seq, offset in EVENT.iter_unpack(raw[HEADER_SIZE:-2]))
            if extension[EXT_EVENT_COUNT_INDEX] != len(events):
                del buffer[0]
                continue
            packet = V4_PREFIX.unpack_from(raw) + (extension, events)
        del buffer[:size]
        yield packet


def row(vals, host_t):
    (_m, version, _size, sequence, time_ms, imu_sample, read_attempt, overrun, drop,
     torque_updates, airborne_events, test_trials, control_state, stop_reason,
     experiment_id, flags, contact_state, airborne_reason, test_state, test_direction,
     lqr_r, tau_ms, pulse_ms, _reserved, *tail) = vals
    lqr_r = lqr_r / 10.0 if version >= 3 else float(lqr_r)
    bits = [(flags >> i) & 1 for i in range(8)]
    if version == VERSION:
        extension = tail[-2]
        validity = [(extension[EXT_FLAGS_INDEX] >> i) & 1 for i in range(len(ESTIMATION_BITS))]
        diagnostics = [test_trials, test_state, test_direction & 0xFF, pulse_ms, _reserved,
                       tail[29], tail[30]]
        test_trials = test_state = test_direction = pulse_ms = 0
        floats = tail[:29] + [0.0]
    else:
        floats = tail[:30]
        extension = [float("nan")] * len(EXTENSION_COLUMNS)
        validity = [0] * len(ESTIMATION_BITS)
        diagnostics = [float("nan")] * len(DIAGNOSTIC_COLUMNS)
    return [host_t, sequence, time_ms, imu_sample, read_attempt, overrun, drop, torque_updates,
            airborne_events, test_trials, control_state, stop_reason, experiment_id,
            contact_state, airborne_reason, test_state, test_direction, lqr_r, tau_ms,
            pulse_ms, *bits, *floats, version, *extension, *validity, *diagnostics]


def packet_active(vals)->bool:
    flags = int(vals[15])
    return bool(flags & 0x01)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--port')
    ap.add_argument('--baud',type=int,default=DEFAULT_BAUD)
    ap.add_argument('-o','--output',type=Path)
    ap.add_argument('--duration',type=float,default=30.0,
                    help='recording duration in seconds after the start trigger (default: 30; use 0 for unlimited)')
    ap.add_argument('--start-immediately',action='store_true',
                    help='start recording immediately instead of waiting for telemetry active=1')
    a=ap.parse_args()

    serial = import_serial()
    port=a.port or auto_port()
    out=a.output or Path(f"br25_beta_exp_{datetime.now():%Y%m%d_%H%M%S}.csv")
    buf=bytearray(); valid=0; gaps=0; last=None
    started = False
    trigger_t = None
    loop_start = time.monotonic()
    report = loop_start
    last_status = loop_start
    latest = None

    with (serial.Serial(port, a.baud, timeout=0.05) as ser,
          out.open('w', newline='') as f,
          event_path(out).open('w', newline='') as event_file):
        w = csv.writer(f)
        event_writer = csv.writer(event_file)
        w.writerow(CSV_COLUMNS)
        event_writer.writerow(EVENT_COLUMNS)
        duration_text = "unlimited" if a.duration <= 0 else f"{a.duration:g} s"
        if a.start_immediately:
            started = True
            trigger_t = time.monotonic()
            report = trigger_t
            print(f"Recording {port} -> {out} | target 200 Hz / {a.baud} baud | duration={duration_text} | trigger=immediate")
        else:
            print(f"Opened {port} -> {out} | target 200 Hz / {a.baud} baud | duration={duration_text} | trigger=ACTIVE")
            print("Waiting for telemetry active=1 ...")

        try:
            while True:
                d=ser.read(ser.in_waiting or 1)
                if d:
                    buf.extend(d)
                    for vals in extract(buf):
                        latest = vals
                        now=time.monotonic()
                        if not started:
                            if packet_active(vals):
                                started = True
                                trigger_t = now
                                report = now
                                print("ACTIVE=1 detected -> recording started.")
                            else:
                                continue

                        r=row(vals,now-trigger_t)
                        seq=int(r[1])
                        if last is not None:
                            g=(seq-last-1)&0xffffffff
                            if g<1000000:
                                gaps+=g
                        last=seq
                        w.writerow(r)
                        for event in events_for_packet(vals):
                            event_writer.writerow(event_row(seq, event))
                        valid+=1

                now=time.monotonic()
                if started:
                    if now-report>=1:
                        dt=max(now-trigger_t,1e-9)
                        print(f"\rpackets={valid} rate={valid/dt:6.1f} Hz seq_gaps={gaps}",end='',flush=True)
                        report=now
                    if a.duration>0 and now-trigger_t>=a.duration:
                        break
                else:
                    if now-last_status>=1:
                        wait_s = now-loop_start
                        status = diagnostic_text(latest) if latest is not None else "no telemetry"
                        print(f"\rwaiting for ACTIVE=1 | {wait_s:5.1f}s | {status:<85}",
                              end='', flush=True)
                        last_status = now
        except KeyboardInterrupt:
            pass

    if started:
        print(f"\nEvents: {event_path(out)}")
        dt=max(time.monotonic()-trigger_t,1e-9)
        print(f"\nSaved {valid} packets, mean {valid/dt:.1f} Hz, seq_gaps={gaps}")
    else:
        print("\nNo ACTIVE=1 packet observed. CSV contains only the header.")

if __name__=='__main__':
    main()
