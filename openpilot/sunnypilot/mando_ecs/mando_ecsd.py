#!/usr/bin/env python3
"""
Mando SDC ECS Direct C-CAN Multi-Map Real-Time Auto-Tuner Daemon (`mando_ecsd`).

Features:
- Detects verified HKG Mando ECS ECU on C-CAN Bus 0 (`0x167` + read-only speed-axis fingerprint).
- Snapshots the ECU's initial 125 RAM bytes before modifying anything, enabling clean Stock restore.
- Dual-slot automation:
    - SP Longitudinal engaged (`CC.longActive`): auto-activates `MandoEcsLongMode` (default Max Comfort).
    - SP Longitudinal disengaged (2.5 s debounce): restores `MandoEcsManualMode` (or pre-engage snapshot).
- Multi-map real-time closed-loop auto-tuner (`Max Comfort`, `Adaptive GT`, `Canyon`, `Track`, `Stock`)
  fed by C4's 100 Hz C-CAN (`0x386`, `0x220`, `0x2B0`, `0x260`) + chassis-mounted 6-axis IMU.
- Live Smart-Tuner stiffness & balance trims (via `ecs_voiced` voice commands or Params).
- Module Master / external ECS10 Bus Contention Guard: yields immediately on any external `0x670..0x674`
  traffic on `src == 0`, and auto-restarts once Bus 0 is quiet for `CONTENTION_QUIET_RESTART_S` (15 s).
"""
from __future__ import annotations

from collections import deque
import json
import math
import os
import time

from opendbc.car.structs import car
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.cereal import custom, messaging
from openpilot.common.params import Params
from openpilot.common.realtime import set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.mando_ecs.can_bridge import (
  ECS_CMD_SOCK_PATH,
  EcsJsonReceiver,
  send_ecs_can_frame,
  send_ecs_sound_clip,
  send_ecs_ui_toast,
)
from openpilot.sunnypilot.mando_ecs.protocol import (
  AutoTuneState,
  AutoTuneTargetMode,
  CAN_CAL_RX_ACK_ID,
  CAN_CAL_RX_DATA_IDS,
  CAN_CAL_TX_ALL_IDS,
  CAN_CAL_TX_CMD_ID,
  CAN_DAMPER_STATUS_ID,
  CAN_HANDSHAKE_PING,
  CAN_HANDSHAKE_UNLOCK,
  CAN_HANDSHAKE_WRITE_EN,
  ContentionMonitor,
  ECS_ADDRESS_MAPS,
  EcsAddressMap,
  EcsCalibration,
  TelemetrySample,
  UserTrimOffsets,
  baseline_for_mode,
  build_can_read_burst,
  build_can_write_burst,
  compile_direct_can_ram_entries,
  decode_can_read_reply,
  max_table_delta_pct,
  step_telemetry_auto_tune,
  verify_speed_axes_match,
)

CONTENTION_QUIET_RESTART_S = 15.0
DISENGAGE_DEBOUNCE_S = 2.5
AUTOTUNE_STEP_PERIOD_S = 0.50
AUTOTUNE_WRITE_MIN_INTERVAL_S = 2.2
AUTOTUNE_DELTA_DEADBAND_PCT = 3
PROBE_RETRY_INTERVAL_S = 5.0
GRAVITY_MPS2 = 9.80665
_INV_GRAVITY = 1.0 / GRAVITY_MPS2
_CONTENTION_BUS0_IDS = frozenset(CAN_CAL_TX_ALL_IDS) | {CAN_CAL_RX_ACK_ID}
_RX_CAPTURE_BUS0_IDS = frozenset(CAN_CAL_RX_DATA_IDS) | {CAN_CAL_RX_ACK_ID}


class MandoEcsDaemon:
  def __init__(self, params: Params | None = None):
    self.params = params or Params()
    self.sm = messaging.SubMaster(["carState", "carControl", "accelerometer", "gyroscope"])
    self.can_sock = messaging.sub_sock("can", timeout=15)
    self.cmd_rx = EcsJsonReceiver(ECS_CMD_SOCK_PATH)

    self.addr_map: EcsAddressMap | None = None
    self.ecu_verified = False
    self.last_probe_t = 0.0
    self.stock_snapshot: dict[int, int] | None = None
    self.last_written_ram: dict[int, int] = {}

    self.contention = ContentionMonitor(quiet_restart_s=CONTENTION_QUIET_RESTART_S)
    self.own_tx_in_flight = False
    self.paused = False

    self.manual_mode = AutoTuneTargetMode.from_id(self.params.get("MandoEcsManualMode"), AutoTuneTargetMode.STOCK)
    self.sp_long_mode = AutoTuneTargetMode.from_id(self.params.get("MandoEcsLongMode"), AutoTuneTargetMode.MAX_COMFORT)
    self.auto_long_enabled = self.params.get_bool("MandoEcsAutoLong")
    self.trims = self._load_trims()

    self.active_mode = self.manual_mode
    self.sp_session_override = False
    self.prev_long_active = False
    self.disengage_pending_since: float | None = None

    self.tune_state = AutoTuneState(target_mode=self.active_mode)
    self.active_cal: EcsCalibration = baseline_for_mode(self.active_mode, self.trims)
    self.last_applied_cal: EcsCalibration | None = None
    self.last_step_t = 0.0
    self.last_write_t = 0.0
    self.force_write_pending = False

    # Live telemetry accumulators
    self.sample_window: deque[TelemetrySample] = deque(maxlen=10)
    self.gravity_z_lp = GRAVITY_MPS2
    self.vert_heave_g = 0.0
    self.pitch_rate_deg_s = 0.0
    self.roll_rate_deg_s = 0.0
    self.yaw_rate_deg_s = 0.0
    self.lat_g = 0.0
    self.long_g = 0.0
    self.brake_psi = 0.0
    self.wheel_speeds = [0.0, 0.0, 0.0, 0.0]
    self.prev_wheel_avg = 0.0
    self.wheel_ripple_kmh = 0.0
    self.rear_slip_pct = 0.0
    self.steer_angle_deg = 0.0
    self.steer_rate_deg_s = 0.0
    self.pedal_pct = 0.0
    self.tcs_active = False
    self.last_167_seen_t = 0.0

  def _load_trims(self) -> UserTrimOffsets:
    raw = self.params.get("MandoEcsTrimJson")
    if not raw:
      return UserTrimOffsets()
    try:
      return UserTrimOffsets.from_dict(json.loads(raw))
    except Exception:
      return UserTrimOffsets()

  def _save_state_params(self, note: str = "") -> None:
    try:
      self.params.put("MandoEcsManualMode", self.manual_mode.value)
      self.params.put("MandoEcsLongMode", self.sp_long_mode.value)
      self.params.put_bool("MandoEcsAutoLong", self.auto_long_enabled)
      self.params.put("MandoEcsTrimJson", json.dumps(self.trims.to_dict()))
      status = {
        "verified": self.ecu_verified,
        "supplier_id": self.addr_map.supplier_id if self.addr_map else "",
        "active_mode": self.active_mode.value,
        "manual_mode": self.manual_mode.value,
        "sp_long_mode": self.sp_long_mode.value,
        "auto_long": self.auto_long_enabled,
        "paused": self.paused,
        "contended": self.contention.contended,
        "stiffness_pct": self.active_cal.overall_stiffness_pct,
        "trims": self.trims.to_dict(),
        "note": note or self.tune_state.last_action_summary,
      }
      self.params.put("MandoEcsStatus", json.dumps(status))
    except Exception:
      pass

  def _wait_for_mando_ecs_enabled(self) -> bool:
    """Checks CarParamsSP for HyundaiFlagsSP.MANDO_ECS (set only when 0x167 + MandoEcsEnabled)."""
    while True:
      raw_sp = self.params.get("CarParamsSP")
      if raw_sp:
        try:
          with custom.CarParamsSP.from_bytes(raw_sp) as cp_sp:
            if bool(cp_sp.flags & HyundaiFlagsSP.MANDO_ECS.value):
              cloudlog.info("mando_ecsd: HyundaiFlagsSP.MANDO_ECS active")
              return True
            cloudlog.info("mando_ecsd: HyundaiFlagsSP.MANDO_ECS not enabled for this car/session, idling")
            return False
        except Exception:
          pass
      time.sleep(0.5)

  def _drain_can_and_parse(self, rx_capture: dict[int, bytes] | None = None) -> None:
    now_s = time.monotonic()
    contention = self.contention
    own_tx = self.own_tx_in_flight
    paused = self.paused
    ws = self.wheel_speeds
    for pkt in messaging.drain_sock(self.can_sock):
      for f in pkt.can:
        if f.src != 0:
          continue
        addr = f.address

        if addr in _CONTENTION_BUS0_IDS:
          was_contended = contention.contended
          if contention.observe_can_frame(0, addr, now_s, own_tx_in_flight=own_tx):
            if not was_contended and not paused:
              cloudlog.warning(f"mando_ecsd: External ECS traffic on Bus 0 (0x{addr:03X}) — yielding for {contention.quiet_restart_s:.0f}s")
              self._save_state_params("ModuleMaster contention — yielding")

        if addr == CAN_DAMPER_STATUS_ID:
          self.last_167_seen_t = now_s
        elif addr == 0x220:  # ESP12
          dat = f.dat
          if len(dat) >= 7:
            raw_lat = ((dat[1] & 0x07) << 8) | dat[0]
            raw_lon = ((dat[2] & 0xFF) << 3) | ((dat[1] >> 5) & 0x07)
            raw_cyl = ((dat[4] & 0x3F) << 6) | ((dat[3] >> 2) & 0x3F)
            raw_yaw = ((dat[6] & 0x1F) << 8) | dat[5]
            self.lat_g = ((raw_lat * 0.01) - 10.23) * _INV_GRAVITY
            self.long_g = ((raw_lon * 0.01) - 10.23) * _INV_GRAVITY
            self.brake_psi = (raw_cyl * 0.1) * 14.5038
            self.yaw_rate_deg_s = (raw_yaw * 0.01) - 40.95
        elif addr == 0x386:  # WHL_SPD11
          dat = f.dat
          if len(dat) >= 8:
            fl = (((dat[1] & 0x3F) << 8) | dat[0]) * 0.03125
            fr = (((dat[3] & 0x3F) << 8) | dat[2]) * 0.03125
            rl = (((dat[5] & 0x3F) << 8) | dat[4]) * 0.03125
            rr = (((dat[7] & 0x3F) << 8) | dat[6]) * 0.03125
            ws[0] = fl
            ws[1] = fr
            ws[2] = rl
            ws[3] = rr
            avg = 0.25 * (fl + fr + rl + rr)
            self.wheel_ripple_kmh = abs(avg - self.prev_wheel_avg)
            self.prev_wheel_avg = avg
            front_avg = 0.5 * (fl + fr)
            rear_avg = 0.5 * (rl + rr)
            self.rear_slip_pct = ((rear_avg / front_avg) - 1.0) * 100.0 if front_avg > 5.0 else 0.0
        elif addr == 0x2B0:  # SAS11
          dat = f.dat
          if len(dat) >= 3:
            raw_ang = dat[0] | (dat[1] << 8)
            if raw_ang >= 0x8000:
              raw_ang -= 0x10000
            self.steer_angle_deg = raw_ang * 0.1
            self.steer_rate_deg_s = dat[2] * 4.0
        elif rx_capture is not None and addr in _RX_CAPTURE_BUS0_IDS:
          rx_capture[addr] = bytes(f.dat)

  def _send_and_wait_ack(self, frames: list[tuple[int, bytes]], expect_data_frames: int = 0, timeout_s: float = 0.18) -> tuple[bytes | None, dict[int, bytes]]:
    if self.contention.contended:
      return None, {}
    rx: dict[int, bytes] = {}
    self.own_tx_in_flight = True
    try:
      for addr, dat in frames:
        if not send_ecs_can_frame(addr, dat, bus=0):
          return None, rx
      deadline = time.monotonic() + timeout_s
      while time.monotonic() < deadline:
        self._drain_can_and_parse(rx_capture=rx)
        if self.contention.contended:
          return None, rx
        if CAN_CAL_RX_ACK_ID in rx:
          if expect_data_frames == 0 or all(CAN_CAL_RX_DATA_IDS[i] in rx for i in range(expect_data_frames)):
            return rx[CAN_CAL_RX_ACK_ID], rx
        time.sleep(0.005)
      return rx.get(CAN_CAL_RX_ACK_ID), rx
    finally:
      self.own_tx_in_flight = False

  def _read_ram_addresses(self, addrs: list[int]) -> dict[int, int] | None:
    out: dict[int, int] = {}
    for offset in range(0, len(addrs), 16):
      chunk = addrs[offset:offset + 16]
      num_reply = (len(chunk) + 3) // 4
      ack, rx = self._send_and_wait_ack(build_can_read_burst(chunk), expect_data_frames=num_reply)
      if ack is None or self.contention.contended:
        return None
      out.update(decode_can_read_reply(chunk, rx))
    return out

  def _probe_and_snapshot_ecu(self) -> bool:
    """Read-only verification of factory ECS ECU RAM map + initial 125-byte snapshot."""
    if self.contention.contended or (time.monotonic() - self.last_167_seen_t) > 3.0:
      return False
    ack, _ = self._send_and_wait_ack([(CAN_CAL_TX_CMD_ID, CAN_HANDSHAKE_PING)])
    if ack is None:
      return False

    for addr_map in ECS_ADDRESS_MAPS.values():
      rs = addr_map.ride_speed_spec
      hs = addr_map.handling_speed_spec
      probe_addrs = [rs.base_addr + i for i in range(rs.length)] + [hs.base_addr + i for i in range(hs.length)]
      read_bytes = self._read_ram_addresses(probe_addrs)
      if read_bytes is not None and verify_speed_axes_match(read_bytes, addr_map):
        all_addrs = [spec.base_addr + i for spec in addr_map.tables for i in range(spec.length)]
        snap = self._read_ram_addresses(all_addrs)
        if snap is not None and len(snap) == addr_map.total_bytes:
          self.addr_map = addr_map
          if self.stock_snapshot is None:
            self.stock_snapshot = dict(snap)
          self.last_written_ram = dict(snap)
          self.ecu_verified = True
          cloudlog.info(f"mando_ecsd: Verified {addr_map.supplier_id} ({addr_map.description}), snapshotted {len(snap)} B")
          self._save_state_params(f"Verified {addr_map.supplier_id}")
          return True
    cloudlog.warning("mando_ecsd: 0x675 responded but speed-axis signature did not match any verified RAM map — staying read-only")
    self._save_state_params("Unverified ECS map — read-only safe mode")
    return False

  def _write_ram_entries(self, entries: list[tuple[int, int]], label: str) -> bool:
    if not self.ecu_verified or self.contention.contended:
      return False
    self.own_tx_in_flight = True
    try:
      send_ecs_can_frame(CAN_CAL_TX_CMD_ID, CAN_HANDSHAKE_UNLOCK, bus=0)
      send_ecs_can_frame(CAN_CAL_TX_CMD_ID, CAN_HANDSHAKE_WRITE_EN, bus=0)
      time.sleep(0.015)
    finally:
      self.own_tx_in_flight = False

    for offset in range(0, len(entries), 8):
      end_idx = min(offset + 8, len(entries))
      chunk = entries[offset:end_idx]
      next_b = entries[end_idx][1] if end_idx < len(entries) else 0x00
      ack, _ = self._send_and_wait_ack(build_can_write_burst(chunk, next_byte_after_chunk=next_b))
      if ack is None or self.contention.contended:
        cloudlog.warning(f"mando_ecsd: Write burst aborted @ {offset}/{len(entries)} ({label})")
        return False

    self.last_written_ram = {addr: val for addr, val in entries}
    self.last_write_t = time.monotonic()
    cloudlog.info(f"mando_ecsd: Applied {label} ({len(entries)} B)")
    return True

  def _apply_active_mode_or_cal(self, cal: EcsCalibration, reason: str) -> bool:
    if self.addr_map is None:
      return False
    if self.active_mode == AutoTuneTargetMode.STOCK:
      if not self.stock_snapshot:
        return False
      entries = sorted(self.stock_snapshot.items())
      ok = self._write_ram_entries(entries, f"Stock Restore ({reason})")
      if ok:
        self.last_applied_cal = cal
        self._save_state_params(f"Restored Stock ({reason})")
      return ok
    entries = compile_direct_can_ram_entries(cal, self.addr_map)
    ok = self._write_ram_entries(entries, f"{self.active_mode.label} {cal.overall_stiffness_pct}% ({reason})")
    if ok:
      self.last_applied_cal = cal
      self._save_state_params(f"{self.active_mode.label} ({cal.overall_stiffness_pct}%) — {reason}")
    return ok

  def _toast_state_and_suffix(self) -> tuple[str, str]:
    if self.contention.contended:
      return "queued", " • Queued (ModuleMaster)"
    if not self.ecu_verified:
      return "confirmed", " • Waiting for ECU"
    return "confirmed", ""

  def _set_active_mode(self, mode: AutoTuneTargetMode, reason: str, speak: bool = False, show_toast: bool = False) -> None:
    self.active_mode = mode
    self.tune_state = AutoTuneState(target_mode=mode, last_action_summary=reason)
    self.active_cal = baseline_for_mode(mode, self.trims)
    self.force_write_pending = True
    if speak:
      send_ecs_sound_clip(mode.sound_clip)
    if show_toast or speak:
      toast_state, suffix = self._toast_state_and_suffix()
      subtitle = "Factory damping" if mode == AutoTuneTargetMode.STOCK else f"ECS {self.active_cal.overall_stiffness_pct}%"
      send_ecs_ui_toast(mode.label.upper(), f"{subtitle}{suffix}", state=toast_state, duration_s=3.5)
    self._save_state_params(reason)

  def _handle_voice_commands(self) -> None:
    for msg in self.cmd_rx.drain():
      kind = msg.get("kind", "")
      clip = msg.get("sound_clip", "")
      summary = msg.get("summary", kind)
      long_active = bool(self.sm["carControl"].longActive) if self.sm.seen["carControl"] else False
      toast_state, suffix = self._toast_state_and_suffix()

      if kind == "mode":
        mode = AutoTuneTargetMode.from_id(msg.get("mode"), AutoTuneTargetMode.ADAPTIVE_GT)
        self.paused = False
        if long_active:
          self.sp_session_override = True
        else:
          self.manual_mode = mode
        self._set_active_mode(mode, f"Voice: {summary}", speak=True, show_toast=True)
      elif kind == "trim":
        delta = msg.get("trim_delta") or {}
        self.trims = self.trims.add(
          overall=int(delta.get("overall", 0)),
          front=int(delta.get("front", 0)),
          rear=int(delta.get("rear", 0)),
          rebound=int(delta.get("rebound", 0)),
          comp=int(delta.get("comp", 0)),
          roll_bias=int(delta.get("roll_bias", 0)),
          dive_bias=int(delta.get("dive_bias", 0)),
          squat_bias=int(delta.get("squat_bias", 0)),
          yaw_bias=int(delta.get("yaw_bias", 0)),
        )
        if self.active_mode == AutoTuneTargetMode.STOCK:
          # Applying a stiffness trim from Stock switches into Adaptive GT so trims take effect immediately
          self.active_mode = AutoTuneTargetMode.ADAPTIVE_GT
          if not long_active:
            self.manual_mode = AutoTuneTargetMode.ADAPTIVE_GT
        self.active_cal = baseline_for_mode(self.active_mode, self.trims)
        self.force_write_pending = True
        if clip:
          send_ecs_sound_clip(clip)
        send_ecs_ui_toast(summary.upper(), f"{self.active_mode.label} • {self.active_cal.overall_stiffness_pct}%{suffix}", state=toast_state, duration_s=3.5)
        self._save_state_params(f"Voice trim: {summary}")
      elif kind == "reset_trim":
        self.trims = UserTrimOffsets()
        self.active_cal = baseline_for_mode(self.active_mode, self.trims)
        self.force_write_pending = True
        send_ecs_sound_clip("trim_reset")
        send_ecs_ui_toast("TRIMS RESET", f"{self.active_mode.label} • {self.active_cal.overall_stiffness_pct}%{suffix}", state=toast_state, duration_s=3.5)
        self._save_state_params("Voice: trims reset")
      elif kind == "auto_long":
        self.auto_long_enabled = True
        self.sp_session_override = False
        self.paused = False
        if long_active:
          self._set_active_mode(self.sp_long_mode, "Voice: Auto SP-Long Max Comfort", speak=False, show_toast=False)
        send_ecs_sound_clip("auto_comfort")
        send_ecs_ui_toast("AUTO COMFORT", f"SP-Long -> {self.sp_long_mode.label}{suffix}", state=toast_state, duration_s=3.5)
        self._save_state_params("Auto SP-Long Max Comfort enabled")
      elif kind == "pause":
        self.paused = True
        send_ecs_sound_clip("paused")
        send_ecs_ui_toast("ECS PAUSED", "Auto-tuning paused", state="queued", duration_s=3.5)
        self._save_state_params("Voice: ECS tuning paused")
      elif kind == "resume":
        self.paused = False
        self.force_write_pending = True
        send_ecs_sound_clip("resumed")
        send_ecs_ui_toast("ECS RESUMED", f"{self.active_mode.label} • {self.active_cal.overall_stiffness_pct}%{suffix}", state=toast_state, duration_s=3.5)
        self._save_state_params("Voice: ECS tuning resumed")

  def _update_imu_and_carstate(self, build_sample: bool = True) -> TelemetrySample | None:
    sm = self.sm
    sm.update(0)
    if sm.updated["accelerometer"]:
      acc_msg = sm["accelerometer"]
      if acc_msg.which() == "acceleration":
        acc = acc_msg.acceleration.v
        if len(acc) >= 3:
          # High-pass vertical axis around 1g (device-mounted IMU z or norm)
          z = float(acc[2])
          self.gravity_z_lp = 0.96 * self.gravity_z_lp + 0.04 * z
          self.vert_heave_g = (z - self.gravity_z_lp) * _INV_GRAVITY
    if sm.updated["gyroscope"]:
      gyr_msg = sm["gyroscope"]
      gyr_which = gyr_msg.which()
      gyr = None
      if gyr_which == "gyro":
        gyr = gyr_msg.gyro.v
      elif gyr_which == "gyroUncalibrated":
        gyr = gyr_msg.gyroUncalibrated.v
      if gyr is not None and len(gyr) >= 3:
        self.roll_rate_deg_s = math.degrees(float(gyr[0]))
        self.pitch_rate_deg_s = math.degrees(float(gyr[1]))

    if not build_sample:
      return None

    if sm.seen["carState"]:
      cs = sm["carState"]
      speed_kmh = float(cs.vEgo * 3.6)
      dep_gas = float(cs.deprecated.gas)
      gas_val = dep_gas if dep_gas > 0.0 else (1.0 if cs.gasPressed else 0.0)
      self.pedal_pct = gas_val * 100.0
      self.tcs_active = bool(cs.espActive)
    else:
      ws = self.wheel_speeds
      speed_kmh = 0.25 * (ws[0] + ws[1] + ws[2] + ws[3])
    return TelemetrySample(
      speed_kmh=speed_kmh,
      accel_lat_g=self.lat_g,
      accel_long_g=self.long_g,
      vertical_heave_g=self.vert_heave_g,
      yaw_rate_deg_s=self.yaw_rate_deg_s,
      pitch_rate_deg_s=self.pitch_rate_deg_s,
      roll_rate_deg_s=self.roll_rate_deg_s,
      steer_angle_deg=self.steer_angle_deg,
      steer_rate_deg_s=self.steer_rate_deg_s,
      brake_psi=self.brake_psi,
      pedal_pct=self.pedal_pct,
      rear_slip_pct=self.rear_slip_pct,
      wheel_ripple_kmh=self.wheel_ripple_kmh,
      tcs_or_esp_active=self.tcs_active,
    )

  def _handle_longitudinal_transitions(self, now_s: float) -> None:
    if not self.sm.seen["carControl"]:
      return
    long_active = bool(self.sm["carControl"].longActive)

    if long_active and not self.prev_long_active:
      self.disengage_pending_since = None
      self.sp_session_override = False
      if self.auto_long_enabled and not self.paused and self.active_mode != self.sp_long_mode:
        self._set_active_mode(self.sp_long_mode, f"SP Longitudinal engaged -> {self.sp_long_mode.label}", speak=True)
    elif (not long_active) and self.prev_long_active:
      self.disengage_pending_since = now_s
    elif (not long_active) and self.disengage_pending_since is not None:
      if (now_s - self.disengage_pending_since) >= DISENGAGE_DEBOUNCE_S:
        self.disengage_pending_since = None
        self.sp_session_override = False
        if self.auto_long_enabled and not self.paused and self.active_mode != self.manual_mode:
          self._set_active_mode(self.manual_mode, f"SP Longitudinal disengaged -> {self.manual_mode.label}", speak=False)

    self.prev_long_active = long_active

  def run(self) -> None:
    set_core_affinity([0, 1, 2, 3])
    try:
      os.nice(10)
    except Exception:
      pass

    if not self._wait_for_mando_ecs_enabled():
      while True:
        time.sleep(5.0)

    cloudlog.info("mando_ecsd: started (Direct C-CAN 0x670..0x679)")
    while True:
      now_s = time.monotonic()
      self._drain_can_and_parse()
      step_due = (now_s - self.last_step_t) >= AUTOTUNE_STEP_PERIOD_S
      sample = self._update_imu_and_carstate(build_sample=step_due)
      self._handle_voice_commands()

      # Contention auto-restart check
      if self.contention.update(now_s):
        cloudlog.info("mando_ecsd: ModuleMaster contention cleared (15s quiet) — auto-restarting ECS tuning")
        self.ecu_verified = False  # re-probe & refresh snapshot before resuming writes
        self.force_write_pending = True
        self._save_state_params("Contention cleared — resuming")

      if self.contention.contended:
        time.sleep(0.05)
        continue

      # Verify ECS ECU read-only before any writes
      if not self.ecu_verified:
        if (now_s - self.last_probe_t) >= PROBE_RETRY_INTERVAL_S:
          self.last_probe_t = now_s
          if self._probe_and_snapshot_ecu():
            # Apply initial active mode if not Stock
            if self.active_mode != AutoTuneTargetMode.STOCK and not self.paused:
              self.force_write_pending = True
        time.sleep(0.05)
        continue

      self._handle_longitudinal_transitions(now_s)

      if self.paused:
        time.sleep(0.05)
        continue

      # Immediate write when user switched mode / voice trim / SP longitudinal transitioned
      if self.force_write_pending:
        self.force_write_pending = False
        self._apply_active_mode_or_cal(self.active_cal, self.tune_state.last_action_summary)

      # 2 Hz closed-loop telemetry auto-tuner
      if step_due and sample is not None:
        self.last_step_t = now_s
        self.sample_window.append(sample)
        if self.active_mode != AutoTuneTargetMode.STOCK:
          self.tune_state, new_cal, changed = step_telemetry_auto_tune(
            self.tune_state, self.active_cal, sample, list(self.sample_window), trims=self.trims,
          )
          self.active_cal = new_cal
          ref_cal = self.last_applied_cal or baseline_for_mode(self.active_mode, self.trims)
          if changed and max_table_delta_pct(new_cal, ref_cal) >= AUTOTUNE_DELTA_DEADBAND_PCT:
            if (now_s - self.last_write_t) >= AUTOTUNE_WRITE_MIN_INTERVAL_S:
              self._apply_active_mode_or_cal(new_cal, self.tune_state.last_action_summary)

      time.sleep(0.02)


def main() -> None:
  daemon = MandoEcsDaemon()
  daemon.run()


if __name__ == "__main__":
  main()
