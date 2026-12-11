#!/usr/bin/env python3
from __future__ import annotations
import os
import time
import threading

import openpilot.cereal.messaging as messaging

from openpilot.cereal import log, custom
from opendbc.car.structs import car

from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process, Priority, Ratekeeper
from openpilot.common.swaglog import cloudlog, ForwardingHandler

from opendbc.car import DT_CTRL, structs
from opendbc.car.can_definitions import CanData, CanRecvCallable, CanSendCallable
from opendbc.car.carlog import carlog
from opendbc.car.fw_versions import ObdCallback
from opendbc.car.car_helpers import get_car, interfaces
from opendbc.car.interfaces import CarInterfaceBase, RadarInterfaceBase
from openpilot.selfdrive.pandad import can_capnp_to_list, can_list_to_can_capnp
from openpilot.selfdrive.car.cruise import VCruiseHelper
from openpilot.selfdrive.car.helpers import convert_carControlSP, convert_to_capnp

from openpilot.sunnypilot.mads.helpers import set_alternative_experience, set_car_specific_params
from openpilot.sunnypilot.selfdrive.car import interfaces as sunnypilot_interfaces
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.sunnypilot.mando_ecs.can_bridge import EcsCanTxReceiver

REPLAY = "REPLAY" in os.environ

EventName = log.OnroadEvent.EventName
_SELFDRIVE_INIT_EVENT = EventName.selfdriveInitializing
_SELFDRIVE_INIT_RAW = getattr(_SELFDRIVE_INIT_EVENT, 'raw', _SELFDRIVE_INIT_EVENT)

CAR_PARAMS_LOG_PERIOD = int(50. / DT_CTRL)
_MONOTONIC_NS = time.monotonic_ns

try:
  _RADAR_ERROR_SCHEMA_FAST = (
    frozenset(structs.RadarData.Error.schema.fields.keys()) == frozenset((
      'canError', 'radarFault', 'wrongConfig', 'radarUnavailableTemporary',
    ))
  )
except AttributeError:
  _RADAR_ERROR_SCHEMA_FAST = False

try:
  _CAR_STATE_SP_SCHEMA_FAST = tuple(custom.CarStateSP.schema.fields.keys()) == ('speedLimit',)
except AttributeError:
  _CAR_STATE_SP_SCHEMA_FAST = False

# forward
carlog.addHandler(ForwardingHandler(cloudlog))


def _disabled_ecus_shm_path() -> str:
  return os.path.join(Paths.shm_path(), "openpilot_disabled_ecus" + os.environ.get("OPENPILOT_PREFIX", ""))


def write_disabled_ecus_handoff(ecus: list[tuple[int, int, int | None]]) -> None:
  """Publish UDS-disabled ECUs in shared memory so pandad can gracefully re-enable them on exit."""
  path = _disabled_ecus_shm_path()
  if not ecus:
    try:
      os.unlink(path)
    except FileNotFoundError:
      pass
    except OSError:
      cloudlog.exception("Failed removing disabled ECUs handoff file")
    return

  lines = []
  for addr, bus, sub_addr in ecus:
    if sub_addr is None:
      lines.append(f"0x{int(addr):x}:{int(bus)}\n")
    else:
      lines.append(f"0x{int(addr):x}:{int(bus)}:0x{int(sub_addr):x}\n")
  tmp_path = f"{path}.{os.getpid()}.tmp"
  try:
    with open(tmp_path, "w", encoding="ascii") as f:
      f.writelines(lines)
    os.replace(tmp_path, path)
  except OSError:
    cloudlog.exception("Failed writing disabled ECUs handoff file")
    try:
      os.unlink(tmp_path)
    except OSError:
      pass


def obd_callback(params: Params) -> ObdCallback:
  def set_obd_multiplexing(obd_multiplexing: bool):
    if params.get_bool("ObdMultiplexingEnabled") != obd_multiplexing:
      cloudlog.warning(f"Setting OBD multiplexing to {obd_multiplexing}")
      params.remove("ObdMultiplexingChanged")
      params.put_bool("ObdMultiplexingEnabled", obd_multiplexing, block=True)
      params.get_bool("ObdMultiplexingChanged", block=True)
      cloudlog.warning("OBD multiplexing set successfully")
  return set_obd_multiplexing


def can_comm_callbacks(logcan: messaging.SubSocket, sendcan: messaging.PubSocket) -> tuple[CanRecvCallable, CanSendCallable]:
  def can_recv(wait_for_one: bool = False) -> list[list[CanData]]:
    """
    wait_for_one: wait the normal logcan socket timeout for a CAN packet, may return empty list if nothing comes

    Returns: CAN packets comprised of CanData objects for easy access
    """
    ret = []
    for can in messaging.drain_sock(logcan, wait_for_one=wait_for_one):
      ret.append([CanData(msg.address, msg.dat, msg.src) for msg in can.can])
    return ret

  def can_send(msgs: list[CanData]) -> None:
    sendcan.send(can_list_to_can_capnp(msgs, msgtype='sendcan'))

  return can_recv, can_send


class Car:
  CI: CarInterfaceBase
  RI: RadarInterfaceBase
  CP: car.CarParams
  CP_SP: structs.CarParamsSP
  CP_SP_capnp: custom.CarParamsSP

  def __init__(self, CI=None, RI=None) -> None:
    self.can_sock = messaging.sub_sock('can', timeout=20)
    self.sm = messaging.SubMaster(['pandaStates', 'carControl', 'onroadEvents'] + ['carControlSP', 'longitudinalPlanSP'])
    self.pm = messaging.PubMaster(['sendcan', 'carState', 'carParams', 'carOutput', 'radarTracks'] + ['carParamsSP', 'carStateSP'])

    self.can_rcv_cum_timeout_counter = 0

    self.CC_prev = car.CarControl.new_message()
    self.CS_prev = car.CarState.new_message()
    self.CS_SP_prev = custom.CarStateSP.new_message()
    self.initialized_prev = False

    self.last_actuators_output = structs.CarControl.Actuators()

    self.params = Params()

    self.can_callbacks = can_comm_callbacks(self.can_sock, self.pm.sock['sendcan'])

    is_release = False  # self.params.get_bool("IsReleaseBranch")
    is_release_sp = self.params.get_bool("IsReleaseSpBranch")

    if CI is None:
      # wait for one pandaState and one CAN packet
      print("Waiting for CAN messages...")
      while True:
        can = messaging.recv_one_retry(self.can_sock)
        if len(can.can) > 0:
          break

      alpha_long_allowed = self.params.get_bool("AlphaLongitudinalEnabled")

      cached_params = None
      cached_params_raw = self.params.get("CarParamsCache")
      if cached_params_raw is not None:
        with car.CarParams.from_bytes(cached_params_raw) as _cached_params:
          cached_params = _cached_params

      fixed_fingerprint = (self.params.get("CarPlatformBundle") or {}).get("platform", None)
      init_params_list_sp = sunnypilot_interfaces.initialize_params(self.params)

      self.CI = get_car(*self.can_callbacks, obd_callback(self.params), alpha_long_allowed, is_release, cached_params,
                        fixed_fingerprint, init_params_list_sp, is_release_sp)
      sunnypilot_interfaces.setup_interfaces(self.CI, self.params)
      self.RI = interfaces[self.CI.CP.carFingerprint].RadarInterface(self.CI.CP, self.CI.CP_SP)
      self.CP = self.CI.CP
      self.CP_SP = self.CI.CP_SP

      # continue onto next fingerprinting step in pandad
      self.params.put_bool("FirmwareQueryDone", True, block=True)
    else:
      assert RI is not None
      self.CI, self.CP, self.CP_SP = CI, CI.CP, CI.CP_SP
      self.RI = RI

    self.CP.alternativeExperience = 0
    # mads
    set_alternative_experience(self.CP, self.CP_SP, self.params)
    set_car_specific_params(self.CP, self.CP_SP, self.params)

    openpilot_enabled_toggle = self.params.get_bool("OpenpilotEnabledToggle")
    controller_available = self.CI.CC is not None and openpilot_enabled_toggle and not self.CP.dashcamOnly
    self.CP.passive = not controller_available or self.CP.dashcamOnly
    if self.CP.passive:
      safety_config = structs.CarParams.SafetyConfig()
      safety_config.safetyModel = structs.CarParams.SafetyModel.noOutput
      self.CP.safetyConfigs = [safety_config]

    if self.CP.secOcRequired:
      # Copy user key if available
      try:
        with open("/cache/params/SecOCKey") as f:
          user_key = f.readline().strip()
          if len(user_key) == 32:
            self.params.put("SecOCKey", user_key, block=True)
      except Exception:
        pass

      secoc_key = self.params.get("SecOCKey")
      if secoc_key is not None:
        saved_secoc_key = bytes.fromhex(secoc_key.strip())
        if len(saved_secoc_key) == 16:
          self.CP.secOcKeyAvailable = True
          self.CI.CS.secoc_key = saved_secoc_key
          if controller_available:
            self.CI.CC.secoc_key = saved_secoc_key
        else:
          cloudlog.warning("Saved SecOC key is invalid")

    # Write previous route's CarParams
    prev_cp = self.params.get("CarParamsPersistent")
    if prev_cp is not None:
      self.params.put("CarParamsPrevRoute", prev_cp, block=True)

    # Write CarParams for controls and radard
    cp_bytes = self.CP.to_bytes()
    self.params.put("CarParams", cp_bytes, block=True)
    self.params.put("CarParamsCache", cp_bytes)
    self.params.put("CarParamsPersistent", cp_bytes)

    # Write CarParamsSP for controls
    # convert to pycapnp representation for caching and logging
    self.CP_SP_capnp = convert_to_capnp(self.CP_SP)
    cp_sp_bytes = self.CP_SP_capnp.to_bytes()
    self.params.put("CarParamsSP", cp_sp_bytes, block=True)
    self.params.put("CarParamsSPCache", cp_sp_bytes)
    self.params.put("CarParamsSPPersistent", cp_sp_bytes)

    self.v_cruise_helper = VCruiseHelper(self.CP, self.CP_SP)

    self.is_metric = self.params.get_bool("IsMetric")
    self.initial_cruise_speed = self.params.get("InitialCruiseSpeedKph", return_default=True)
    is_hyundai = self.CP.brand == "hyundai"
    allow_ecs_ram = is_hyundai and bool(self.CP_SP.flags & HyundaiFlagsSP.MANDO_ECS.value)
    allow_hda_chime = is_hyundai and not bool(self.CP.flags & (HyundaiFlags.CANFD | HyundaiFlags.SEND_LFA))
    self.ecs_tx_rx = (
      EcsCanTxReceiver(allow_ecs_ram=allow_ecs_ram, allow_hda_chime=allow_hda_chime)
      if (allow_ecs_ram or allow_hda_chime)
      else None
    )
    self._ecs_drain_into = getattr(self.ecs_tx_rx, "drain_into", None) if self.ecs_tx_rx is not None else None

    # card is driven by can recv, expected at 100Hz
    self.rk = Ratekeeper(100, print_delay_threshold=None)

    # Hoist invariants and per-tick caches
    self._passive = bool(self.CP.passive)
    self._cc_enabled_prev = False
    self._cc_sp_reader_prev = None
    self._cc_sp_dc_prev = None
    self._prev_onroad_events = None
    self._has_selfdrive_init = True
    self._onroad_event_name_f = None
    self._can_valid = False

    # Reuse fixed-schema carStateSP Event builder (single Float32 scalar field -> zero arena growth)
    self._cs_sp_use_fast = False
    if _CAR_STATE_SP_SCHEMA_FAST:
      cs_sp_send = messaging.new_message('carStateSP')
      cs_sp_msg = cs_sp_send.carStateSP
      if hasattr(cs_sp_send, '_set_by_field') and hasattr(cs_sp_msg, '_set_by_field'):
        ev_fields = cs_sp_send.schema.fields
        self._cs_sp_send = cs_sp_send
        self._cs_sp_msg = cs_sp_msg
        self._ev_log_mono_time_f = ev_fields['logMonoTime']
        self._ev_valid_f = ev_fields['valid']
        self._cs_sp_speed_limit_f = cs_sp_msg.schema.fields['speedLimit']
        self._cs_sp_use_fast = True

  def state_update(self) -> tuple[car.CarState, custom.CarStateSP | structs.CarStateSP, structs.RadarDataT | None]:
    """carState update loop, driven by can"""

    can_strs = messaging.drain_sock_raw(self.can_sock, wait_for_one=True)
    can_list = can_capnp_to_list(can_strs)

    # Update carState from CAN
    CS, CS_SP = self.CI.update(can_list)
    if not self._cs_sp_use_fast:
      CS_SP = convert_to_capnp(CS_SP)

    # Update radar tracks from CAN
    RD: structs.RadarDataT | None = self.RI.update(can_list)

    self.sm.update(0)

    # Check for CAN timeout
    if not can_strs:
      self.can_rcv_cum_timeout_counter += 1
    elif REPLAY:
      self.can_log_mono_time = can_list[0][0]

    cc_enabled = self.sm['carControl'].enabled
    self.v_cruise_helper.update_speed_limit_assist(self.is_metric, self.sm['longitudinalPlanSP'])
    self.v_cruise_helper.update_v_cruise(CS, cc_enabled, self.is_metric)
    if cc_enabled and not self._cc_enabled_prev:
      # Use CarState w/ buttons from the step selfdrived enables on
      self.v_cruise_helper.initialize_v_cruise(self.CS_prev, self.initial_cruise_speed)

    # TODO: mirror the carState.cruiseState struct?
    CS.vCruise = float(self.v_cruise_helper.v_cruise_kph)
    CS.vCruiseCluster = float(self.v_cruise_helper.v_cruise_cluster_kph)

    return CS, CS_SP, RD

  def state_publish(self, CS: car.CarState, CS_SP: custom.CarStateSP | structs.CarStateSP, RD: structs.RadarDataT | None):
    """carState and carParams publish loop"""

    sm = self.sm
    pm = self.pm
    log_car_params = (sm.frame % CAR_PARAMS_LOG_PERIOD) == 0
    can_valid = CS.canValid
    self._can_valid = can_valid

    # carParams - logged every 50 seconds (> 1 per segment)
    if log_car_params:
      cp_send = messaging.new_message('carParams')
      cp_send.valid = True
      cp_send.carParams = self.CP
      pm.send('carParams', cp_send)

    # publish new carOutput
    co_send = messaging.new_message('carOutput')
    co_send.valid = sm.alive['carControl'] and sm.freq_ok['carControl'] and sm.valid['carControl']
    co_send.carOutput.actuatorsOutput = self.last_actuators_output
    pm.send('carOutput', co_send)

    # kick off controlsd step while we actuate the latest carControl packet
    CS.canErrorCounter = self.can_rcv_cum_timeout_counter
    CS.cumLagMs = -self.rk.remaining * 1000.
    cs_send = messaging.new_message('carState')
    cs_send.valid = can_valid
    cs_send.carState = CS
    pm.send('carState', cs_send)

    if RD is not None:
      tracks_msg = messaging.new_message('radarTracks')
      # only CAN errors are invalid like carState, selfdrived handles the radar's own errors
      tracks_msg.valid = not RD.errors.canError
      tracks_msg.radarTracks = RD
      pm.send('radarTracks', tracks_msg)

    # carParamsSP - logged every 50 seconds (> 1 per segment)
    if log_car_params:
      cp_sp_send = messaging.new_message('carParamsSP')
      cp_sp_send.valid = True
      cp_sp_send.carParamsSP = self.CP_SP_capnp
      pm.send('carParamsSP', cp_sp_send)

    if self._cs_sp_use_fast:
      cs_sp_send = self._cs_sp_send
      cs_sp_send._set_by_field(self._ev_log_mono_time_f, _MONOTONIC_NS())
      cs_sp_send._set_by_field(self._ev_valid_f, can_valid)
      self._cs_sp_msg._set_by_field(self._cs_sp_speed_limit_f, CS_SP.speedLimit)
      pm.send('carStateSP', cs_sp_send.to_bytes())
      if hasattr(cs_sp_send, 'clear_write_flag'):
        cs_sp_send.clear_write_flag()
    else:
      cs_sp_send = messaging.new_message('carStateSP')
      cs_sp_send.valid = can_valid
      cs_sp_send.carStateSP = convert_to_capnp(CS_SP) if isinstance(CS_SP, structs.CarStateSP) else CS_SP
      pm.send('carStateSP', cs_sp_send)

  def controls_update(self, CS: car.CarState, CC: car.CarControl, CC_SP: custom.CarControlSP, can_valid: bool | None = None):
    """control update loop, driven by carControl"""

    if not self.initialized_prev:
      # Initialize CarInterface, once controls are ready
      # TODO: this can make us miss at least a few cycles when doing an ECU knockout
      self.CI.init(self.CP, self.CP_SP, *self.can_callbacks)
      write_disabled_ecus_handoff(self.CI.get_disabled_ecus(self.CP, self.CP_SP))
      # signal pandad to switch to car safety mode immediately
      self.params.put_bool("ControlsReady", True, block=True)

    if self.sm.alive['carControl']:
      # send car controls over can
      now_nanos = self.can_log_mono_time if REPLAY else _MONOTONIC_NS()
      if CC_SP is self._cc_sp_reader_prev and self._cc_sp_dc_prev is not None:
        cc_sp_dc = self._cc_sp_dc_prev
      else:
        cc_sp_dc = convert_carControlSP(CC_SP)
        if type(CC_SP).__name__ == '_DynamicStructReader':
          self._cc_sp_reader_prev = CC_SP
          self._cc_sp_dc_prev = cc_sp_dc

      self.last_actuators_output, can_sends = self.CI.apply(CC, cc_sp_dc, now_nanos)
      if self._ecs_drain_into is not None:
        self._ecs_drain_into(can_sends, max_frames=8)
      elif self.ecs_tx_rx is not None:
        ecs_frames = self.ecs_tx_rx.drain(max_frames=8)
        if ecs_frames:
          can_sends.extend(ecs_frames)
      valid = CS.canValid if can_valid is None else can_valid
      self.pm.send('sendcan', can_list_to_can_capnp(can_sends, msgtype='sendcan', valid=valid))

      self.CC_prev = CC
      self._cc_enabled_prev = bool(CC.enabled)

  def step(self):
    CS, CS_SP, RD = self.state_update()

    self.state_publish(CS, CS_SP, RD)

    if self.sm.seen['onroadEvents']:
      onroad_events = self.sm['onroadEvents']
      if isinstance(onroad_events, list) or onroad_events is not self._prev_onroad_events:
        self._prev_onroad_events = onroad_events
        if len(onroad_events) == 0:
          self._has_selfdrive_init = False
        else:
          has_init = False
          name_f = self._onroad_event_name_f
          if name_f is None and hasattr(onroad_events[0], '_get_by_field'):
            name_f = onroad_events[0].schema.fields['name']
            self._onroad_event_name_f = name_f
          if name_f is not None:
            for e in onroad_events:
              if e._get_by_field(name_f).raw == _SELFDRIVE_INIT_RAW:
                has_init = True
                break
          else:
            for e in onroad_events:
              if e.name == _SELFDRIVE_INIT_EVENT:
                has_init = True
                break
          self._has_selfdrive_init = has_init
      initialized = not self._has_selfdrive_init
    else:
      initialized = False

    if not self._passive and initialized:
      self.controls_update(CS, self.sm['carControl'], self.sm['carControlSP'], self._can_valid)

    self.initialized_prev = initialized
    self.CS_prev = CS
    self.CS_SP_prev = CS_SP

  def params_thread(self, evt):
    while not evt.is_set():
      self.is_metric = self.params.get_bool("IsMetric")
      self.initial_cruise_speed = self.params.get("InitialCruiseSpeedKph", return_default=True)

      # sunnypilot
      self.v_cruise_helper.read_custom_set_speed_params()

      evt.wait(0.5)

  def card_thread(self):
    e = threading.Event()
    t = threading.Thread(target=self.params_thread, args=(e, ))
    try:
      t.start()
      while True:
        self.step()
        self.rk.monitor_time()
    finally:
      e.set()
      t.join()
      if self.ecs_tx_rx is not None:
        self.ecs_tx_rx.close()


def main():
  config_realtime_process(4, Priority.CTRL_HIGH)
  car = Car()
  car.card_thread()


if __name__ == "__main__":
  main()
