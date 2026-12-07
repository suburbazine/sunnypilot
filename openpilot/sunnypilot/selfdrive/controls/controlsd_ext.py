"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import threading
import time

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log, custom

from opendbc.car import structs
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.livedelay.helpers import get_lat_delay
from openpilot.sunnypilot.modeld_v2.modeld_base import ModelStateBase
from openpilot.sunnypilot.selfdrive.controls.lib.blinker_pause_lateral import BlinkerPauseLateral
from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_v0 import LatControlTorque as LatControlTorqueV0
from openpilot.sunnypilot.selfdrive.controls.lib.pidd import LatControlPidd, pidd_selected


class ControlsExt(ModelStateBase):
  def __init__(self, CP: structs.CarParams, params: Params):
    ModelStateBase.__init__(self)
    self.CP = CP
    self.params = params
    self._is_torque_tuning: bool = (CP.lateralTuning.which() == 'torque')
    self._param_update_time: float = 0.0
    self._params_thread_started: bool = False
    self.blinker_pause_lateral = BlinkerPauseLateral()
    self.blinker_pause_lateral.get_params()

    self._lagd_toggle: bool = self.params.get_bool("LagdToggle") if self._is_torque_tuning else False
    self._lagd_value_cache: float = float(self.lat_delay)
    self._last_lat_delay_frame: int = -1
    self._cached_stock_lat_delay: float = 0.0

    cloudlog.info("controlsd_ext is waiting for CarParamsSP")
    self.CP_SP = messaging.log_from_bytes(params.get("CarParamsSP", block=True), custom.CarParamsSP)
    cloudlog.info("controlsd_ext got CarParamsSP")
    self.pidd: LatControlPidd | None = None
    self._last_pidd_tp_frame: int = -1

    self.sm_services_ext = ['radarState', 'selfdriveStateSP']
    self.pm_services_ext = ['carControlSP']

    # Reusable fixed-schema carControlSP message (zero List/Text fields written -> zero arena growth)
    self._cc_sp_send = None
    self._cc_sp = None
    self._cc_sp_lead_one = None
    self._cc_sp_lead_two = None
    self._cc_sp_mads = None
    self._cc_sp_icbm = None
    self._last_radar_frame: int = -1
    self._last_mads_tup: tuple | None = None
    self._last_icbm_tup: tuple | None = None

  def initialize_lateral_control(self, lac, CI, dt):
    if pidd_selected(self.CP):
      self.pidd = LatControlPidd(self.CP, self.CP_SP, CI, dt)
      return self.pidd
    enforce_torque_control = self.params.get_bool("EnforceTorqueControl")
    torque_versions = self.params.get("TorqueControlTune")
    if not enforce_torque_control:
      if self._is_torque_tuning:
        return LatControlTorqueV0(self.CP, self.CP_SP, CI, dt)  # FIXME-SP: revert when upstream fixes tuning issues with v1
      return lac

    if torque_versions == 0.0:  # v0
      return LatControlTorqueV0(self.CP, self.CP_SP, CI, dt)
    else:
      return lac

  def params_thread_sp(self, evt: threading.Event) -> None:
    while not evt.wait(PARAMS_UPDATE_PERIOD):
      self.blinker_pause_lateral.get_params()
      if self._is_torque_tuning:
        lagd_toggle = self.params.get_bool("LagdToggle")
        self._lagd_toggle = lagd_toggle
        if not lagd_toggle:
          self._lagd_value_cache = float(self.params.get("LagdValueCache", return_default=True))

  def get_params_sp(self, sm: messaging.SubMaster) -> None:
    if self._params_thread_started:
      if self._is_torque_tuning:
        if self._lagd_toggle:
          rf = sm.recv_frame['lateralDelay']
          if sm.updated['lateralDelay'] or rf != self._last_lat_delay_frame:
            self._last_lat_delay_frame = rf
            self._cached_stock_lat_delay = sm["lateralDelay"].lateralDelay
          self.lat_delay = self._cached_stock_lat_delay
        else:
          self.lat_delay = self._lagd_value_cache
      return

    now = time.monotonic()
    if now - self._param_update_time > PARAMS_UPDATE_PERIOD:
      self.blinker_pause_lateral.get_params()

      if self._is_torque_tuning:
        self.lat_delay = get_lat_delay(self.params, sm["lateralDelay"].lateralDelay)

      self._param_update_time = now

  def get_lat_active(self, sm: messaging.SubMaster, CS=None, ss_sp=None, ss=None) -> bool:
    if self.blinker_pause_lateral.enabled and self.blinker_pause_lateral.update(sm['carState'] if CS is None else CS):
      return False

    if ss_sp is None:
      ss_sp = sm['selfdriveStateSP']
    mads = ss_sp.mads
    if mads.available:
      return bool(mads.active)

    # MADS not available, use stock state to engage
    if ss is None:
      ss = sm['selfdriveState']
    return bool(ss.active)

  @staticmethod
  def get_lead_data(_lead, src: log.RadarState.LeadData) -> None:
    dep = src.deprecated
    _lead.dRel = src.dRel
    _lead.yRel = src.yRel
    _lead.vRel = src.vRel
    _lead.aRel = dep.aRel
    _lead.vLead = src.vLead
    _lead.dPath = dep.dPath
    _lead.vLat = dep.vLat
    _lead.vLeadK = src.vLeadK
    _lead.aLeadK = src.aLeadK
    _lead.fcw = dep.fcw
    _lead.status = src.present
    _lead.aLeadTau = src.aLeadTau
    _lead.modelProb = src.modelProb
    _lead.radar = src.radar
    _lead.radarTrackId = src.radarTrackId

  def state_control_ext(self, sm: messaging.SubMaster) -> custom.CarControlSP:
    CC_SP = custom.CarControlSP.new_message()

    radar = sm['radarState']
    self.get_lead_data(CC_SP.leadOne, radar.leadOne)
    self.get_lead_data(CC_SP.leadTwo, radar.leadTwo)

    ss_sp = sm['selfdriveStateSP']
    # MADS state
    mads_src = ss_sp.mads
    mads_dst = CC_SP.mads
    mads_dst.state = mads_src.state
    mads_dst.enabled = mads_src.enabled
    mads_dst.active = mads_src.active
    mads_dst.available = mads_src.available

    # ICBM state
    icbm_src = ss_sp.intelligentCruiseButtonManagement
    icbm_dst = CC_SP.intelligentCruiseButtonManagement
    icbm_dst.state = icbm_src.state
    icbm_dst.sendButton = icbm_src.sendButton
    icbm_dst.vTarget = icbm_src.vTarget

    return CC_SP

  @staticmethod
  def publish_ext(CC_SP: custom.CarControlSP, sm: messaging.SubMaster, pm: messaging.PubMaster) -> None:
    cc_sp_send = messaging.new_message('carControlSP')
    cc_sp_send.valid = sm['carState'].canValid
    cc_sp_send.carControlSP = CC_SP

    pm.send('carControlSP', cc_sp_send)

  def update_pidd_torque_params(self, sm: messaging.SubMaster) -> None:
    if self.pidd is None:
      return
    recv_frame = getattr(sm, 'recv_frame', None)
    if recv_frame is not None:
      tp_rf = recv_frame['lateralTorqueParameters']
      if not sm.updated['lateralTorqueParameters'] and tp_rf == self._last_pidd_tp_frame:
        return
      self._last_pidd_tp_frame = tp_rf
    torque_params = sm['lateralTorqueParameters']
    if sm.all_checks(['lateralTorqueParameters']) and torque_params.useParams:
      self.pidd.update_torque_parameters(torque_params.latAccelFactorFiltered, torque_params.latAccelOffsetFiltered,
                                         torque_params.frictionCoefficientFiltered)

  def run_ext(self, sm: messaging.SubMaster, pm: messaging.PubMaster, can_valid: bool | None = None, ss_sp=None) -> None:
    self.update_pidd_torque_params(sm)
    cc_sp_send = self._cc_sp_send
    if cc_sp_send is None:
      cc_sp_send = messaging.new_message('carControlSP')
      cc_sp = cc_sp_send.carControlSP
      self._cc_sp_send = cc_sp_send
      self._cc_sp = cc_sp
      self._cc_sp_lead_one = cc_sp.init('leadOne')
      self._cc_sp_lead_two = cc_sp.init('leadTwo')
      self._cc_sp_mads = cc_sp.init('mads')
      self._cc_sp_icbm = cc_sp.init('intelligentCruiseButtonManagement')
      self._last_radar_frame = -1
      self._last_mads_tup = None
      self._last_icbm_tup = None

    # radarState updates at 20 Hz; update leadOne/leadTwo in-place only on change
    recv_frame = getattr(sm, 'recv_frame', None)
    if recv_frame is None or sm.updated['radarState'] or recv_frame['radarState'] != self._last_radar_frame:
      if recv_frame is not None:
        self._last_radar_frame = recv_frame['radarState']
      radar = sm['radarState']
      self.get_lead_data(self._cc_sp_lead_one, radar.leadOne)
      self.get_lead_data(self._cc_sp_lead_two, radar.leadTwo)

    if ss_sp is None:
      ss_sp = sm['selfdriveStateSP']

    mads_src = ss_sp.mads
    mads_state = mads_src.state
    mads_tup = (getattr(mads_state, 'raw', mads_state), mads_src.enabled, mads_src.active, mads_src.available)
    if mads_tup != self._last_mads_tup:
      self._last_mads_tup = mads_tup
      mads_dst = self._cc_sp_mads
      mads_dst.state = mads_state
      mads_dst.enabled = mads_tup[1]
      mads_dst.active = mads_tup[2]
      mads_dst.available = mads_tup[3]

    icbm_src = ss_sp.intelligentCruiseButtonManagement
    icbm_state = icbm_src.state
    icbm_btn = icbm_src.sendButton
    icbm_tup = (getattr(icbm_state, 'raw', icbm_state), getattr(icbm_btn, 'raw', icbm_btn), icbm_src.vTarget)
    if icbm_tup != self._last_icbm_tup:
      self._last_icbm_tup = icbm_tup
      icbm_dst = self._cc_sp_icbm
      icbm_dst.state = icbm_state
      icbm_dst.sendButton = icbm_btn
      icbm_dst.vTarget = icbm_tup[2]

    cc_sp_send.logMonoTime = time.monotonic_ns()
    cc_sp_send.valid = sm['carState'].canValid if can_valid is None else can_valid
    pm.send('carControlSP', cc_sp_send.to_bytes())
    if hasattr(cc_sp_send, 'clear_write_flag'):
      cc_sp_send.clear_write_flag()
