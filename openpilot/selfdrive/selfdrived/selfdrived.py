#!/usr/bin/env python3
import inspect
import math
import os
import time
import threading

import openpilot.cereal.messaging as messaging

from openpilot.cereal import log, custom
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY
from opendbc.car.structs import car
from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcClient


from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process, Priority, Ratekeeper, DT_CTRL
from openpilot.common.swaglog import cloudlog
from openpilot.common.gps import get_gps_location_service

from openpilot.selfdrive.car.car_events import CarEvents
from openpilot.selfdrive.locationd.helpers import PoseCalibrator, Pose
from openpilot.selfdrive.selfdrived.events import Events, ET
from openpilot.selfdrive.selfdrived.helpers import ExcessiveActuationCheck
from openpilot.selfdrive.selfdrived.state import StateMachine
from openpilot.selfdrive.selfdrived.alertmanager import AlertManager, set_offroad_alert

from openpilot.common.version import get_build_metadata
from openpilot.common.hardware import HARDWARE

from openpilot.sunnypilot.mads.mads import ModularAssistiveDrivingSystem
from openpilot.sunnypilot import get_sanitize_int_param
from openpilot.sunnypilot.selfdrive.car.car_specific import CarSpecificEventsSP
from openpilot.sunnypilot.selfdrive.car.intelligent_cruise_button_management.controller import IntelligentCruiseButtonManagement
from openpilot.sunnypilot.selfdrive.selfdrived.button_state_tracker import ButtonStateTracker
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP

REPLAY = "REPLAY" in os.environ
SIMULATION = "SIMULATION" in os.environ
TESTING_CLOSET = "TESTING_CLOSET" in os.environ

LONGITUDINAL_PERSONALITY_MAP = {v: k for k, v in log.LongitudinalPersonality.schema.enumerants.items()}

ThermalStatus = log.DeviceState.ThermalStatus
State = log.SelfdriveState.OpenpilotState
PandaType = log.PandaState.PandaType
FaultType = log.PandaState.FaultType
CalStatus = log.ExtrinsicsCalibration.Status
LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection
EventName = log.OnroadEvent.EventName
EventNameSP = custom.OnroadEventSP.EventName
ButtonType = car.CarState.ButtonEvent.Type
GearShifter = car.CarState.GearShifter
SafetyModel = car.CarParams.SafetyModel
AlertLevel = log.DriverMonitoringState.AlertLevel
MonitoringPolicy = log.DriverMonitoringState.MonitoringPolicy
TurnDirection = custom.ModelDataV2SP.TurnDirection

IGNORED_SAFETY_MODES = frozenset((SafetyModel.silent, SafetyModel.noOutput))
_RESUME_BUTTONS = frozenset((ButtonType.accelCruise, ButtonType.resumeCruise))
_LANE_CHANGE_ACTIVE_STATES = frozenset((LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing))

_ONROAD_EVENTS_INTERVAL = int(1. / DT_CTRL)
_NOT_CAR_INIT_FRAMES = int(2. / DT_CTRL)
_CRUISE_MISMATCH_FRAMES = int(6. / DT_CTRL)
_PANDA_SAFETY_MISMATCH_FRAMES = int(10. / DT_CTRL)
_FAN_STALL_FRAMES = int(15. / DT_CTRL)
_SENSOR_INVALID_FRAMES = int(10. / DT_CTRL)
_STEER_PRESSED_RECENT_FRAMES = int(2. / DT_CTRL)
_GPS_TIMEOUT_FRAMES = int(2. / DT_CTRL)

_CLEAR_NONE: frozenset[str] = frozenset()
_CLEAR_WARNING: frozenset[str] = frozenset((ET.WARNING,))
_CLEAR_NO_ENTRY: frozenset[str] = frozenset((ET.NO_ENTRY,))
_CLEAR_BOTH: frozenset[str] = frozenset((ET.WARNING, ET.NO_ENTRY))


class SelfdriveD:
  def __init__(self, CP=None, CP_SP=None):
    self.params = Params()

    # Ensure the current branch is cached, otherwise the first cycle lags
    build_metadata = get_build_metadata()

    if CP is None:
      cloudlog.info("selfdrived is waiting for CarParams")
      self.CP = messaging.log_from_bytes(self.params.get("CarParams", block=True), car.CarParams)
      cloudlog.info("selfdrived got CarParams")
    else:
      self.CP = CP

    if CP_SP is None:
      cloudlog.info("selfdrived is waiting for CarParamsSP")
      self.CP_SP = messaging.log_from_bytes(self.params.get("CarParamsSP", block=True), custom.CarParamsSP)
      cloudlog.info("selfdrived got CarParamsSP")
    else:
      self.CP_SP = CP_SP

    self.car_events = CarEvents(self.CP)

    self.pose_calibrator = PoseCalibrator()
    self.calibrated_pose: Pose | None = None
    self.excessive_actuation_check = ExcessiveActuationCheck()
    self.excessive_actuation = self.params.get("Offroad_ExcessiveActuation") is not None
    self.big_model_loading = False
    self.big_model_active = False
    self.big_model_failed = False
    self.big_model_ready_t = 0.

    # Setup sockets
    self.pm = messaging.PubMaster(['selfdriveState', 'onroadEvents'] + ['selfdriveStateSP', 'onroadEventsSP'])

    self.gps_location_service = get_gps_location_service(self.params)
    self.gps_packets = [self.gps_location_service]
    self.sensor_packets = ["accelerometer", "gyroscope"]
    self.camera_packets = ["narrowRoadCameraState", "cabinCameraState", "wideRoadCameraState"]

    # TODO: de-couple selfdrived with card/conflate on carState without introducing controls mismatches
    self.car_state_sock = messaging.sub_sock('carState', timeout=20)

    ignore = self.sensor_packets + self.gps_packets + ['alertDebug', 'lateralManeuverPlan'] + ['modelDataV2SP', 'longitudinalPlanSP']
    if SIMULATION:
      ignore += ['cabinCameraState', 'managerState']
    if REPLAY:
      # no vipc in replay will make them ignored anyways
      ignore += ['narrowRoadCameraState', 'wideRoadCameraState']
    self.sm = messaging.SubMaster(['deviceState', 'pandaStates', 'peripheralState', 'modelV2', 'extrinsicsCalibration',
                                   'carOutput', 'driverMonitoringState', 'longitudinalPlan', 'deviceMotion', 'lateralDelay',
                                   'managerState', 'vehicleParameters', 'radarState', 'lateralTorqueParameters',
                                   'controlsState', 'carControl', 'driverAssistance', 'alertDebug', 'userBookmark',
                                   'lateralManeuverPlan', 'modelDataV2SP', 'longitudinalPlanSP'] + \
                                   self.camera_packets + self.sensor_packets + self.gps_packets,
                                  ignore_alive=ignore, ignore_avg_freq=ignore,
                                  ignore_valid=ignore, frequency=int(1/DT_CTRL))

    # read params
    self.is_metric = self.params.get_bool("IsMetric")
    self.is_ldw_enabled = self.params.get_bool("IsLdwEnabled")
    self.disengage_on_accelerator = self.params.get_bool("DisengageOnAccelerator")
    self.chestnut_loading = self.params.get_bool("ChestnutLoading")
    self.chestnut_active = self.params.get("ChestnutActive")
    openpilot_enabled = self.params.get_bool("OpenpilotEnabledToggle")

    car_recognized = self.CP.brand != 'mock'

    # cleanup old params
    if not self.CP.alphaLongitudinalAvailable:
      self.params.remove("AlphaLongitudinalEnabled")

    self.CS_prev = car.CarState.new_message()
    self.AM = AlertManager()
    self.events = Events()

    self.initialized = False
    self.enabled = False
    self.active = False
    self.mismatch_counter = 0
    self.cruise_mismatch_counter = 0
    self.last_steering_pressed_frame = 0
    self.distance_traveled = 0
    self.last_functional_fan_frame = 0
    self.events_prev = []
    self.logged_comm_issue = None
    self.not_running_prev = None
    self.personality = self._personality_param = get_sanitize_int_param(
      "LongitudinalPersonality",
      min(log.LongitudinalPersonality.schema.enumerants.values()),
      max(log.LongitudinalPersonality.schema.enumerants.values()),
      self.params
    )
    self.recalibrating_seen = False
    self.startup_cruise_checked = False
    self.dm_lockout_set = False
    self.dm_uncertain_alerted = False
    self.state_machine = StateMachine()
    self.rk = Ratekeeper(100, print_delay_threshold=None)

    self.ignored_processes = {'mapd', }

    # Determine startup event
    is_remote = build_metadata.openpilot.comma_remote or build_metadata.openpilot.sunnypilot_remote
    self.startup_event = EventName.startup if is_remote and build_metadata.tested_channel else EventName.startupMaster
    if HARDWARE.get_device_type() == 'mici':
      self.startup_event = None
    if not car_recognized:
      self.startup_event = EventName.startupNoCar
    elif car_recognized and self.CP.passive:
      self.startup_event = EventName.startupNoControl
    elif self.CP.secOcRequired and not self.CP.secOcKeyAvailable:
      self.startup_event = EventName.startupNoSecOcKey

    set_offroad_alert("Offroad_CarUnrecognized", not car_recognized)
    if not car_recognized and openpilot_enabled:
      self.events.add(EventName.carUnrecognized, static=True)
    elif self.CP.passive:
      self.events.add(EventName.dashcamMode, static=True)

    self.events_sp = EventsSP()
    self.events_sp_prev = []

    self.mads = ModularAssistiveDrivingSystem(self)
    self.icbm = IntelligentCruiseButtonManagement(self.CP, self.CP_SP)

    self.car_events_sp = CarSpecificEventsSP(self.CP, self.CP_SP)

    self.button_state_tracker = ButtonStateTracker()

    # Hoist immutable CarParams / CarParamsSP fields to avoid 100 Hz pycapnp reads
    self._passive = bool(self.CP.passive)
    self._pcm_cruise = bool(self.CP.pcmCruise)
    self._not_car = bool(self.CP.notCar)
    self._op_long = bool(self.CP.openpilotLongitudinalControl)
    self._icbm_enabled = not self.CP_SP.pcmCruiseSpeed
    self._cp_safety_configs = tuple((sc.safetyModel, sc.safetyParam) for sc in self.CP.safetyConfigs)
    self._cp_alt_exp = self.CP.alternativeExperience

    # Detect optional in-place CarEvents / CarSpecificEventsSP support (avoids per-tick Events alloc)
    self._car_events_inplace = 'events' in inspect.signature(self.car_events.update).parameters
    self._car_events_sp_inplace = 'events_sp' in inspect.signature(self.car_events_sp.update).parameters

    # Chestnut params cached by 10 Hz params_thread (sync fallback if step() is called without run())
    self._params_thread_started = False
    self.chestnut_loading = self.params.get_bool("ChestnutLoading")
    self.chestnut_active = self.params.get("ChestnutActive")
    self._big_model_settle_end = 5.0
    self._big_model_settling_timer_active = True

    # Sub-rate SubMaster caches keyed on recv_frame[service] (initialized to -1 so frame 0 populates defaults)
    self._panda_rf = -1
    self._panda_count = 0
    self._panda_controls_disallowed = False
    self._panda_mismatch_or_rx_count = 0
    self._panda_rx_invalid_count = 0
    self._panda_relay_malfunction_count = 0

    self._device_state_rf = -1
    self._ds_chestnut_present = False
    self._ds_overheat = False
    self._ds_out_of_space = False
    self._ds_low_memory = False
    self._ds_fan_desired_high = False

    self._peripheral_state_rf = -1
    self._ps_panda_known = False
    self._ps_fan_low_rpm = False

    self._dm_rf = -1
    self._dm_too_distracted = False
    self._dm_sleep_warning = False
    self._dm_alert_event: int | None = None

    self._lp_sp_rf = -1
    self._lp_sp_events: tuple[int, ...] = ()

    self._cal_rf = -1
    self._cal_status = CalStatus.uncalibrated
    self._calib_r0 = (1.0, 0.0, 0.0)
    self._calib_r2 = (0.0, 0.0, 1.0)

    self._da_rf = -1
    self._da_ldw = False

    self._dmotion_rf = -1
    self._dmotion_posenet_ok = False
    self._dmotion_inputs_ok = False
    self._has_calibrated_pose = False
    self._calibrated_accel_x = 0.0
    self._calibrated_yaw_rate = 0.0

    self._vp_rf = -1
    self._vp_valid = False
    self._vp_roll_sin_g = 0.0

    self._model_rf = -1
    self._model_lc_state = LaneChangeState.off
    self._model_lc_dir = LaneChangeDirection.none
    self._model_desired_curvature = 0.0
    self._model_hard_brake_predicted = False
    self._model_frame_drop_high = False

    self._mdv2sp_rf = -1
    self._mdv2sp_left_edge_block = False
    self._mdv2sp_right_edge_block = False
    self._mdv2sp_turn_event: int | None = None

    self._manager_rf = -1
    self._manager_has_unignored_not_running = False

    self._radar_rf = -1
    self._radar_error_event: int | None = None
    self._radar_other_error_fields: tuple[str, ...] = tuple(
      k for k in self.sm['radarState'].radarErrors.to_dict().keys()
      if k not in ('canError', 'radarUnavailableTemporary')
    )

    self._lp_rf = -1
    self._lp_fcw = False

    # Reusable capnp builders (selfdriveStateSP is all-scalar; selfdriveState rebuilds on alert text change)
    self._ss_msg = None
    self._ss_struct = None
    self._ss_alert_texts: tuple[str, str, str] | None = None
    self._ss_scalars = None
    self._ss_sp_msg = None
    self._ss_sp_struct = None
    self._ss_sp_mads = None
    self._ss_sp_icbm = None
    self._ss_sp_state = None

  def _refresh_panda_states(self):
    sm = self.sm
    rf = sm.recv_frame['pandaStates']
    if rf == self._panda_rf:
      return
    self._panda_rf = rf
    panda_states = sm['pandaStates']
    self._panda_count = len(panda_states)
    controls_disallowed = False
    mismatch_or_rx_count = 0
    rx_invalid_count = 0
    relay_count = 0
    cp_configs = self._cp_safety_configs
    n_configs = len(cp_configs)
    cp_alt_exp = self._cp_alt_exp
    for i, ps in enumerate(panda_states):
      sm_model = ps.safetyModel
      if sm_model not in IGNORED_SAFETY_MODES and not ps.controlsAllowed:
        controls_disallowed = True
      if i < n_configs:
        cfg_model, cfg_param = cp_configs[i]
        safety_mismatch = (
          sm_model != cfg_model or
          ps.safetyParam != cfg_param or
          ps.alternativeExperience != cp_alt_exp
        )
      else:
        safety_mismatch = sm_model not in IGNORED_SAFETY_MODES
      rx_invalid = ps.safetyRxChecksInvalid
      if rx_invalid:
        rx_invalid_count += 1
        mismatch_or_rx_count += 1
      elif safety_mismatch:
        mismatch_or_rx_count += 1
      faults = ps.faults
      if len(faults) and FaultType.relayMalfunction in faults:
        relay_count += 1
    self._panda_controls_disallowed = controls_disallowed
    self._panda_mismatch_or_rx_count = mismatch_or_rx_count
    self._panda_rx_invalid_count = rx_invalid_count
    self._panda_relay_malfunction_count = relay_count

  def update_events(self, CS, button_events=None, cruise_state=None):
    """Compute onroadEvents from carState"""

    self.events.clear()
    self.events_sp.clear()

    sm = self.sm
    recv_frame = sm.recv_frame
    frame = sm.frame

    controlstate = sm['controlsState']
    lcs = controlstate.lateralControlState
    lcs_which = lcs.which()
    if lcs_which == 'debugState':
      self.events.add(EventName.joystickDebug)
      self.startup_event = None

    if self._params_thread_started:
      loading = self.chestnut_loading
      big_active = self.chestnut_active
    else:
      loading = self.params.get_bool("ChestnutLoading")
      big_active = self.params.get("ChestnutActive")

    if self.big_model_loading and not loading:
      now = time.monotonic()
      self.big_model_ready_t = now
      self._big_model_settle_end = now + 5.
      self._big_model_settling_timer_active = True
      self.events_sp.add(EventNameSP.bigModelReady)
    self.big_model_loading = loading
    if self.big_model_loading:
      self.events.add(EventName.bigModelLoading)

    rf_ds = recv_frame['deviceState']
    if rf_ds != self._device_state_rf:
      self._device_state_rf = rf_ds
      ds = sm['deviceState']
      self._ds_chestnut_present = ds.chestnutPresent
      self._ds_overheat = ds.thermalStatus >= ThermalStatus.overheated
      self._ds_out_of_space = (not SIMULATION) and ds.freeSpacePercent < 7
      self._ds_low_memory = (not SIMULATION) and ds.memoryUsagePercent > 90
      self._ds_fan_desired_high = ds.fanSpeedPercentDesired > 50

    chestnut_present = self._ds_chestnut_present
    model_unavailable = big_active is True and sm.seen['modelV2'] and not sm.alive['modelV2']
    big_failed = big_active is False or model_unavailable or (self.big_model_active and not chestnut_present)
    if big_failed and not self.big_model_failed:
      self.events.add(EventName.bigModelFailed)
      now = time.monotonic()
      self.big_model_ready_t = now
      self._big_model_settle_end = now + 5.
      self._big_model_settling_timer_active = True
    self.big_model_failed = big_failed

    # soft disable if the big model fails
    if big_active:
      self.big_model_active = True
    if not self.enabled and not model_unavailable:
      self.big_model_active = False

    if recv_frame['lateralManeuverPlan'] > 0:
      self.events.add(EventName.lateralManeuver)
      self.startup_event = None
    elif recv_frame['alertDebug'] > 0:
      self.events.add(EventName.longitudinalManeuver)
      self.startup_event = None

    # Add startup event
    if self.startup_event is not None:
      self.events.add(self.startup_event)
      self.startup_event = None

    # Don't add any more events if not initialized
    if not self.initialized:
      self.events.add(EventName.selfdriveInitializing)
      return

    # Check for user bookmark press
    if sm.updated['userBookmark']:
      prime_type = self.params.get("PrimeType")
      paired = prime_type is not None and int(prime_type) >= 0
      self.events.add(EventName.userBookmark if paired else EventName.userBookmarkNotPaired)

    # Don't add any more events while in dashcam mode
    if self._passive:
      return

    if button_events is None:
      button_events = CS.buttonEvents
    has_buttons = len(button_events) > 0

    # Block resume if cruise never previously enabled
    if not self._pcm_cruise and has_buttons and CS.vCruise > 250:
      for be in button_events:
        if be.type in _RESUME_BUTTONS:
          self.events.add(EventName.resumeBlocked)
          break

    # Handle DM
    if not self._not_car:
      rf_dm = recv_frame['driverMonitoringState']
      if rf_dm != self._dm_rf:
        self._dm_rf = rf_dm
        dm = sm['driverMonitoringState']
        lockout = dm.lockout
        if lockout and not self.dm_lockout_set:
          self.params.put_bool("DriverTooDistracted", True)
          self.dm_lockout_set = True
        elif not lockout and self.dm_lockout_set:
          self.params.remove("DriverTooDistracted")
          self.dm_lockout_set = False
        self._dm_too_distracted = lockout or dm.alwaysOnLockout
        alert_level = dm.alertLevel
        self._dm_sleep_warning = bool(dm.visionPolicyState.alwaysOnSleep.warning and alert_level == AlertLevel.none)
        if alert_level == AlertLevel.one:
          self._dm_alert_event = EventName.driverDistracted1 if dm.activePolicy == MonitoringPolicy.vision else EventName.driverUnresponsive1
        elif alert_level == AlertLevel.two:
          self._dm_alert_event = EventName.driverDistracted2 if dm.activePolicy == MonitoringPolicy.vision else EventName.driverUnresponsive2
        elif alert_level == AlertLevel.three:
          self._dm_alert_event = EventName.driverDistracted3 if dm.activePolicy == MonitoringPolicy.vision else EventName.driverUnresponsive3
        else:
          self._dm_alert_event = None
        if not self.dm_uncertain_alerted and dm.visionPolicyState.uncertainOffroadAlertPercent >= 100:
          set_offroad_alert("Offroad_DriverMonitoringUncertain", True)
          self.dm_uncertain_alerted = True

      if self._dm_too_distracted:
        self.events.add(EventName.tooDistracted)
      if sm.updated['driverMonitoringState'] and self._dm_sleep_warning:
        self.events.add(EventName.sleepWarning)
      if self._dm_alert_event is not None:
        self.events.add(self._dm_alert_event)

      rf_lp_sp = recv_frame['longitudinalPlanSP']
      if rf_lp_sp != self._lp_sp_rf:
        self._lp_sp_rf = rf_lp_sp
        lp_events = sm['longitudinalPlanSP'].events
        self._lp_sp_events = tuple(e.name.raw for e in lp_events) if len(lp_events) else ()
      if self._lp_sp_events:
        self.events_sp.add_many(self._lp_sp_events)

    cc = sm['carControl']
    can_valid = CS.canValid

    # Add car events, ignore if CAN isn't valid
    if can_valid:
      if self._car_events_inplace:
        self.car_events.update(CS, self.CS_prev, cc, events=self.events)
      else:
        car_events = self.car_events.update(CS, self.CS_prev, cc)
        if car_events.events:
          self.events.add_many(car_events.events)

      if self._car_events_sp_inplace:
        self.car_events_sp.update(CS, self.events, events_sp=self.events_sp)
      else:
        car_events_sp = self.car_events_sp.update(CS, self.events)
        if car_events_sp.events:
          self.events_sp.add_many(car_events_sp.events)

      if self._not_car:
        # wait for everything to init first
        if frame > _NOT_CAR_INIT_FRAMES and self.initialized:
          # body always wants to enable
          self.events.add(EventName.pcmEnable)

      # Disable on rising edge of accelerator or brake. Also disable on brake when speed > 0
      if (self.disengage_on_accelerator and CS.gasPressed and not self.CS_prev.gasPressed) or \
        (CS.brakePressed and (not self.CS_prev.brakePressed or not CS.standstill)) or \
        (CS.regenBraking and (not self.CS_prev.regenBraking or not CS.standstill)):
        self.events.add(EventName.pedalPressed)

      # Audible alert when stock cruise was already on at startup, since openpilot will cancel it
      if not self.startup_cruise_checked:
        self.startup_cruise_checked = True
        if (CS.cruiseState if cruise_state is None else cruise_state).enabled and not self.events.contains(ET.ENABLE) and not REPLAY:
          self.events.add(EventName.startupCruiseCanceled)

    # Create events for temperature, disk space, and memory (cached at 2 Hz from deviceState)
    if self._ds_overheat:
      self.events.add(EventName.overheat)
    if self._ds_out_of_space:
      self.events.add(EventName.outOfSpace)
    if self._ds_low_memory:
      self.events.add(EventName.lowMemory)

    # Alert if fan isn't spinning for 15 seconds (peripheralState & deviceState are 2 Hz)
    rf_ps = recv_frame['peripheralState']
    if rf_ps != self._peripheral_state_rf:
      self._peripheral_state_rf = rf_ps
      ps = sm['peripheralState']
      self._ps_panda_known = ps.pandaType != PandaType.unknown
      self._ps_fan_low_rpm = ps.fanSpeedRpm < 500
    if self._ps_panda_known:
      if self._ps_fan_low_rpm and self._ds_fan_desired_high:
        # allow enough time for the fan controller in the panda to recover from stalls
        if (frame - self.last_functional_fan_frame) > _FAN_STALL_FRAMES:
          self.events.add(EventName.fanMalfunction)
      else:
        self.last_functional_fan_frame = frame

    # Handle calibration status (4 Hz)
    rf_cal = recv_frame['extrinsicsCalibration']
    if rf_cal != self._cal_rf:
      self._cal_rf = rf_cal
      self._cal_status = sm['extrinsicsCalibration'].calStatus
    cal_status = self._cal_status
    if cal_status != CalStatus.calibrated:
      if cal_status == CalStatus.uncalibrated:
        self.events.add(EventName.calibrationIncomplete)
      elif cal_status == CalStatus.recalibrating:
        if not self.recalibrating_seen:
          set_offroad_alert("Offroad_Recalibration", True)
        self.recalibrating_seen = True
        self.events.add(EventName.calibrationRecalibrating)
      else:
        self.events.add(EventName.calibrationInvalid)

    # Lane departure warning (20 Hz)
    if self.is_ldw_enabled and sm.valid['driverAssistance']:
      rf_da = recv_frame['driverAssistance']
      if rf_da != self._da_rf:
        self._da_rf = rf_da
        da = sm['driverAssistance']
        self._da_ldw = bool(da.leftLaneDeparture or da.rightLaneDeparture)
      if self._da_ldw:
        self.events.add(EventName.ldw)

    # ******************************************************************************************
    #  NOTE: To fork maintainers.
    #  Disabling or nerfing safety features will get you and your users banned from our servers.
    #  We recommend that you do not change these numbers from the defaults.
    if sm.updated['extrinsicsCalibration']:
      self.pose_calibrator.feed_extrinsics_calibration(sm['extrinsicsCalibration'])
      R = self.pose_calibrator.calib_from_device
      self._calib_r0 = (float(R[0, 0]), float(R[0, 1]), float(R[0, 2]))
      self._calib_r2 = (float(R[2, 0]), float(R[2, 1]), float(R[2, 2]))

    if sm.updated['deviceMotion']:
      dmotion = sm['deviceMotion']
      self._dmotion_rf = recv_frame['deviceMotion']
      self._dmotion_posenet_ok = dmotion.posenetOK
      self._dmotion_inputs_ok = dmotion.inputsOK
      if not self._not_car:
        acc = dmotion.accelerationDevice
        ang = dmotion.angularVelocityDevice
        r00, r01, r02 = self._calib_r0
        r20, r21, r22 = self._calib_r2
        self._calibrated_accel_x = r00 * acc.x + r01 * acc.y + r02 * acc.z
        self._calibrated_yaw_rate = r20 * ang.x + r21 * ang.y + r22 * ang.z
        self._has_calibrated_pose = True
    elif recv_frame['deviceMotion'] != self._dmotion_rf:
      self._dmotion_rf = recv_frame['deviceMotion']
      dmotion = sm['deviceMotion']
      self._dmotion_posenet_ok = dmotion.posenetOK
      self._dmotion_inputs_ok = dmotion.inputsOK

    rf_vp = recv_frame['vehicleParameters']
    if rf_vp != self._vp_rf:
      self._vp_rf = rf_vp
      vp = sm['vehicleParameters']
      self._vp_valid = vp.valid
      self._vp_roll_sin_g = math.sin(vp.roll) * ACCELERATION_DUE_TO_GRAVITY

    steering_pressed = CS.steeringPressed
    v_ego = CS.vEgo

    if self._has_calibrated_pose and not self._not_car:
      excessive_actuation = self.excessive_actuation_check.update_calibrated(
        cc, CS, self._calibrated_accel_x, self._calibrated_yaw_rate, self._vp_roll_sin_g,
        vp_valid=self._vp_valid, controls_curvature=controlstate.curvature,
        steering_pressed=steering_pressed, v_ego=v_ego,
      )
      if not self.excessive_actuation and excessive_actuation is not None:
        set_offroad_alert("Offroad_ExcessiveActuation", True, extra_text=str(excessive_actuation))
        self.excessive_actuation = True

    if self.excessive_actuation:
      self.events.add(EventName.excessiveActuation)
    # ******************************************************************************************

    # Refresh modelV2 & modelDataV2SP caches (20 Hz)
    rf_mv2 = recv_frame['modelV2']
    if rf_mv2 != self._model_rf:
      self._model_rf = rf_mv2
      mv2 = sm['modelV2']
      meta = mv2.meta
      self._model_lc_state = meta.laneChangeState
      self._model_lc_dir = meta.laneChangeDirection
      self._model_hard_brake_predicted = meta.hardBrakePredicted
      self._model_desired_curvature = mv2.action.desiredCurvature
      self._model_frame_drop_high = mv2.frameDropPerc > 1

    rf_mdsp = recv_frame['modelDataV2SP']
    if rf_mdsp != self._mdv2sp_rf:
      self._mdv2sp_rf = rf_mdsp
      mdv2sp = sm['modelDataV2SP']
      self._mdv2sp_left_edge_block = mdv2sp.leftLaneChangeEdgeBlock
      self._mdv2sp_right_edge_block = mdv2sp.rightLaneChangeEdgeBlock
      ltd = mdv2sp.laneTurnDirection
      if ltd == TurnDirection.turnLeft:
        self._mdv2sp_turn_event = EventNameSP.laneTurnLeft
      elif ltd == TurnDirection.turnRight:
        self._mdv2sp_turn_event = EventNameSP.laneTurnRight
      else:
        self._mdv2sp_turn_event = None

    # Handle lane change
    lc_state = self._model_lc_state
    if lc_state == LaneChangeState.preLaneChange:
      direction = self._model_lc_dir

      if (CS.leftBlindspot and direction == LaneChangeDirection.left) or \
         (CS.rightBlindspot and direction == LaneChangeDirection.right):
        self.events.add(EventName.laneChangeBlocked)

      elif (self._mdv2sp_left_edge_block and direction == LaneChangeDirection.left) or \
           (self._mdv2sp_right_edge_block and direction == LaneChangeDirection.right):
        self.events_sp.add(EventNameSP.laneChangeRoadEdge)

      else:
        if direction == LaneChangeDirection.left:
          self.events.add(EventName.preLaneChangeLeft)
        else:
          self.events.add(EventName.preLaneChangeRight)
    elif lc_state in _LANE_CHANGE_ACTIVE_STATES:
      self.events.add(EventName.laneChange)

    # Handle lane turn
    if self._mdv2sp_turn_event is not None:
      self.events_sp.add(self._mdv2sp_turn_event)

    # Panda safety & fault checks (10 Hz message, 100 Hz counters/timers)
    self._refresh_panda_states()
    if self._panda_count:
      if self.mismatch_counter >= 200:
        n_cm = self._panda_count
      elif frame > _PANDA_SAFETY_MISMATCH_FRAMES:
        n_cm = self._panda_mismatch_or_rx_count
      else:
        n_cm = self._panda_rx_invalid_count
      for _ in range(n_cm):
        self.events.add(EventName.controlsMismatch)
      for _ in range(self._panda_relay_malfunction_count):
        self.events.add(EventName.relayMalfunction)

    # Handle HW and system malfunctions
    # Order is very intentional here. Be careful when modifying this.
    # All events here should at least have NO_ENTRY and SOFT_DISABLE.
    num_events = len(self.events)

    if self.big_model_active and big_failed:
      self.events.add(EventName.bigModelFailed)

    ms_rf = recv_frame['managerState']
    if ms_rf:
      if ms_rf != self._manager_rf:
        self._manager_rf = ms_rf
        not_running = {p.name for p in sm['managerState'].processes if not p.running and p.shouldBeRunning}
        if not_running:
          if not_running != self.not_running_prev:
            cloudlog.event("process_not_running", not_running=not_running, error=True)
          self.not_running_prev = not_running
          self._manager_has_unignored_not_running = bool(not_running - self.ignored_processes)
        else:
          self._manager_has_unignored_not_running = False
    if ms_rf and self._manager_has_unignored_not_running:
      self.events.add(EventName.processNotRunning)
    else:
      if not SIMULATION and not self.rk.lagging:
        if not sm.all_alive(self.camera_packets):
          self.events.add(EventName.cameraMalfunction)
        elif not sm.all_freq_ok(self.camera_packets):
          self.events.add(EventName.cameraFrameRate)
    if not REPLAY and self.rk.lagging:
      self.events.add(EventName.selfdrivedLagging)
    if self._op_long:
      rf_radar = recv_frame['radarState']
      if rf_radar != self._radar_rf:
        self._radar_rf = rf_radar
        errs = sm['radarState'].radarErrors
        if errs.canError:
          self._radar_error_event = EventName.canError
        elif errs.radarUnavailableTemporary:
          self._radar_error_event = EventName.radarTempUnavailable
        else:
          self._radar_error_event = None
          for f in self._radar_other_error_fields:
            if getattr(errs, f):
              self._radar_error_event = EventName.radarFault
              break
      if self._radar_error_event is not None:
        self.events.add(self._radar_error_event)
    if CS.canTimeout:
      self.events.add(EventName.canBusMissing)
    elif not can_valid:
      self.events.add(EventName.canError)

    # generic catch-all. ideally, a more specific event should be added above instead
    if len(self.events) == num_events:
      no_system_errors = True
    else:
      has_disable_events = self.events.contains(ET.NO_ENTRY) and (self.events.contains(ET.SOFT_DISABLE) or self.events.contains(ET.IMMEDIATE_DISABLE))
      no_system_errors = not has_disable_events
    if self.big_model_loading:
      big_model_settling = True
    elif self._big_model_settling_timer_active:
      if time.monotonic() < self._big_model_settle_end:
        big_model_settling = True
      else:
        self._big_model_settling_timer_active = False
        big_model_settling = False
    else:
      big_model_settling = False
    if no_system_errors and not big_model_settling and not sm.all_checks():  # the load holds modelV2 and friends back on purpose
      if not sm.all_alive():
        self.events.add(EventName.commIssue)
      elif not sm.all_freq_ok():
        self.events.add(EventName.commIssueAvgFreq)
      else:
        self.events.add(EventName.commIssue)

      logs = {
        'invalid': [s for s, valid in sm.valid.items() if not valid],
        'not_alive': [s for s, alive in sm.alive.items() if not alive],
        'not_freq_ok': [s for s, freq_ok in sm.freq_ok.items() if not freq_ok],
      }
      if logs != self.logged_comm_issue:
        cloudlog.event("commIssue", error=True, **logs)
        self.logged_comm_issue = logs
    else:
      self.logged_comm_issue = None

    if not self._not_car and not big_model_settling:  # localization has nothing to work with during the load
      # the defaults of a message that was never received are not a localizer failure
      if sm.seen['deviceMotion']:
        if not self._dmotion_posenet_ok:
          self.events.add(EventName.posenetInvalid)
        if not self._dmotion_inputs_ok:
          self.events.add(EventName.locationdTemporaryError)
      if (sm.seen['vehicleParameters'] and not self._vp_valid and cal_status == CalStatus.calibrated and
          not TESTING_CLOSET and (not SIMULATION or REPLAY)):
        self.events.add(EventName.paramsdTemporaryError)

    # conservative HW alert. if the data or frequency are off, locationd will throw an error
    sensor_cutoff = frame - _SENSOR_INVALID_FRAMES
    for s in self.sensor_packets:
      if recv_frame[s] < sensor_cutoff:
        self.events.add(EventName.sensorDataInvalid)
        break

    if not REPLAY:
      # Check for mismatch between openpilot and car's PCM
      if (not self.enabled or not self._pcm_cruise) and (CS.cruiseState if cruise_state is None else cruise_state).enabled:
        self.cruise_mismatch_counter += 1
        if self.cruise_mismatch_counter > _CRUISE_MISMATCH_FRAMES:
          self.events.add(EventName.cruiseMismatch)
      else:
        self.cruise_mismatch_counter = 0

    # Send a "steering required alert" if saturation count has reached the limit
    if steering_pressed:
      self.last_steering_pressed_frame = frame
    if not self._not_car and (frame - self.last_steering_pressed_frame) >= _STEER_PRESSED_RECENT_FRAMES:
      lac = getattr(lcs, lcs_which)
      if lac.active and lac.saturated:
        clipped_speed = max(v_ego, 0.3)
        v2 = clipped_speed * clipped_speed
        desired_lateral_accel = self._model_desired_curvature * v2
        if abs(desired_lateral_accel) > 1.0:
          actual_lateral_accel = controlstate.curvature * v2
          if abs(desired_lateral_accel) / abs(1e-3 + actual_lateral_accel) > 1.2:
            self.events.add(EventName.steerSaturated)

    # Check for FCW (longitudinalPlan & modelV2 cached at 20 Hz)
    rf_lp = recv_frame['longitudinalPlan']
    if rf_lp != self._lp_rf:
      self._lp_rf = rf_lp
      self._lp_fcw = sm['longitudinalPlan'].fcw
    if not self._not_car:
      if (self._lp_fcw and self.enabled) or (
        self._model_hard_brake_predicted and not CS.brakePressed and
        not (self.enabled and not self._op_long and CS.aEgo < -1.25)
      ):
        self.events.add(EventName.fcw)

    # GPS checks
    gps_rf = recv_frame[self.gps_location_service]
    gps_ok = gps_rf > 0 and (frame - gps_rf) < _GPS_TIMEOUT_FRAMES
    if gps_ok:
      self.distance_traveled = 0
    elif self._dmotion_inputs_ok and self.distance_traveled > 1500:
      self.events.add(EventName.noGps)
    self.distance_traveled += abs(v_ego) * DT_CTRL

    # TODO: fix simulator
    if not SIMULATION or REPLAY:
      if self._model_frame_drop_high and not big_model_settling:
        self.events.add(EventName.modeldLagging)

    # mute canBusMissing event if in Park, as it sometimes may trigger a false alarm with MADS in Paused state
    if self.mads.enabled and self.events.has(EventName.canBusMissing) and CS.gearShifter == GearShifter.park:
      self.events.remove(EventName.canBusMissing)

    # Decrement personality on distance button press
    if self._op_long and has_buttons:
      for be in button_events:
        if not be.pressed and be.type == ButtonType.gapAdjustCruise:
          self.personality = (self.personality - 1) % 3
          self.params.put('LongitudinalPersonality', self.personality)
          self.events.add(EventName.personalityChanged)
          break

    if self._icbm_enabled:
      self.icbm.run(CS, cc, sm['longitudinalPlanSP'], self.is_metric)

  def data_sample(self):
    _car_state = messaging.recv_one(self.car_state_sock)
    CS = _car_state.carState if _car_state else self.CS_prev

    self.sm.update(0)

    if not self.initialized:
      all_valid = CS.canValid and self.sm.all_checks()
      timed_out = self.sm.frame * DT_CTRL > 6.
      if all_valid or timed_out or (SIMULATION and not REPLAY):
        available_streams = VisionIpcClient.available_streams("camerad", block=False)
        if VisionStreamType.VISION_STREAM_NARROW_ROAD not in available_streams:
          self.sm.ignore_alive.append('narrowRoadCameraState')
          self.sm.ignore_valid.append('narrowRoadCameraState')
        if VisionStreamType.VISION_STREAM_WIDE_ROAD not in available_streams:
          self.sm.ignore_alive.append('wideRoadCameraState')
          self.sm.ignore_valid.append('wideRoadCameraState')

        if REPLAY and any(ps.controlsAllowed for ps in self.sm['pandaStates']):
          self.state_machine.state = State.enabled

        self.initialized = True
        cloudlog.event(
          "selfdrived.initialized",
          dt=self.sm.frame*DT_CTRL,
          timeout=timed_out,
          canValid=CS.canValid,
          invalid=[s for s, valid in self.sm.valid.items() if not valid],
          not_alive=[s for s, alive in self.sm.alive.items() if not alive],
          not_freq_ok=[s for s, freq_ok in self.sm.freq_ok.items() if not freq_ok],
          error=True,
        )

    # When the panda and selfdrived do not agree on controls_allowed
    # we want to disengage openpilot. However the status from the panda goes through
    # another socket other than the CAN messages and one can arrive earlier than the other.
    # Therefore we allow a mismatch for two samples, then we trigger the disengagement.
    if not self.enabled:
      self.mismatch_counter = 0
    else:
      # All pandas not in silent mode must have controlsAllowed when openpilot is enabled
      self._refresh_panda_states()
      if self._panda_controls_disallowed:
        self.mismatch_counter += 1

    return CS

  def update_alerts(self, CS):
    c = self.state_machine.current_alert_types
    clear_warning = ET.WARNING not in c
    clear_no_entry = self.enabled or (ET.NO_ENTRY not in c and (ET.ENABLE in c or ET.USER_DISABLE in c))
    if clear_warning:
      clear_event_types = _CLEAR_BOTH if clear_no_entry else _CLEAR_WARNING
    else:
      clear_event_types = _CLEAR_NO_ENTRY if clear_no_entry else _CLEAR_NONE

    has_events = bool(self.events.events)
    has_events_sp = bool(self.events_sp.events)
    frame = self.sm.frame
    if has_events or has_events_sp:
      pers = LONGITUDINAL_PERSONALITY_MAP[self.personality]
      callback_args = [self.CP, CS, self.sm, self.is_metric,
                       self.state_machine.soft_disable_timer, pers]
      if has_events:
        alerts = self.events.create_alerts(c, callback_args)
        if alerts:
          self.AM.add_many(frame, alerts)
      if has_events_sp:
        alerts_sp = self.events_sp.create_alerts(c, callback_args)
        if alerts_sp:
          self.AM.add_many(frame, alerts_sp)

    self.AM.process_alerts(frame, clear_event_types)

  def publish_selfdriveState(self, CS):
    # selfdriveState
    alert = self.AM.current_alert
    alert_texts = (alert.alert_text_1, alert.alert_text_2, alert.alert_type)
    engageable = not self.events.contains(ET.NO_ENTRY)
    scalars = (
      self.enabled,
      self.active,
      self.state_machine.state,
      engageable,
      self.personality,
      alert.alert_size,
      alert.alert_status,
      alert.audible_alert,
      alert.visual_alert,
    )

    if alert_texts != self._ss_alert_texts or self._ss_msg is None:
      ss_msg = messaging.new_message('selfdriveState')
      ss_msg.valid = True
      ss = ss_msg.selfdriveState
      ss.enabled, ss.active, ss.state, ss.engageable, ss.personality, \
        ss.alertSize, ss.alertStatus, ss.alertSound, ss.alertHudVisual = scalars
      ss.alertText1, ss.alertText2, ss.alertType = alert_texts
      self._ss_msg = ss_msg
      self._ss_struct = ss
      self._ss_alert_texts = alert_texts
      self._ss_scalars = scalars
    else:
      ss_msg = self._ss_msg
      ss_msg.logMonoTime = time.monotonic_ns()
      if scalars != self._ss_scalars:
        ss = self._ss_struct
        ss.enabled, ss.active, ss.state, ss.engageable, ss.personality, \
          ss.alertSize, ss.alertStatus, ss.alertSound, ss.alertHudVisual = scalars
        self._ss_scalars = scalars

    self.pm.send('selfdriveState', ss_msg.to_bytes())
    if hasattr(ss_msg, 'clear_write_flag'):
      ss_msg.clear_write_flag()

    frame = self.sm.frame
    on_interval = (frame % _ONROAD_EVENTS_INTERVAL) == 0

    # onroadEvents - logged every second or on change
    events_names = self.events.names
    events_changed = events_names != self.events_prev
    if on_interval or events_changed:
      ce_send = messaging.new_message('onroadEvents', len(events_names))
      ce_send.valid = True
      if events_names:
        self.events.fill_msg(ce_send.onroadEvents)
      self.pm.send('onroadEvents', ce_send)
      if events_changed:
        self.events_prev = events_names.copy()

    # selfdriveStateSP
    mads_obj = self.mads
    icbm_obj = self.icbm
    bst = self.button_state_tracker
    sp_state = (
      mads_obj.state_machine.state,
      mads_obj.enabled,
      mads_obj.active,
      mads_obj.enabled_toggle,
      icbm_obj.state,
      icbm_obj.cruise_button,
      icbm_obj.v_target,
      bst.pressed,
      bst.release_toggle,
    )
    if self._ss_sp_msg is None:
      ss_sp_msg = messaging.new_message('selfdriveStateSP')
      ss_sp_msg.valid = True
      ss_sp = ss_sp_msg.selfdriveStateSP
      mads_msg = ss_sp.mads
      icbm_msg = ss_sp.intelligentCruiseButtonManagement
      mads_msg.state, mads_msg.enabled, mads_msg.active, mads_msg.available, \
        icbm_msg.state, icbm_msg.sendButton, icbm_msg.vTarget, \
        ss_sp.buttonsPressed, ss_sp.buttonsReleaseToggle = sp_state
      self._ss_sp_msg = ss_sp_msg
      self._ss_sp_struct = ss_sp
      self._ss_sp_mads = mads_msg
      self._ss_sp_icbm = icbm_msg
      self._ss_sp_state = sp_state
    else:
      ss_sp_msg = self._ss_sp_msg
      ss_sp_msg.logMonoTime = time.monotonic_ns()
      if sp_state != self._ss_sp_state:
        mads_msg = self._ss_sp_mads
        icbm_msg = self._ss_sp_icbm
        ss_sp = self._ss_sp_struct
        mads_msg.state, mads_msg.enabled, mads_msg.active, mads_msg.available, \
          icbm_msg.state, icbm_msg.sendButton, icbm_msg.vTarget, \
          ss_sp.buttonsPressed, ss_sp.buttonsReleaseToggle = sp_state
        self._ss_sp_state = sp_state

    self.pm.send('selfdriveStateSP', ss_sp_msg.to_bytes())
    if hasattr(ss_sp_msg, 'clear_write_flag'):
      ss_sp_msg.clear_write_flag()

    # onroadEventsSP - logged every second or on change
    events_sp_names = self.events_sp.names
    events_sp_changed = events_sp_names != self.events_sp_prev
    if on_interval or events_sp_changed:
      ce_send_sp = messaging.new_message('onroadEventsSP')
      ce_send_sp.valid = True
      n_sp = len(events_sp_names)
      sp_list = ce_send_sp.onroadEventsSP.init('events', n_sp)
      if n_sp:
        self.events_sp.fill_msg(sp_list)
      self.pm.send('onroadEventsSP', ce_send_sp)
      if events_sp_changed:
        self.events_sp_prev = events_sp_names.copy()

  def step(self):
    CS = self.data_sample()
    button_events = CS.buttonEvents
    cruise_state = CS.cruiseState if not self._not_car else None
    self.update_events(CS, button_events=button_events, cruise_state=cruise_state)
    if not self._passive and self.initialized:
      self.enabled, self.active = self.state_machine.update(self.events)
    if not self._not_car:
      self.mads.update(CS, button_events=button_events, cruise_available=cruise_state.available if self.mads.enabled_toggle else None)
    self.update_alerts(CS)

    self.button_state_tracker.update(CS, button_events=button_events)
    self.publish_selfdriveState(CS)

    self.CS_prev = CS

  # file reads can block for 100+ ms when the disk is busy, so keep them off the 100 Hz loop
  def params_thread(self, evt):
    while not evt.is_set():
      self.chestnut_loading = self.params.get_bool("ChestnutLoading")
      self.chestnut_active = self.params.get("ChestnutActive")
      self.is_metric = self.params.get_bool("IsMetric")
      self.is_ldw_enabled = self.params.get_bool("IsLdwEnabled")
      self.disengage_on_accelerator = self.params.get_bool("DisengageOnAccelerator")
      personality = self.params.get("LongitudinalPersonality", return_default=True)
      if personality != self._personality_param:
        self.personality = self._personality_param = personality

      self.mads.read_params()
      evt.wait(0.1)

  def run(self):
    e = threading.Event()
    t = threading.Thread(target=self.params_thread, args=(e, ))
    self._params_thread_started = True
    try:
      t.start()
      while True:
        self.step()
        self.rk.monitor_time()
    finally:
      self._params_thread_started = False
      e.set()
      t.join()


def main():
  config_realtime_process(4, Priority.CTRL_HIGH)
  s = SelfdriveD()
  s.run()

if __name__ == "__main__":
  main()
