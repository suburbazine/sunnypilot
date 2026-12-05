"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from openpilot.cereal import log, custom

from opendbc.car import structs
from opendbc.car.hyundai.values import HyundaiFlags
from openpilot.sunnypilot.mads.helpers import MadsSteeringModeOnBrake, read_steering_mode_param, MADS_NO_ACC_MAIN_BUTTON
from openpilot.sunnypilot.mads.state import StateMachine, GEARS_ALLOW_PAUSED_SILENT

State = custom.ModularAssistiveDrivingSystem.ModularAssistiveDrivingSystemState
ButtonType = structs.CarState.ButtonEvent.Type
EventName = log.OnroadEvent.EventName
EventNameSP = custom.OnroadEventSP.EventName
GearShifter = structs.CarState.GearShifter
SafetyModel = structs.CarParams.SafetyModel

SET_SPEED_BUTTONS = frozenset((ButtonType.accelCruise, ButtonType.resumeCruise, ButtonType.decelCruise, ButtonType.setCruise))
IGNORED_SAFETY_MODES = frozenset((SafetyModel.silent, SafetyModel.noOutput))
_MADS_ENABLED_REMOVE_EVENTS = frozenset((
  EventName.preEnableStandstill,
  EventName.belowEngageSpeed,
  EventName.speedTooLow,
  EventName.cruiseDisabled,
  EventName.manualRestart,
  EventName.espActive,
))
_MADS_FINAL_REMOVE_EVENTS = frozenset((
  EventName.pcmDisable,
  EventName.buttonCancel,
  EventName.pedalPressed,
  EventName.wrongCruiseMode,
))


class ModularAssistiveDrivingSystem:
  def __init__(self, selfdrive):
    self.CP = selfdrive.CP
    self.CP_SP = selfdrive.CP_SP
    self.params = selfdrive.params

    self.enabled = False
    self.active = False
    self.available = False
    self.lateral_mismatch_counter = 0
    self.allow_always = False
    self.no_main_cruise = False
    self.selfdrive = selfdrive
    self.selfdrive.enabled_prev = False
    self.state_machine = StateMachine(self)
    self.events = self.selfdrive.events
    self.events_sp = self.selfdrive.events_sp
    self.disengage_on_accelerator = self.params.get_bool("DisengageOnAccelerator")
    if self.CP.brand == "hyundai":
      if self.CP.flags & (HyundaiFlags.HAS_LDA_BUTTON | HyundaiFlags.CANFD):
        self.allow_always = True
    if self.CP.brand == "tesla":
      self.allow_always = True

    if self.CP.brand in MADS_NO_ACC_MAIN_BUTTON:
      self.no_main_cruise = True

    # read params on init
    self.enabled_toggle = self.params.get_bool("Mads")
    self.main_enabled_toggle = self.params.get_bool("MadsMainCruiseAllowed")
    self.steering_mode_on_brake = read_steering_mode_param(self.CP, self.CP_SP, self.params)
    self.unified_engagement_mode = self.params.get_bool("MadsUnifiedEngagementMode")

    self._passive = bool(self.CP.passive)
    self._sm_has_recv_frame = hasattr(selfdrive.sm, 'recv_frame')
    self._panda_states_rf = -1
    self._panda_lat_disallowed = False
    self._prev_cs_obj = None
    self._prev_cruise_available = False

  def read_params(self):
    self.main_enabled_toggle = self.params.get_bool("MadsMainCruiseAllowed")
    self.unified_engagement_mode = self.params.get_bool("MadsUnifiedEngagementMode")

  def pedal_pressed_non_gas_pressed(self, CS: structs.CarState) -> bool:
    # ignore `pedalPressed` events caused by gas presses
    if self.events.has(EventName.pedalPressed) and not (self.disengage_on_accelerator and CS.gasPressed and not self.selfdrive.CS_prev.gasPressed):
      return True

    return False

  def should_silent_lkas_enable(self, CS: structs.CarState) -> bool:
    if self.steering_mode_on_brake == MadsSteeringModeOnBrake.PAUSE and (CS.brakePressed or CS.regenBraking or self.pedal_pressed_non_gas_pressed(CS)):
      return False

    if self.events_sp.contains_in_list(GEARS_ALLOW_PAUSED_SILENT):
      return False

    return True

  def block_unified_engagement_mode(self) -> bool:
    # UEM disabled
    if not self.unified_engagement_mode:
      return True

    if self.enabled:
      return True

    if self.selfdrive.enabled and self.selfdrive.enabled_prev:
      return True

    return False

  def get_wrong_car_mode(self, alert_only: bool) -> None:
    if alert_only:
      if self.events.has(EventName.wrongCarMode):
        self.replace_event(EventName.wrongCarMode, EventNameSP.wrongCarModeAlertOnly)
    else:
      self.events.remove(EventName.wrongCarMode)

  def transition_paused_state(self):
    if self.state_machine.state != State.paused:
      self.events_sp.add(EventNameSP.silentLkasDisable)

  def replace_event(self, old_event: int, new_event: int):
    self.events.remove(old_event)
    self.events_sp.add(new_event)

  def data_sample(self):
    # When the safety and selfdrived do not agree on controls_allowed_lateral
    # we want to disengage sunnypilot. However the status from the panda goes through
    # another socket other than the CAN messages and one can arrive earlier than the other.
    # Therefore we allow a mismatch for two samples, then we trigger the disengagement.
    if not self.active or self.selfdrive.enabled:
      self.lateral_mismatch_counter = 0
      return

    sm = self.selfdrive.sm
    if self._sm_has_recv_frame:
      rf = sm.recv_frame['pandaStates']
      if rf != self._panda_states_rf:
        self._panda_states_rf = rf
        self._panda_lat_disallowed = any(
          not ps.controlsAllowedLateral for ps in sm['pandaStates']
          if ps.safetyModel not in IGNORED_SAFETY_MODES
        )
      if self._panda_lat_disallowed:
        self.lateral_mismatch_counter += 1
    elif any(not ps.controlsAllowedLateral for ps in sm['pandaStates']
             if ps.safetyModel not in IGNORED_SAFETY_MODES):
      self.lateral_mismatch_counter += 1

  def update_events(self, CS: structs.CarState, button_events=None, cruise_available: bool | None = None):
    events = self.events
    events_sp = self.events_sp
    events_list = events.events
    sd = self.selfdrive
    sd_enabled = sd.enabled

    if not sd_enabled and self.enabled:
      if events_list:
        has_door = EventName.doorOpen in events_list
        has_seatbelt = EventName.seatbeltNotLatched in events_list
        if (has_door or has_seatbelt) and CS.standstill:
          if has_door:
            self.replace_event(EventName.doorOpen, EventNameSP.silentDoorOpen)
            self.transition_paused_state()
          if has_seatbelt:
            self.replace_event(EventName.seatbeltNotLatched, EventNameSP.silentSeatbeltNotLatched)
            self.transition_paused_state()
        if EventName.wrongGear in events_list and (CS.vEgo < 2.5 or CS.gearShifter == GearShifter.reverse):
          self.replace_event(EventName.wrongGear, EventNameSP.silentWrongGear)
          self.transition_paused_state()
        if EventName.reverseGear in events_list:
          self.replace_event(EventName.reverseGear, EventNameSP.silentReverseGear)
          self.transition_paused_state()
        if EventName.brakeHold in events_list:
          self.replace_event(EventName.brakeHold, EventNameSP.silentBrakeHold)
          self.transition_paused_state()
        if EventName.parkBrake in events_list:
          self.replace_event(EventName.parkBrake, EventNameSP.silentParkBrake)
          self.transition_paused_state()

      if self.steering_mode_on_brake == MadsSteeringModeOnBrake.PAUSE:
        if CS.brakePressed or CS.regenBraking or (events_list and self.pedal_pressed_non_gas_pressed(CS)):
          self.transition_paused_state()

      if events_list:
        events.remove_from(_MADS_ENABLED_REMOVE_EVENTS)
        events_list = events.events

    if button_events is None:
      button_events = CS.buttonEvents
    has_buttons = len(button_events) > 0

    selfdrive_enable_events = bool(events_list) and (EventName.pcmEnable in events_list or EventName.buttonEnable in events_list)
    set_speed_btns_enable = False
    if has_buttons:
      for be in button_events:
        if be.type in SET_SPEED_BUTTONS:
          set_speed_btns_enable = True
          break

    # wrongCarMode alert only or actively block control
    if events_list:
      self.get_wrong_car_mode(selfdrive_enable_events or set_speed_btns_enable)

    if cruise_available is None:
      cruise_available = CS.cruiseState.available

    if selfdrive_enable_events:
      if self.pedal_pressed_non_gas_pressed(CS):
        events_sp.add(EventNameSP.pedalPressedAlertOnly)

      if self.block_unified_engagement_mode():
        events.remove(EventName.pcmEnable)
        events.remove(EventName.buttonEnable)
    else:
      if self.main_enabled_toggle and cruise_available:
        prev_ca = self._prev_cruise_available if sd.CS_prev is self._prev_cs_obj else sd.CS_prev.cruiseState.available
        if not prev_ca:
          events_sp.add(EventNameSP.lkasEnable)

    if has_buttons:
      for be in button_events:
        be_type = be.type
        if be_type == ButtonType.cancel:
          if not sd_enabled and sd.enabled_prev:
            events_sp.add(EventNameSP.manualLongitudinalRequired)
        if be_type == ButtonType.lkas and be.pressed and (cruise_available or self.allow_always):
          if self.enabled:
            if sd_enabled:
              events_sp.add(EventNameSP.manualSteeringRequired)
            else:
              events_sp.add(EventNameSP.lkasDisable)
          else:
            events_sp.add(EventNameSP.lkasEnable)

    if not cruise_available and not self.no_main_cruise:
      if events_list:
        events.remove(EventName.buttonEnable)
      prev_ca = self._prev_cruise_available if sd.CS_prev is self._prev_cs_obj else sd.CS_prev.cruiseState.available
      if prev_ca:
        events_sp.add(EventNameSP.lkasDisable)

    self._prev_cs_obj = CS
    self._prev_cruise_available = cruise_available

    if self.steering_mode_on_brake == MadsSteeringModeOnBrake.DISENGAGE:
      if events_list and self.pedal_pressed_non_gas_pressed(CS):
        if self.enabled:
          events_sp.add(EventNameSP.lkasDisable)
        else:
          # block lkasEnable if being sent, then send pedalPressedAlertOnly event
          if events_sp.contains(EventNameSP.lkasEnable):
            events_sp.remove(EventNameSP.lkasEnable)
            events_sp.add(EventNameSP.pedalPressedAlertOnly)

    if self.state_machine.state == State.paused and self.should_silent_lkas_enable(CS):
      events_sp.add(EventNameSP.silentLkasEnable)

    if self.lateral_mismatch_counter >= 200:
      events_sp.add(EventNameSP.controlsMismatchLateral)

    if events_list:
      events.remove_from(_MADS_FINAL_REMOVE_EVENTS)

  def update(self, CS: structs.CarState, button_events=None, cruise_available: bool | None = None):
    if not self.enabled_toggle:
      return

    self.data_sample()

    self.update_events(CS, button_events=button_events, cruise_available=cruise_available)

    if not self._passive and self.selfdrive.initialized:
      self.enabled, self.active = self.state_machine.update()

    # Copy of previous SelfdriveD states for MADS events handling
    self.selfdrive.enabled_prev = self.selfdrive.enabled
