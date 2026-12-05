from openpilot.cereal import log
from opendbc.car.structs import car
from opendbc.car import DT_CTRL, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.interfaces import MAX_CTRL_SPEED
from opendbc.car.toyota.values import ToyotaFlags

from openpilot.selfdrive.selfdrived.events import Events

ButtonType = structs.CarState.ButtonEvent.Type
GearShifter = structs.CarState.GearShifter
EventName = log.OnroadEvent.EventName
NetworkLocation = structs.CarParams.NetworkLocation


_STEER_UNPRESSED_THRESH = int(1.5 / DT_CTRL)
_BRAND_SPECIFIC_EVENTS = frozenset(('chrysler', 'honda', 'toyota', 'gm', 'volkswagen'))


class CarEvents:
  def __init__(self, CP: structs.CarParams):
    self.CP = CP

    self._brand = CP.brand
    self._is_body_or_mock = self._brand in ('body', 'mock')
    self._has_brand_events = self._brand in _BRAND_SPECIFIC_EVENTS
    self._drivable_gears = frozenset(interfaces[CP.carFingerprint].DRIVABLE_GEARS) if not self._is_body_or_mock else frozenset()
    self._pcm_cruise = bool(CP.pcmCruise)
    self._openpilot_long = bool(CP.openpilotLongitudinalControl)
    self._min_enable_speed = float(CP.minEnableSpeed)
    self._min_steer_speed = float(CP.minSteerSpeed)
    self._pcm_enable = self._pcm_cruise and self._brand != 'honda'
    self._allow_button_cancel = (self._brand != 'hyundai') or (not self._pcm_cruise)
    self._toyota_hybrid = bool(CP.flags & ToyotaFlags.HYBRID.value)
    self._gm_fwd_camera = CP.networkLocation == NetworkLocation.fwdCamera

    self.steering_unpressed = 0
    self.low_speed_alert = False
    self.no_steer_warning = False
    self.silent_steer_warning = True

  def update(self, CS: car.CarState, CS_prev: car.CarState, CC: car.CarControl, events: Events | None = None):
    if self._is_body_or_mock:
      return Events() if events is None else events

    events = self.create_common_events(CS, CS_prev, events=events)

    if not self._has_brand_events:
      return events

    brand = self._brand
    if brand == 'chrysler':
      # Low speed steer alert hysteresis logic
      v_ego = CS.vEgo
      if self._min_steer_speed > 0. and v_ego < (self._min_steer_speed + 0.5):
        self.low_speed_alert = True
      elif v_ego > (self._min_steer_speed + 1.):
        self.low_speed_alert = False
      if self.low_speed_alert:
        events.add(EventName.belowSteerSpeed)

    elif brand == 'honda':
      v_ego = CS.vEgo
      if self._pcm_cruise and v_ego < self._min_enable_speed:
        events.add(EventName.belowEngageSpeed)

      if self._pcm_cruise:
        cs_enabled = CS.cruiseState.enabled
        # we engage when pcm is active (rising edge)
        if cs_enabled and not CS_prev.cruiseState.enabled:
          events.add(EventName.pcmEnable)
        elif not cs_enabled and (not self._openpilot_long or CC.actuators.accel >= 0.):
          # it can happen that car cruise disables while comma system is enabled: need to
          # keep braking if needed or if the speed is very low
          if v_ego < self._min_enable_speed + 2.:
            # non loud alert if cruise disables below 25mph as expected (+ a little margin)
            events.add(EventName.speedTooLow)
          else:
            events.add(EventName.cruiseDisabled)
      if self._min_enable_speed > 0 and v_ego < 0.001:
        events.add(EventName.manualRestart)

      if CS.brakeHoldActive and CS.blockPcmEnable:  # set by Nidec Hybrid which cannot resume from brakehold
        events.add(EventName.belowEngageSpeed)

    elif brand == 'toyota':
      # TODO: when we check for unexpected disengagement, check gear not S1, S2, S3
      if self._openpilot_long:
        # Only can leave standstill when planner wants to move
        if CS.cruiseState.standstill and not CS.brakePressed and (self._toyota_hybrid or CC.cruiseControl.resume):
          events.add(EventName.resumeRequired)
        v_ego = CS.vEgo
        if v_ego < self._min_enable_speed:
          events.add(EventName.belowEngageSpeed)
          if CC.actuators.accel > 0.3:
            # some margin on the actuator to not false trigger cancellation while stopping
            events.add(EventName.speedTooLow)
          if v_ego < 0.001:
            # while in standstill, send a user alert
            events.add(EventName.manualRestart)

    elif brand == 'gm':
      # Enabling at a standstill with brake is allowed
      # TODO: verify 17 Volt can enable for the first time at a stop and allow for all GMs
      if CS.vEgo < self._min_enable_speed and not (self._gm_fwd_camera and CS.standstill and CS.brakePressed):
        events.add(EventName.belowEngageSpeed)
      if CS.cruiseState.standstill:
        events.add(EventName.resumeRequired)

    elif brand == 'volkswagen':
      if self._openpilot_long:
        v_ego = CS.vEgo
        if v_ego < self._min_enable_speed + 0.5:
          events.add(EventName.belowEngageSpeed)
        if v_ego < self._min_enable_speed and CC.enabled:
          events.add(EventName.speedTooLow)

      # TODO: this needs to be implemented generically in carState struct
      # if CC.eps_timer_soft_disable_alert:
      #   events.add(EventName.steerTimeLimit)

    return events

  def create_common_events(self, CS: structs.CarState, CS_prev: car.CarState, events: Events | None = None):
    if events is None:
      events = Events()

    add_event = events.add

    if CS.doorOpen:
      add_event(EventName.doorOpen)
    if CS.seatbeltUnlatched:
      add_event(EventName.seatbeltNotLatched)

    gear = CS.gearShifter
    if gear != GearShifter.drive and gear not in self._drivable_gears:
      add_event(EventName.wrongGear)
    if gear == GearShifter.reverse:
      add_event(EventName.reverseGear)

    cruise_state = CS.cruiseState
    if not cruise_state.available:
      add_event(EventName.wrongCarMode)
    if CS.espDisabled:
      add_event(EventName.espDisabled)
    if CS.espActive:
      add_event(EventName.espActive)
    if CS.stockFcw:
      add_event(EventName.stockFcw)
    if CS.stockAeb:
      add_event(EventName.stockAeb)
    if CS.stockLkas:
      add_event(EventName.stockLkas)
    if CS.vEgo > MAX_CTRL_SPEED:
      add_event(EventName.speedTooHigh)
    if cruise_state.nonAdaptive:
      add_event(EventName.wrongCruiseMode)
    if self._openpilot_long and CS.brakeHoldActive:
      add_event(EventName.brakeHold)
    if CS.parkingBrake:
      add_event(EventName.parkBrake)
    if CS.accFaulted:
      add_event(EventName.accFaulted)
    if CS.carNotReady:
      add_event(EventName.carNotReady)

    steering_pressed = CS.steeringPressed
    if steering_pressed:
      add_event(EventName.steerOverride)
    if CS.steeringDisengage and not CS_prev.steeringDisengage:
      add_event(EventName.steerDisengage)
    if CS.brakePressed and CS.standstill:
      add_event(EventName.preEnableStandstill)
    if CS.gasPressed:
      add_event(EventName.gasPressedOverride)
    if CS.vehicleSensorsInvalid:
      add_event(EventName.vehicleSensorsInvalid)
    if CS.invalidLkasSetting:
      add_event(EventName.invalidLkasSetting)
    if CS.lowSpeedAlert:
      add_event(EventName.belowSteerSpeed)
    if CS.buttonEnable:
      add_event(EventName.buttonEnable)

    # Handle cancel button presses
    if self._allow_button_cancel:
      button_events = CS.buttonEvents
      if len(button_events) > 0:
        for b in button_events:
          # Disable on rising and falling edge of cancel for both stock and OP long
          # TODO: only check the cancel button with openpilot longitudinal on all brands to match panda safety
          if b.type == ButtonType.cancel:
            add_event(EventName.buttonCancel)

    # Handle permanent and temporary steering faults
    self.steering_unpressed = 0 if steering_pressed else self.steering_unpressed + 1
    if CS.steerFaultTemporary:
      if steering_pressed and (self.no_steer_warning or not CS_prev.steerFaultTemporary):
        self.no_steer_warning = True
      else:
        self.no_steer_warning = False

        # if the user overrode recently, show a less harsh alert
        if self.silent_steer_warning or self.steering_unpressed < _STEER_UNPRESSED_THRESH or CS.standstill:
          self.silent_steer_warning = True
          add_event(EventName.steerTempUnavailableSilent)
        else:
          add_event(EventName.steerTempUnavailable)
    else:
      self.no_steer_warning = False
      self.silent_steer_warning = False
    if CS.steerFaultPermanent:
      add_event(EventName.steerUnavailable)

    # we engage when pcm is active (rising edge)
    # enabling can optionally be blocked by the car interface
    if self._pcm_enable:
      cs_enabled = cruise_state.enabled
      if cs_enabled:
        if not CS_prev.cruiseState.enabled and not CS.blockPcmEnable:
          add_event(EventName.pcmEnable)
      else:
        add_event(EventName.pcmDisable)

    return events
