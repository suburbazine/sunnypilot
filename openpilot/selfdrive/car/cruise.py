import math

from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.sunnypilot.selfdrive.car.cruise_ext import VCruiseHelperSP

try:
  from openpilot.common.fast_math import clip as _clip
except ImportError:
  def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


# WARNING: this value was determined based on the model's training distribution,
#          model predictions above this speed can be unpredictable
# V_CRUISE's are in kph
V_CRUISE_MIN = 8
V_CRUISE_MAX = 145
V_CRUISE_UNSET = 255
V_CRUISE_INITIAL = 40
IMPERIAL_INCREMENT = round(CV.MPH_TO_KPH, 1)  # round here to avoid rounding errors incrementing set speed

ButtonEvent = car.CarState.ButtonEvent
ButtonType = car.CarState.ButtonEvent.Type
CRUISE_LONG_PRESS = 50
CRUISE_NEAREST_FUNC = {
  ButtonType.accelCruise: math.ceil,
  ButtonType.decelCruise: math.floor,
}
CRUISE_INTERVAL_SIGN = {
  ButtonType.accelCruise: +1,
  ButtonType.decelCruise: -1,
}
_ENABLE_RESUME_BUTTONS = (ButtonType.accelCruise, ButtonType.resumeCruise)
_GAS_SET_BUTTONS = (ButtonType.decelCruise, ButtonType.setCruise)
_DECEL_CRUISE = ButtonType.decelCruise
_ACCEL_CRUISE = ButtonType.accelCruise


class VCruiseHelper(VCruiseHelperSP):
  def __init__(self, CP, CP_SP):
    VCruiseHelperSP.__init__(self, CP, CP_SP)
    self.CP = CP
    self._pcm_cruise = bool(CP.pcmCruise)
    self._non_pcm_or_sp = (not self._pcm_cruise) or (not self._pcm_cruise_speed)
    self.v_cruise_kph = V_CRUISE_UNSET
    self.v_cruise_cluster_kph = V_CRUISE_UNSET
    self.v_cruise_kph_last = 0
    self.button_timers = {_DECEL_CRUISE: 0, _ACCEL_CRUISE: 0}
    self.button_change_states = {btn: {"standstill": False, "enabled": False} for btn in self.button_timers}

  @property
  def v_cruise_initialized(self):
    return self.v_cruise_kph != V_CRUISE_UNSET

  def update_v_cruise(self, CS, enabled, is_metric):
    self.v_cruise_kph_last = self.v_cruise_kph

    self.get_minimum_set_speed(is_metric)

    button_events = CS.buttonEvents if self._non_pcm_or_sp else None
    _enabled = self.update_enabled_state(CS, enabled, button_events=button_events)

    cruise_state = CS.cruiseState
    if cruise_state.available:
      if not self._pcm_cruise or (not self._pcm_cruise_speed and _enabled):
        # if stock cruise is completely disabled, then we can use our own set speed logic
        self._update_v_cruise_non_pcm(CS, _enabled, is_metric, button_events=button_events, cruise_state=cruise_state)
        self.update_speed_limit_assist_v_cruise_non_pcm()
        self.v_cruise_cluster_kph = self.v_cruise_kph
      else:
        cs_speed = cruise_state.speed
        if cs_speed == 0:
          self.v_cruise_kph = V_CRUISE_UNSET
          self.v_cruise_cluster_kph = V_CRUISE_UNSET
        elif cs_speed == -1:
          self.v_cruise_kph = -1
          self.v_cruise_cluster_kph = -1
        else:
          self.v_cruise_kph = cs_speed * CV.MS_TO_KPH
          self.v_cruise_cluster_kph = cruise_state.speedCluster * CV.MS_TO_KPH
    else:
      self.v_cruise_kph = V_CRUISE_UNSET
      self.v_cruise_cluster_kph = V_CRUISE_UNSET

    if self._non_pcm_or_sp:
      self.update_button_timers(CS, enabled, button_events=button_events, cruise_state=cruise_state)

  def _update_v_cruise_non_pcm(self, CS, enabled, is_metric, button_events=None, cruise_state=None):
    # handle button presses. TODO: this should be in state_control, but a decelCruise press
    # would have the effect of both enabling and changing speed is checked after the state transition
    if not enabled:
      return

    if button_events is None:
      button_events = CS.buttonEvents
    has_events = len(button_events) > 0
    button_timers = self.button_timers
    t_decel = button_timers[_DECEL_CRUISE]
    t_accel = button_timers[_ACCEL_CRUISE]
    if not has_events and t_decel == 0 and t_accel == 0:
      return

    long_press = False
    button_type = None

    v_cruise_delta = 1. if is_metric else IMPERIAL_INCREMENT

    if has_events:
      for b in button_events:
        b_raw = b.type.raw
        if b_raw in button_timers and not b.pressed:
          if button_timers[b_raw] > CRUISE_LONG_PRESS:
            return  # end long press
          button_type = b_raw
          break

    if button_type is None:
      if t_decel and t_decel % CRUISE_LONG_PRESS == 0:
        button_type = _DECEL_CRUISE
        long_press = True
      elif t_accel and t_accel % CRUISE_LONG_PRESS == 0:
        button_type = _ACCEL_CRUISE
        long_press = True

    if button_type is None:
      return

    # Don't adjust speed when pressing resume to exit standstill
    btn_state = self.button_change_states[button_type]
    if cruise_state is None:
      cruise_state = CS.cruiseState
    cruise_standstill = btn_state["standstill"] or cruise_state.standstill
    if button_type == _ACCEL_CRUISE and cruise_standstill:
      return

    # Don't adjust speed if we've enabled since the button was depressed (some ports enable on rising edge)
    if not btn_state["enabled"]:
      return

    # Speed Limit Assist for Non PCM long cars.
    # True: Disallow set speed changes when user confirmed the target set speed during preActive state
    # False: Allow set speed changes as SLA is not requesting user confirmation
    if self.update_speed_limit_assist_pre_active_confirmed(button_type):
      return

    long_press, v_cruise_delta = VCruiseHelperSP.update_v_cruise_delta(self, long_press, v_cruise_delta)
    if long_press and self.v_cruise_kph % v_cruise_delta != 0:  # partial interval
      self.v_cruise_kph = CRUISE_NEAREST_FUNC[button_type](self.v_cruise_kph / v_cruise_delta) * v_cruise_delta
    else:
      self.v_cruise_kph += v_cruise_delta * CRUISE_INTERVAL_SIGN[button_type]

    # If set is pressed while overriding, clip cruise speed to minimum of vEgo
    if CS.gasPressed and button_type in _GAS_SET_BUTTONS:
      self.v_cruise_kph = max(self.v_cruise_kph, CS.vEgo * CV.MS_TO_KPH)

    self.v_cruise_kph = float(_clip(round(self.v_cruise_kph, 1), self.v_cruise_min, V_CRUISE_MAX))

  def update_button_timers(self, CS, enabled, button_events=None, cruise_state=None):
    button_timers = self.button_timers
    t_decel = button_timers[_DECEL_CRUISE]
    if t_decel > 0:
      button_timers[_DECEL_CRUISE] = t_decel + 1
    t_accel = button_timers[_ACCEL_CRUISE]
    if t_accel > 0:
      button_timers[_ACCEL_CRUISE] = t_accel + 1

    if button_events is None:
      button_events = CS.buttonEvents
    if len(button_events) > 0:
      if cruise_state is None:
        cruise_state = CS.cruiseState
      standstill = cruise_state.standstill
      for b in button_events:
        b_raw = b.type.raw
        if b_raw in button_timers:
          # Start/end timer and store current state on change of button pressed
          button_timers[b_raw] = 1 if b.pressed else 0
          self.button_change_states[b_raw] = {"standstill": standstill, "enabled": enabled}

  def initialize_v_cruise(self, CS, initial_speed: int) -> None:
    # initializing is handled by the PCM
    if self._pcm_cruise:
      return

    if self.v_cruise_initialized and any(b.type in _ENABLE_RESUME_BUTTONS for b in CS.buttonEvents):
      self.v_cruise_kph = self.v_cruise_kph_last
    else:
      self.v_cruise_kph = int(round(_clip(max(CS.vEgo * CV.MS_TO_KPH, initial_speed), V_CRUISE_INITIAL, V_CRUISE_MAX)))

    self.v_cruise_cluster_kph = self.v_cruise_kph
