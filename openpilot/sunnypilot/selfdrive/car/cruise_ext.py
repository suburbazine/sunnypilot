"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.cereal import custom
from opendbc.car.structs import car
from opendbc.car import structs
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.car.intelligent_cruise_button_management.helpers import get_minimum_set_speed
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_assist import ACTIVE_STATES as SLA_ACTIVE_STATES
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.helpers import compare_cluster_target

try:
  from openpilot.common.fast_math import clip as _clip
except ImportError:
  def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)

ButtonType = car.CarState.ButtonEvent.Type
SpeedLimitAssistState = custom.LongitudinalPlanSP.SpeedLimit.AssistState

CRUISE_BUTTON_TIMER = {ButtonType.decelCruise: 0, ButtonType.accelCruise: 0,
                       ButtonType.setCruise: 0, ButtonType.resumeCruise: 0,
                       ButtonType.cancel: 0, ButtonType.mainCruise: 0}

V_CRUISE_MIN = 8
V_CRUISE_MAX = 145
V_CRUISE_UNSET = 255


def update_manual_button_timers(CS: car.CarState, button_timers: dict[car.CarState.ButtonEvent.Type, int],
                                button_events=None) -> bool:
  if button_events is None:
    button_events = CS.buttonEvents

  any_active = False
  # increment timer for buttons still pressed
  for k, timer in button_timers.items():
    if timer > 0:
      button_timers[k] = timer + 1
      any_active = True

  if len(button_events) > 0:
    for b in button_events:
      b_raw = b.type.raw
      if b_raw in button_timers:
        # Start/end timer and store current state on change of button pressed
        button_timers[b_raw] = 1 if b.pressed else 0
    any_active = any(v > 0 for v in button_timers.values())

  return any_active


class VCruiseHelperSP:
  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP) -> None:
    self.CP = CP
    self.CP_SP = CP_SP
    self._pcm_cruise_speed = bool(CP_SP.pcmCruiseSpeed)
    self.v_cruise_kph = V_CRUISE_UNSET
    self.v_cruise_cluster_kph = V_CRUISE_UNSET
    self.params = Params()
    self.v_cruise_min = 0
    self.enabled_prev = False

    self.custom_acc_enabled = self.params.get_bool("CustomAccIncrementsEnabled")
    self.short_increment = self.params.get("CustomAccShortPressIncrement", return_default=True)
    self.long_increment = self.params.get("CustomAccLongPressIncrement", return_default=True)

    self.enable_button_timers = CRUISE_BUTTON_TIMER.copy()
    self._enable_buttons_active = False

    # Speed Limit Assist
    self.sla_state = SpeedLimitAssistState.disabled
    self.prev_sla_state = SpeedLimitAssistState.disabled
    self.has_speed_limit = False
    self.speed_limit_final_last = 0.
    self.speed_limit_final_last_kph = 0.
    self.prev_speed_limit_final_last_kph = 0.
    self.req_plus = False
    self.req_minus = False

    self._prev_lp_sp = None
    self._prev_lp_sp_immutable = False
    self._prev_sla_v_cluster = None
    self._prev_sla_target = None
    self._prev_sla_is_metric = None

  def read_custom_set_speed_params(self) -> None:
    enabled = self.params.get_bool("CustomAccIncrementsEnabled")
    self.custom_acc_enabled = enabled
    if enabled:
      self.short_increment = self.params.get("CustomAccShortPressIncrement", return_default=True)
      self.long_increment = self.params.get("CustomAccLongPressIncrement", return_default=True)

  def update_v_cruise_delta(self, long_press: bool, v_cruise_delta: float) -> tuple[bool, float]:
    if not self.custom_acc_enabled:
      v_cruise_delta = v_cruise_delta * (5 if long_press else 1)
      return long_press, v_cruise_delta

    # Apply user-specified multipliers to the base increment
    inc_raw = self.long_increment if long_press else self.short_increment
    actual_increment = 1 if inc_raw < 1 else (10 if inc_raw > 10 else inc_raw)
    round_to_nearest = actual_increment in (5, 10)
    v_cruise_delta = v_cruise_delta * actual_increment

    return round_to_nearest, v_cruise_delta

  def get_minimum_set_speed(self, is_metric: bool) -> None:
    if self._pcm_cruise_speed:
      self.v_cruise_min = V_CRUISE_MIN
      return

    self.v_cruise_min = get_minimum_set_speed(is_metric)

  def update_enabled_state(self, CS: car.CarState, enabled: bool, button_events=None) -> bool:
    # special enabled state for non pcmCruiseSpeed, unchanged for non pcmCruise
    if not self._pcm_cruise_speed:
      if button_events is None:
        button_events = CS.buttonEvents
      if self._enable_buttons_active or len(button_events) > 0:
        self._enable_buttons_active = update_manual_button_timers(CS, self.enable_button_timers, button_events=button_events)
      button_pressed = self._enable_buttons_active

      if enabled and not self.enabled_prev:
        self.enabled_prev = not button_pressed
        enabled = False
      elif not enabled:
        self.enabled_prev = enabled

      return enabled and self.enabled_prev

    return enabled

  def update_speed_limit_assist(self, is_metric, LP_SP: custom.LongitudinalPlanSP) -> None:
    # longitudinalPlanSP publishes at 20 Hz; skip capnp traversals on unchanged immutable reader ticks
    if not (LP_SP is self._prev_lp_sp and self._prev_lp_sp_immutable):
      self._prev_lp_sp = LP_SP
      self._prev_lp_sp_immutable = type(LP_SP).__name__ == '_DynamicStructReader'
      speed_limit = LP_SP.speedLimit
      resolver = speed_limit.resolver
      self.has_speed_limit = resolver.speedLimitValid or resolver.speedLimitLastValid
      speed_limit_final_last = resolver.speedLimitFinalLast
      self.speed_limit_final_last = speed_limit_final_last
      self.speed_limit_final_last_kph = speed_limit_final_last * CV.MS_TO_KPH
      self.sla_state = speed_limit.assist.state

    v_cluster = self.v_cruise_cluster_kph
    target = self.speed_limit_final_last
    if v_cluster != self._prev_sla_v_cluster or target != self._prev_sla_target or is_metric != self._prev_sla_is_metric:
      self._prev_sla_v_cluster = v_cluster
      self._prev_sla_target = target
      self._prev_sla_is_metric = is_metric
      self.req_plus, self.req_minus = compare_cluster_target(v_cluster * CV.KPH_TO_MS, target, is_metric)

  @property
  def update_speed_limit_final_last_changed(self) -> bool:
    return self.has_speed_limit and bool(self.speed_limit_final_last_kph != self.prev_speed_limit_final_last_kph)

  def update_speed_limit_assist_pre_active_confirmed(self, button_type: car.CarState.ButtonEvent.Type) -> bool:
    if self.sla_state == SpeedLimitAssistState.preActive or self.prev_sla_state == SpeedLimitAssistState.preActive:
      if button_type == ButtonType.decelCruise and self.req_minus:
        return True
      if button_type == ButtonType.accelCruise and self.req_plus:
        return True

    return False

  def update_speed_limit_assist_v_cruise_non_pcm(self) -> None:
    sla_state = self.sla_state
    if sla_state in SLA_ACTIVE_STATES and (
      self.prev_sla_state not in SLA_ACTIVE_STATES
      or (self.has_speed_limit and self.speed_limit_final_last_kph != self.prev_speed_limit_final_last_kph)
    ):
      self.v_cruise_kph = float(_clip(round(self.speed_limit_final_last_kph, 1), self.v_cruise_min, V_CRUISE_MAX))

    self.prev_sla_state = sla_state
    self.prev_speed_limit_final_last_kph = self.speed_limit_final_last_kph
