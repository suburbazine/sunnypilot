"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from bisect import bisect_right
import math
import numpy as np

from openpilot.cereal import log

from openpilot.common.pid import PIDController
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, _fast_interp
from openpilot.selfdrive.modeld.constants import ModelConstants

LAT_PLAN_MIN_IDX = 5
LATERAL_LAG_MOD = 0.0  # seconds, modifies how far in the future we look ahead for the lateral plan

KP = 1.0
KI = 0.3

_T_IDXS = tuple(ModelConstants.T_IDXS)
_T_IDXS_LEN = len(_T_IDXS)
_T_DIFFS = tuple(_T_IDXS[i + 1] - _T_IDXS[i] for i in range(_T_IDXS_LEN - 1))
_T_DIFFS_LEN = len(_T_DIFFS)


def get_predicted_lateral_jerk(lat_accels, t_diffs):
  # compute finite difference between subsequent model_v2.acceleration.y values
  return [(lat_accels[i + 1] - lat_accels[i]) / t_diffs[i] for i in range(len(t_diffs))]


def sign(x):
  return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)


def get_lookahead_value(future_vals, current_val):
  if len(future_vals) == 0:
    return current_val

  if current_val > 0.0:
    min_val = current_val
    for v in future_vals:
      if v <= 0.0:
        return 0.0
      if v < min_val:
        min_val = v
    return min_val
  elif current_val < 0.0:
    max_val = current_val
    for v in future_vals:
      if v >= 0.0:
        return 0.0
      if v > max_val:
        max_val = v
    return max_val
  else:
    return 0.0


def _get_lookahead_value_range(vals, start: int, stop: int, current_val: float) -> float:
  if stop <= start:
    return current_val
  if stop > len(vals):
    stop = len(vals)
    if stop <= start:
      return current_val

  if current_val > 0.0:
    min_val = current_val
    for i in range(start, stop):
      v = vals[i]
      if v <= 0.0:
        return 0.0
      if v < min_val:
        min_val = v
    return min_val
  elif current_val < 0.0:
    max_val = current_val
    for i in range(start, stop):
      v = vals[i]
      if v >= 0.0:
        return 0.0
      if v > max_val:
        max_val = v
    return max_val
  else:
    return 0.0


class LatControlTorqueExtBase:
  def __init__(self, lac_torque, CP, CP_SP, CI):
    self.model_v2 = None
    self.model_valid = False
    self.lac_torque = lac_torque

    self._cached_model_v2 = None
    self._cached_accel_y = None
    self._cached_pred_lat_jerk = None
    self._cached_orient_x = None
    self._cached_orient_y = None

    self.actual_lateral_jerk: float = 0.0
    self.lateral_jerk_setpoint: float = 0.0
    self.lateral_jerk_measurement: float = 0.0
    self.lookahead_lateral_jerk: float = 0.0

    self.torque_from_lateral_accel_in_torque_space = CI.torque_from_lateral_accel_in_torque_space()
    self.torque_params = lac_torque.torque_params

    self._ff = 0.0
    self._pid = PIDController(KP, KI, pos_limit=lac_torque.steer_max, neg_limit=-lac_torque.steer_max, rate=1 / lac_torque.dt)
    self._pid_log = log.ControlsState.LateralTorqueState.new_message()
    self._setpoint = 0.0
    self._measurement = 0.0
    self._roll_compensation = 0.0
    self._lateral_accel_deadzone = 0.0
    self._desired_lateral_accel = 0.0
    self._actual_lateral_accel = 0.0
    self._desired_curvature = 0.0
    self._actual_curvature = 0.0
    self._gravity_adjusted_lateral_accel = 0.0
    self._steer_limited_by_safety = False
    self._output_torque = 0.0

    # twilsonco's Lateral Neural Network Feedforward
    # Instantaneous lateral jerk changes very rapidly, making it not useful on its own,
    # however, we can "look ahead" to the future planned lateral jerk in order to gauge
    # whether the current desired lateral jerk will persist into the future, i.e.
    # whether it's "deliberate" or not. This allows us to simply ignore short-lived jerk.
    # Note that LAT_PLAN_MIN_IDX is defined above and is used in order to prevent
    # using a "future" value that is actually planned to occur before the "current" desired
    # value, which is offset by the steerActuatorDelay.
    # TODO-SP: Reevaluate lookahead v values that determines how low a desired lateral jerk signal needs to
    #          persist in order to be used.
    self.friction_look_ahead_v = [1.4, 2.0]  # how many seconds in the future to look ahead in [0, ~2.1] in 0.1 increments
    self.friction_look_ahead_bp = [9.0, 30.0]  # corresponding speeds in m/s in [0, ~40] in 1.0 increments

    # Scaling the lateral acceleration "friction response" could be helpful for some.
    # Increase for a stronger response, decrease for a weaker response.
    self.lat_jerk_friction_factor = 0.4
    self.lat_accel_friction_factor = 0.7  # in [0, 3], in 0.05 increments. 3 is arbitrary safety limit

    # precompute time differences between ModelConstants.T_IDXS
    self.t_diffs = np.diff(ModelConstants.T_IDXS)
    self.desired_lat_jerk_time = CP.steerActuatorDelay + LATERAL_LAG_MOD

  def update_model_v2(self, model_v2):
    self.model_v2 = model_v2
    self._cached_model_v2 = model_v2
    self._cached_accel_y = None
    self._cached_pred_lat_jerk = None
    self._cached_orient_x = None
    self._cached_orient_y = None
    self.model_valid = model_v2 is not None and len(model_v2.orientation.x) >= CONTROL_N

  def _get_model_accel_y(self):
    if self._cached_accel_y is None or self._cached_model_v2 is not self.model_v2:
      self._cached_model_v2 = self.model_v2
      self._cached_accel_y = tuple(self.model_v2.acceleration.y)
      self._cached_pred_lat_jerk = None
      self._cached_orient_x = None
      self._cached_orient_y = None
    return self._cached_accel_y

  def _get_predicted_lateral_jerk(self, accel_y):
    pred = self._cached_pred_lat_jerk
    if pred is None:
      pred = [(accel_y[i + 1] - accel_y[i]) / _T_DIFFS[i] for i in range(_T_DIFFS_LEN)]
      self._cached_pred_lat_jerk = pred
    return pred

  def update_lateral_lag(self, lag):
    self.desired_lat_jerk_time = (lag if lag > 0.01 else 0.01) + LATERAL_LAG_MOD

  def update_friction_input(self, val_1, val_2):
    _error = val_1 - val_2
    _value = self.lat_accel_friction_factor * _error + self.lat_jerk_friction_factor * self.lookahead_lateral_jerk

    return _value

  def update_calculations(self, CS, VM, desired_lateral_accel):
    self.actual_lateral_jerk = 0.0
    self.lateral_jerk_setpoint = 0.0
    self.lateral_jerk_measurement = 0.0
    self.lookahead_lateral_jerk = 0.0

    v_ego = CS.vEgo
    actual_curvature_rate = -VM.calc_curvature(math.radians(CS.steeringRateDeg), v_ego, 0.0)
    self.actual_lateral_jerk = actual_curvature_rate * (v_ego * v_ego)

    if self.model_valid and self.model_v2 is not None:
      # prepare "look-ahead" desired lateral jerk
      lookahead = _fast_interp(v_ego, self.friction_look_ahead_bp, self.friction_look_ahead_v)
      idx = bisect_right(_T_IDXS, lookahead)
      friction_upper_idx = idx if idx < _T_IDXS_LEN else 16
      accel_y = self._get_model_accel_y()
      predicted_lateral_jerk = self._get_predicted_lateral_jerk(accel_y)
      desired_lateral_jerk = (_fast_interp(self.desired_lat_jerk_time, _T_IDXS, accel_y) - desired_lateral_accel) / self.desired_lat_jerk_time
      self.lookahead_lateral_jerk = _get_lookahead_value_range(predicted_lateral_jerk, LAT_PLAN_MIN_IDX, friction_upper_idx, desired_lateral_jerk)
      if self.lookahead_lateral_jerk == 0.0:
        self.actual_lateral_jerk = 0.0
        self.lat_accel_friction_factor = 1.0
      self.lateral_jerk_setpoint = self.lat_jerk_friction_factor * self.lookahead_lateral_jerk
      self.lateral_jerk_measurement = self.lat_jerk_friction_factor * self.actual_lateral_jerk

  def update_output_torque(self, CS):
    v_ego = CS.vEgo
    freeze_integrator = self._steer_limited_by_safety or CS.steeringPressed or v_ego < 5
    self._output_torque = self._pid.update(self._pid_log.error,
                                           feedforward=self._ff,
                                           speed=v_ego,
                                           freeze_integrator=freeze_integrator)
