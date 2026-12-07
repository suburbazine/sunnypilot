from collections.abc import Sequence

from openpilot.common.fast_math import InterpTable, clip

Gain = int | float | tuple[Sequence[float], Sequence[float]] | list[list[float]]


def _compile_gain(gain: Gain) -> tuple[tuple[Sequence[float], Sequence[float]] | list[list[float]], InterpTable, bool, float]:
  if isinstance(gain, (int, float)):
    val = float(gain)
    raw = ([0], [gain])
    return raw, InterpTable((0.0,), (val,)), True, val
  table = InterpTable(gain[0], gain[1])
  is_const = len(gain[0]) == 1
  const_val = float(gain[1][0]) if is_const else 0.0
  return gain, table, is_const, const_val


class PIDController:
  __slots__ = (
    "_k_p_raw", "_k_i_raw", "_k_d_raw",
    "_kp_table", "_ki_table", "_kd_table",
    "_kp_const", "_ki_const", "_kd_const",
    "_kp_val", "_ki_val", "_kd_val",
    "pos_limit", "neg_limit",
    "i_dt", "speed",
    "p", "i", "d", "f", "control",
  )

  def __init__(self, k_p: Gain, k_i: Gain, k_d: Gain = 0., pos_limit=1e308, neg_limit=-1e308, rate=100):
    self.set_gains(k_p, k_i, k_d)

    self.set_limits(pos_limit, neg_limit)

    self.i_dt = 1.0 / rate
    self.speed = 0.0

    self.reset()

  def set_gains(self, k_p: Gain, k_i: Gain, k_d: Gain = 0.) -> None:
    self._k_p_raw, self._kp_table, self._kp_const, self._kp_val = _compile_gain(k_p)
    self._k_i_raw, self._ki_table, self._ki_const, self._ki_val = _compile_gain(k_i)
    self._k_d_raw, self._kd_table, self._kd_const, self._kd_val = _compile_gain(k_d)

  @property
  def _k_p(self):
    return self._k_p_raw

  @_k_p.setter
  def _k_p(self, gain: Gain) -> None:
    self._k_p_raw, self._kp_table, self._kp_const, self._kp_val = _compile_gain(gain)

  @property
  def _k_i(self):
    return self._k_i_raw

  @_k_i.setter
  def _k_i(self, gain: Gain) -> None:
    self._k_i_raw, self._ki_table, self._ki_const, self._ki_val = _compile_gain(gain)

  @property
  def _k_d(self):
    return self._k_d_raw

  @_k_d.setter
  def _k_d(self, gain: Gain) -> None:
    self._k_d_raw, self._kd_table, self._kd_const, self._kd_val = _compile_gain(gain)

  @property
  def k_p(self):
    return self._kp_val if self._kp_const else self._kp_table(self.speed)

  @property
  def k_i(self):
    return self._ki_val if self._ki_const else self._ki_table(self.speed)

  @property
  def k_d(self):
    return self._kd_val if self._kd_const else self._kd_table(self.speed)

  def reset(self):
    self.p = 0.0
    self.i = 0.0
    self.d = 0.0
    self.f = 0.0
    self.control = 0

  def set_limits(self, pos_limit, neg_limit):
    self.pos_limit = pos_limit
    self.neg_limit = neg_limit

  def update(self, error, error_rate=0.0, speed=0.0, feedforward=0., freeze_integrator=False):
    self.speed = speed
    kp = self._kp_val if self._kp_const else self._kp_table(speed)
    kd = self._kd_val if self._kd_const else self._kd_table(speed)
    p = kp * float(error)
    d = kd * error_rate
    self.p = p
    self.d = d
    self.f = feedforward

    if not freeze_integrator:
      ki = self._ki_val if self._ki_const else self._ki_table(speed)
      prev_i = self.i
      i = prev_i + ki * self.i_dt * error

      # Don't allow windup if already clipping
      test_control = p + i + d + feedforward
      pos_limit = self.pos_limit
      neg_limit = self.neg_limit
      i_upperbound = prev_i if test_control > pos_limit else pos_limit
      i_lowerbound = prev_i if test_control < neg_limit else neg_limit
      self.i = clip(i, i_lowerbound, i_upperbound)

    control = p + self.i + d + feedforward
    self.control = clip(control, self.neg_limit, self.pos_limit)
    return self.control
