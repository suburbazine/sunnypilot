from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL

ACCEL_BOOST_MAX = 0.2
ACCEL_BOOST_RATE = 0.025
ACCEL_BOOST_PER_OVERRIDE = 0.05
ACCEL_BOOST_MIN_SPEED = 10 * CV.MPH_TO_MS
_ACCEL_BOOST_MAX_SPEED = 2 * ACCEL_BOOST_MIN_SPEED
_INV_SPEED_RANGE = 1.0 / ACCEL_BOOST_MIN_SPEED


class AccelBoost:
  def __init__(self):
    self.total_boost = 0.0
    self.boost_this_override = 0.0
    self.boost_eligible = False

  def update(self, sm, output_a_target_e2e, output_a_target_mpc, a_cruise):
    enabled = sm['selfdriveState'].enabled
    CS = sm['carState']
    gas_pressed = CS.gasPressed
    v_ego = CS.vEgo

    if v_ego <= ACCEL_BOOST_MIN_SPEED:
      speed_scale = 0.0
    elif v_ego >= _ACCEL_BOOST_MAX_SPEED:
      speed_scale = 1.0
    else:
      speed_scale = (v_ego - ACCEL_BOOST_MIN_SPEED) * _INV_SPEED_RANGE

    if output_a_target_e2e > 5.0 or output_a_target_e2e <= -1.0:
      accel_scale = 0.0
    elif output_a_target_e2e >= -0.5:
      accel_scale = 1.0
    elif output_a_target_e2e == output_a_target_e2e:
      accel_scale = (output_a_target_e2e + 1.0) * 2.0
    else:
      accel_scale = float('nan')

    boost_scale = speed_scale * accel_scale
    min_limit = output_a_target_mpc if output_a_target_mpc < a_cruise else a_cruise
    model_limited = output_a_target_e2e + self.total_boost * boost_scale < min_limit - 0.1

    if not enabled or not gas_pressed:
      self.boost_this_override = 0.0
      # Latch eligibility before the override changes the lead plan.
      self.boost_eligible = enabled and model_limited

    if not enabled:
      self.total_boost = 0.0
    elif gas_pressed and self.boost_eligible:
      increase = min(ACCEL_BOOST_RATE * DT_MDL * speed_scale,
                     ACCEL_BOOST_PER_OVERRIDE - self.boost_this_override, ACCEL_BOOST_MAX - self.total_boost)
      self.total_boost += increase
      self.boost_this_override += increase

    return output_a_target_e2e + self.total_boost * boost_scale
