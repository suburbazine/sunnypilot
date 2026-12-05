"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD

ACCEL_BOOST_MIN_SPEED = 1.0
ACCEL_BOOST_MAX = (0.4, 0.25, 0.1)  # aggressive, standard, relaxed, m/s^2
ACCEL_BOOST_BUILD, ACCEL_BOOST_RELEASE = 0.2, 1.0  # m/s^3
BRAKE_PROB = (0.1, 0.3)  # the model's brake press in 4 s: it wants to slow
GAS_PROB = (0.6, 0.8)  # predicts a human gas press at this hypothesis at about 23%
CURVE_LAT_ACCEL = (1.5, 2.5)
_PARAMS_UPDATE_FRAMES = int(PARAMS_UPDATE_PERIOD / DT_MDL)
_RELEASE_STEP = ACCEL_BOOST_RELEASE * DT_MDL
_BUILD_STEP = ACCEL_BOOST_BUILD * DT_MDL
_MAX_SPEED_SCALE_V = 2.0 * ACCEL_BOOST_MIN_SPEED


def get_boost_max(personality=log.LongitudinalPersonality.standard):
  if personality == log.LongitudinalPersonality.relaxed:
    return ACCEL_BOOST_MAX[2]
  elif personality == log.LongitudinalPersonality.standard:
    return ACCEL_BOOST_MAX[1]
  elif personality == log.LongitudinalPersonality.aggressive:
    return ACCEL_BOOST_MAX[0]
  else:
    raise NotImplementedError("Longitudinal personality not supported")


class AccelBoostSP:
  def __init__(self):
    self.params = Params()
    self.frame = -1
    self.enabled = False
    self.boost = 0.0
    self.total_boost = 0.0

  def update_params(self):
    self.frame += 1
    if self.frame % _PARAMS_UPDATE_FRAMES != 0:
      return False
    enabled = self.params.get_bool("AccelBoostSP")
    if enabled == self.enabled:
      return False
    self.enabled = enabled
    self.boost = self.total_boost = 0.0
    return True

  def update(self, sm, output_a_target_e2e, output_a_target_mpc, a_cruise):
    ss = sm['selfdriveState']
    if not ss.enabled:
      self.boost = self.total_boost = 0.0
      return output_a_target_e2e

    model = sm['modelV2']
    disengage = model.meta.disengagePredictions
    brake_probs = disengage.brakePressProbs
    gas_probs = disengage.gasPressProbs
    if len(brake_probs) < 2 or len(gas_probs) < 2:
      self.boost = self.total_boost = 0.0
      return output_a_target_e2e

    action = model.action
    v_ego = sm['carState'].vEgo

    if action.shouldStop:
      want = 0.0
    else:
      bp = brake_probs[1]
      if bp <= 0.1:
        b_want = 1.0
      elif bp >= 0.3:
        b_want = 0.0
      else:
        b_want = (0.3 - bp) / 0.2

      gp = gas_probs[1]
      if gp <= 0.6:
        g_want = 0.0
      elif gp >= 0.8:
        g_want = 1.0
      else:
        g_want = (gp - 0.6) / 0.2

      want = b_want if b_want > g_want else g_want

      lat_acc = abs(action.desiredCurvature) * (v_ego * v_ego)
      if lat_acc >= 2.5:
        want = 0.0
      elif lat_acc > 1.5:
        want *= (2.5 - lat_acc)

    target = want * get_boost_max(ss.personality)
    lo = self.boost - _RELEASE_STEP
    hi = self.boost + _BUILD_STEP
    if target < lo:
      boost = lo
    elif target > hi:
      boost = hi
    else:
      boost = target
    self.boost = float(boost)

    if v_ego <= ACCEL_BOOST_MIN_SPEED:
      speed_scale = 0.0
    elif v_ego >= _MAX_SPEED_SCALE_V:
      speed_scale = 1.0
    else:
      speed_scale = (v_ego - ACCEL_BOOST_MIN_SPEED) / ACCEL_BOOST_MIN_SPEED

    if output_a_target_e2e > 5.0 or output_a_target_e2e <= -0.7:
      accel_scale = 0.0
    elif output_a_target_e2e >= -0.2:
      accel_scale = 1.0
    elif output_a_target_e2e == output_a_target_e2e:
      accel_scale = (output_a_target_e2e + 0.7) / 0.5
    else:
      accel_scale = float('nan')

    self.total_boost = self.boost * speed_scale * accel_scale
    return output_a_target_e2e + self.total_boost
