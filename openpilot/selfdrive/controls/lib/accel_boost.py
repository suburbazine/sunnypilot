from openpilot.cereal import log
from openpilot.common.fast_math import interp
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

PLAN_GATE = (-0.5, 1.0)  # m/s the plan runs ahead of holding the current speed: no boost at 0.5 behind, full boost at 1 ahead
_ACCEL_GATE_BP = (-0.25, -0.02)  # taper bias to 0 whenever model genuinely asks to brake (prevents gas/brake oscillation)
_GATE_VALS = (0.0, 1.0)


def get_accel_boost(personality=log.LongitudinalPersonality.standard):
  # Inverted acceleration profile: careful/gentle in close follow (aggressive),
  # balanced in standard, and brisk/assertive in far follow (relaxed).
  if personality == log.LongitudinalPersonality.relaxed:
    return 0.30, 0.22
  elif personality == log.LongitudinalPersonality.standard:
    return 0.15, 0.12
  elif personality == log.LongitudinalPersonality.aggressive:
    return 0.05, 0.05
  else:
    raise NotImplementedError("Longitudinal personality not supported")


class AccelBoost:
  def __init__(self, dt=DT_MDL):
    self.plan_ahead_filter = FirstOrderFilter(0.0, 0.3, dt, initialized=False)  # smooths 1-3 frame blips in the plan
    self.bias_filter = FirstOrderFilter(0.0, 0.45, dt)  # drops at once on slowdowns, recovers briskly on corner/road exit

  def reset(self):
    self.plan_ahead_filter.initialized = False
    self.bias_filter.x = 0.0

  def update(self, sm, output_a_target_e2e, curve_offset):
    bias, gain = get_accel_boost(sm['selfdriveState'].personality)
    pos = sm['modelV2'].position
    # m/s the plan's average speed over the next 10 s (distance / time) runs ahead of the current speed
    plan_ahead = pos.x[-1] / pos.t[-1] - max(sm['carState'].vEgo, 1.0) if len(pos.x) else PLAN_GATE[0]
    self.plan_ahead_filter.update(plan_ahead)
    gate = interp(self.plan_ahead_filter.x, PLAN_GATE, _GATE_VALS) if curve_offset == 0.0 else 0.0  # clear road ahead, none while slowing for a curve
    accel_gate = interp(output_a_target_e2e, _ACCEL_GATE_BP, _GATE_VALS)
    target_bias = bias * gate * accel_gate
    if target_bias < self.bias_filter.x:
      self.bias_filter.x = target_bias  # drop at once when a slowdown shows up in the plan
    self.bias_filter.update(target_bias)  # recover briskly once clear

    gas_boost = gate * gain * (output_a_target_e2e if output_a_target_e2e > 0.0 else 0.0)  # boost gas only while the road ahead is clear, braking is left to the model
    return output_a_target_e2e + gas_boost + self.bias_filter.x
