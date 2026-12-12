from openpilot.cereal import log
from openpilot.common.fast_math import interp
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

PLAN_GATE = (-0.20, 0.60)  # m/s the plan runs ahead of holding the current speed: no boost while slowing, full boost at +0.6 ahead
_ACCEL_GATE_BP = (0.00, 0.07)  # zero boost on coast/braking (<= 0.0); full boost by Chronos clear-road median (+0.07 m/s^2)
_LEAD_DIST_GATE_BP = (18.0, 30.0)  # disable boost behind close leads (prevents surging into stop-and-go / offset traffic)
_SPEED_GATE_BP = (0.5, 3.0)  # gently taper takeoff boost from standstill (1.1..6.7 mph)
_GATE_VALS = (0.0, 1.0)


def get_accel_boost(personality=log.LongitudinalPersonality.standard):
  # Inverted acceleration profile: careful/gentle in close follow (aggressive),
  # balanced in standard, and brisk/assertive in far follow (relaxed).
  if personality == log.LongitudinalPersonality.relaxed:
    return 0.65, 0.35
  elif personality == log.LongitudinalPersonality.standard:
    return 0.40, 0.22
  elif personality == log.LongitudinalPersonality.aggressive:
    return 0.18, 0.10
  else:
    raise NotImplementedError("Longitudinal personality not supported")


class AccelBoost:
  def __init__(self, dt=DT_MDL):
    self.plan_ahead_filter = FirstOrderFilter(0.0, 0.3, dt, initialized=False)  # smooths 1-3 frame blips in the plan
    self.bias_filter = FirstOrderFilter(0.0, 0.45, dt)  # drops at once on slowdowns, recovers briskly on corner/road exit
    self.lead_gate_filter = FirstOrderFilter(1.0, 0.75, dt)  # drops instantly on close lead, ramps cleanly (~1.5 s) after turning lead clears

  def reset(self):
    self.plan_ahead_filter.initialized = False
    self.bias_filter.x = 0.0
    self.lead_gate_filter.x = 1.0

  def update(self, sm, output_a_target_e2e, curve_offset):
    bias, gain = get_accel_boost(sm['selfdriveState'].personality)
    pos = sm['modelV2'].position
    v_ego = sm['carState'].vEgo
    # m/s the plan's average speed over the next 10 s (distance / time) runs ahead of the current speed
    plan_ahead = pos.x[-1] / pos.t[-1] - max(v_ego, 1.0) if len(pos.x) else PLAN_GATE[0]
    self.plan_ahead_filter.update(plan_ahead)

    # Gate off behind close leads and ramp gently (~1.5 s) when a turning lead clears
    raw_lead_gate = 1.0
    radar_state = sm.data.get('radarState') if hasattr(sm, 'data') else sm.get('radarState')
    if radar_state is not None:
      lead = radar_state.leadOne
      if lead.present:
        raw_lead_gate = interp(lead.dRel, _LEAD_DIST_GATE_BP, _GATE_VALS)
    if raw_lead_gate < self.lead_gate_filter.x:
      self.lead_gate_filter.x = raw_lead_gate
    lead_gate = self.lead_gate_filter.update(raw_lead_gate)

    speed_gate = interp(v_ego, _SPEED_GATE_BP, _GATE_VALS)
    plan_gate = interp(self.plan_ahead_filter.x, PLAN_GATE, _GATE_VALS) if curve_offset == 0.0 else 0.0
    gate = plan_gate * lead_gate * speed_gate

    accel_gate = interp(output_a_target_e2e, _ACCEL_GATE_BP, _GATE_VALS)
    target_bias = bias * gate * accel_gate
    if target_bias < self.bias_filter.x:
      self.bias_filter.x = target_bias  # drop at once when a slowdown or lead appears
    self.bias_filter.update(target_bias)

    # Never fight or attenuate model braking or zero-coast (<= 0.0)
    if output_a_target_e2e <= _ACCEL_GATE_BP[0]:
      self.bias_filter.x = 0.0
      return output_a_target_e2e

    gas_boost = gate * gain * accel_gate * output_a_target_e2e
    return output_a_target_e2e + gas_boost + self.bias_filter.x
