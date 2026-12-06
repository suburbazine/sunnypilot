from types import SimpleNamespace
import numpy as np

from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost, get_accel_boost
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import (
  LEAD_DANGER_FACTOR,
  STOP_DISTANCE,
  get_T_FOLLOW,
  get_jerk_factor,
  get_safe_obstacle_distance,
)
from openpilot.selfdrive.controls.lib.longitudinal_planner import (
  get_cruise_accel,
  get_personality_dynamics,
  shape_e2e_accel,
)

LP = log.LongitudinalPersonality


def _make_sm(personality, v_ego=15.0, plan_v=18.0):
  pos = SimpleNamespace(x=[0.0, plan_v * 10.0], t=[0.0, 10.0])
  return {
    'selfdriveState': SimpleNamespace(personality=personality),
    'modelV2': SimpleNamespace(position=pos),
    'carState': SimpleNamespace(vEgo=v_ego),
  }


class TestLongitudinalTune(OpenpilotTestCase):
  def test_inverted_personality_accel_and_brake_profiles(self):
    # Following distance: close (aggressive) < standard < far (relaxed)
    assert get_T_FOLLOW(LP.aggressive) < get_T_FOLLOW(LP.standard) < get_T_FOLLOW(LP.relaxed)

    # Acceleration boost inverted: careful in close follow, aggressive in far follow
    b_close, g_close = get_accel_boost(LP.aggressive)
    b_std, g_std = get_accel_boost(LP.standard)
    b_far, g_far = get_accel_boost(LP.relaxed)
    assert b_close < b_std < b_far
    assert g_close < g_std < g_far

    # Braking firmness: high in close follow (lower MPC jerk_factor, higher comfort_brake_scale & corner decel),
    # softer in far follow
    assert get_jerk_factor(LP.aggressive) < get_jerk_factor(LP.standard) < get_jerk_factor(LP.relaxed)

    pos_c, cap_c, jp_c, jn_c, brk_c, cmin_c = get_personality_dynamics(LP.aggressive)
    pos_s, cap_s, jp_s, jn_s, brk_s, cmin_s = get_personality_dynamics(LP.standard)
    pos_f, cap_f, jp_f, jn_f, brk_f, cmin_f = get_personality_dynamics(LP.relaxed)

    assert pos_c < pos_s <= pos_f
    assert cap_c < cap_s <= cap_f
    assert jp_c < jp_s < jp_f
    assert jn_c > jn_s > jn_f
    assert brk_c > brk_s > brk_f
    assert cmin_c < cmin_s < cmin_f < -0.5  # all deeper than old -0.5 corner clamp

  def test_hard_emergency_braking_never_softened(self):
    _, _, _, _, brk_far, _ = get_personality_dynamics(LP.relaxed)
    # Mild comfort brake (-0.8) is softened in far follow
    assert shape_e2e_accel(-0.8, 1.0, brk_far) > -0.8
    # Hard / emergency braking (<= -1.8) is 100% preserved
    assert shape_e2e_accel(-1.8, 1.0, brk_far) == -1.8
    assert shape_e2e_accel(-3.0, 1.0, brk_far) == -3.0

  def test_accel_boost_does_not_fight_model_braking(self):
    ab = AccelBoost()
    sm = _make_sm(LP.relaxed, v_ego=15.0, plan_v=18.0)
    # Warm up boost on clear-road acceleration
    for _ in range(40):
      boosted = ab.update(sm, 0.10, 0.0)
    assert boosted > 0.35

    # When model genuinely brakes (-0.30), bias drops immediately and never fights braking
    braking_out = ab.update(sm, -0.30, 0.0)
    assert braking_out == -0.30

  def test_damped_cruise_no_oscillation_on_delayed_plant(self):
    dt = 0.05
    v, a_ego, a_prev = 16.5, 0.0, 0.0
    v_set = 17.2
    delay_q = [0.0] * 10  # 0.5 s ESC delay
    vs, acmds = [], []
    for _ in range(500):  # 25 s
      a_cmd = get_cruise_accel(v_set, v, a_prev, a_prev, dt, a_ego=a_ego)
      a_prev = a_cmd
      delay_q.append(a_cmd)
      delayed = delay_q.pop(0)
      a_ego += (delayed * 1.07 - a_ego) * (dt / 0.15)
      v += a_ego * dt
      vs.append(v)
      acmds.append(a_cmd)

    ss_v = np.array(vs[200:])
    ss_a = np.array(acmds[200:])
    assert (np.max(vs) - v_set) < 0.25  # minimal overshoot
    assert (np.max(ss_v) - np.min(ss_v)) < 0.05  # zero steady-state hunting
    flips = int(np.sum(np.diff(np.sign(ss_a[np.abs(ss_a) > 0.02])) != 0))
    assert flips == 0

  def test_longcontrol_freezes_and_resets_integrator_on_gas_override(self):
    cp = SimpleNamespace(stopAccel=-2.0, longitudinalTuning=SimpleNamespace(kiBP=[0.0], kiV=[0.1]))
    cp_sp = SimpleNamespace(enableGasInterceptor=False)
    lc = LongControl(cp, cp_sp)
    cs = SimpleNamespace(
      vEgo=15.0, aEgo=0.0, gasPressed=False, brakePressed=False,
      cruiseState=SimpleNamespace(standstill=False),
    )
    for _ in range(50):
      lc.update(True, cs, 0.5, False, (-3.5, 2.0))
    assert lc.pid.i > 0.01

    # Driver overrides gas -> integrator resets to 0 and stays frozen (no brake-kick on release)
    cs.gasPressed = True
    cs.aEgo = 2.0
    for _ in range(50):
      lc.update(True, cs, 0.0, False, (-3.5, 2.0))
    assert lc.pid.i == 0.0

  def test_stop_distance_exceeds_full_car_length(self):
    # Target stop distance (8.0 m) and danger-zone floor (6.0 m) leave > 1 full Stinger length (4.83 m)
    assert STOP_DISTANCE == 8.0
    assert STOP_DISTANCE * LEAD_DANGER_FACTOR >= 6.0
    for personality in (LP.aggressive, LP.standard, LP.relaxed):
      assert get_safe_obstacle_distance(0.0, get_T_FOLLOW(personality)) == STOP_DISTANCE
