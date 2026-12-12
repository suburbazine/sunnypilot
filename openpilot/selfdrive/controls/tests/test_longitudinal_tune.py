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


def _make_sm(personality, v_ego=15.0, plan_v=18.0, lead_present=False, d_rel=100.0):
  pos = SimpleNamespace(x=[0.0, plan_v * 10.0], t=[0.0, 10.0])
  return {
    'selfdriveState': SimpleNamespace(personality=personality),
    'modelV2': SimpleNamespace(position=pos),
    'carState': SimpleNamespace(vEgo=v_ego),
    'radarState': SimpleNamespace(leadOne=SimpleNamespace(present=lead_present, dRel=d_rel)),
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
    # Warm up boost on clear-road acceleration (mAcc = 0.30)
    for _ in range(40):
      boosted = ab.update(sm, 0.30, 0.0)
    assert boosted > 0.60

    # Zero-coast (<= 0.0) and braking must NEVER receive positive boost
    assert ab.update(sm, 0.0, 0.0) == 0.0
    assert ab.update(sm, -0.05, 0.0) == -0.05
    assert ab.update(sm, -0.11, 0.0) == -0.11
    assert ab.update(sm, -0.30, 0.0) == -0.30
    assert ab.update(sm, -3.50, 0.0) == -3.50

  def test_accel_boost_responds_to_timid_chronos_highway_accel(self):
    # Chronos at night often outputs +0.07 m/s^2 with plan_ahead=+0.75 m/s on open highway.
    # AccelBoost must deliver crisp acceleration rather than starving at low positive mAcc.
    ab = AccelBoost()
    sm = _make_sm(LP.relaxed, v_ego=24.0, plan_v=24.75, lead_present=False)
    boosted = 0.0
    for _ in range(40):
      boosted = ab.update(sm, 0.07, 0.0)
    assert boosted > 0.65

    # Standard personality should be moderate, aggressive (close follow) gentle
    ab_std = AccelBoost()
    sm_std = _make_sm(LP.standard, v_ego=24.0, plan_v=24.75, lead_present=False)
    for _ in range(40):
      b_std = ab_std.update(sm_std, 0.07, 0.0)
    assert 0.38 < b_std < boosted

    ab_agg = AccelBoost()
    sm_agg = _make_sm(LP.aggressive, v_ego=24.0, plan_v=24.75, lead_present=False)
    for _ in range(40):
      b_agg = ab_agg.update(sm_agg, 0.07, 0.0)
    assert 0.15 < b_agg < b_std

  def test_accel_boost_gated_on_close_lead_standstill_and_turning_lead_clear(self):
    ab = AccelBoost()
    # Close lead (6 m) at low speed (seg 17 scenario): zero boost!
    sm_close = _make_sm(LP.relaxed, v_ego=0.5, plan_v=5.0, lead_present=True, d_rel=6.0)
    for _ in range(20):
      assert ab.update(sm_close, 0.29, 0.0) == 0.29

    # Close lead (10 m) at 15 m/s: zero boost!
    sm_mid = _make_sm(LP.relaxed, v_ego=15.0, plan_v=18.0, lead_present=True, d_rel=10.0)
    for _ in range(10):
      assert ab.update(sm_mid, 0.30, 0.0) == 0.30

    # Turning lead clears: boost ramps in gently over ~1.5 s instead of lunging on frame 1
    sm_clear = _make_sm(LP.relaxed, v_ego=15.0, plan_v=18.0, lead_present=False, d_rel=100.0)
    first_frame = ab.update(sm_clear, 0.30, 0.0)
    assert first_frame < 0.35  # calm right after lead clears
    for _ in range(40):
      recovered = ab.update(sm_clear, 0.30, 0.0)
    assert recovered > 0.55  # full boost returns smoothly on open road

  def test_longcontrol_emergency_brake_clears_positive_integrator(self):
    cp = SimpleNamespace(stopAccel=-2.0, longitudinalTuning=SimpleNamespace(kiBP=[0.0], kiV=[0.1]))
    cp_sp = SimpleNamespace(enableGasInterceptor=False)
    lc = LongControl(cp, cp_sp)
    cs = SimpleNamespace(
      vEgo=20.0, aEgo=0.0, gasPressed=False, brakePressed=False,
      cruiseState=SimpleNamespace(standstill=False),
    )
    # Build up positive uphill integral windup
    for _ in range(80):
      lc.update(True, cs, 0.8, False, (-3.5, 2.0))
    assert lc.pid.i > 0.05

    # Sudden emergency stop (-3.5 m/s^2): positive integrator clears immediately and output reaches full -3.5 m/s^2
    out = lc.update(True, cs, -3.5, False, (-3.5, 2.0))
    assert lc.pid.i <= 0.0
    assert out == -3.5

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

  def test_accel_boost_works_with_real_submaster(self):
    # Regression test: cereal messaging.SubMaster implements __getitem__ without __contains__,
    # so `'radarState' in sm` raises KeyError(0). Must inspect `sm.data` instead.
    import openpilot.cereal.messaging as messaging
    sm = messaging.SubMaster(['carState', 'selfdriveState', 'radarState', 'modelV2'])
    ab = AccelBoost()
    out = ab.update(sm, 0.5, 0.0)
    assert out >= 0.5
    out_brake = ab.update(sm, -1.0, 0.0)
    assert out_brake == -1.0
