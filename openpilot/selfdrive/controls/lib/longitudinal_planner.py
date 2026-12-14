#!/usr/bin/env python3
import numpy as np

import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, _fast_interp, get_accel_from_plan, should_stop, smooth_value
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog

from openpilot.cereal import log
from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import (
  LongitudinalPlannerSP,
  LongitudinalPlanSource as SPLongPlanSource,
)

J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
J_CRUISE_BP = [0., 10.0, 25., 40.]
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]
A_CRUISE_MIN = -0.5
A_FORCE_DECEL_MIN = -1.2  # unresponsive driver, soft disable
_CORNER_SOURCES = (SPLongPlanSource.sccVision, SPLongPlanSource.sccMap)
# Comfort braking scaling fades cleanly back to 1.0 by -1.8 m/s^2 so hard/emergency braking is never softened
_COMFORT_BRAKE_FADE_BP = (-1.8, -1.2)


def get_personality_dynamics(personality=log.LongitudinalPersonality.standard) -> tuple[float, float, float, float, float, float]:
  """Return (pos_accel_scale, a_cruise_max, j_pos_scale, j_neg_scale, comfort_brake_scale, corner_decel_min).

  Inverted accel/brake profiles:
  - aggressive (close follow): careful acceleration, high/firm braking & corner entry decel
  - standard (normal follow): balanced acceleration and braking
  - relaxed (far follow): aggressive acceleration, softer comfort braking (full emergency braking preserved)
  """
  if personality == log.LongitudinalPersonality.aggressive:
    return (0.85, 1.40, 0.75, 1.25, 1.10, -1.80)
  elif personality == log.LongitudinalPersonality.relaxed:
    return (1.00, ACCEL_MAX, 1.25, 0.75, 0.82, -1.25)
  return (1.00, ACCEL_MAX, 1.00, 1.00, 1.00, -1.50)


def shape_e2e_accel(a_e2e: float, pos_accel_scale: float, comfort_brake_scale: float) -> float:
  if a_e2e > 0.0:
    return a_e2e * pos_accel_scale
  if a_e2e < -0.10 and comfort_brake_scale != 1.0:
    if a_e2e <= _COMFORT_BRAKE_FADE_BP[0]:
      return a_e2e
    if a_e2e >= _COMFORT_BRAKE_FADE_BP[1]:
      return a_e2e * comfort_brake_scale
    w = (a_e2e - _COMFORT_BRAKE_FADE_BP[0]) / (_COMFORT_BRAKE_FADE_BP[1] - _COMFORT_BRAKE_FADE_BP[0])
    scale = 1.0 + w * (comfort_brake_scale - 1.0)
    return a_e2e * scale
  return a_e2e


def _build_interp_matrix(x, xp) -> np.ndarray:
  x_arr = np.asarray(x, dtype=np.float64)
  xp_arr = np.asarray(xp, dtype=np.float64)
  n_out = len(x_arr)
  n_in = len(xp_arr)
  mat = np.zeros((n_out, n_in), dtype=np.float64)
  for i, xi in enumerate(x_arr):
    if xi <= xp_arr[0]:
      mat[i, 0] = 1.0
    elif xi >= xp_arr[-1]:
      mat[i, n_in - 1] = 1.0
    else:
      hi = int(np.searchsorted(xp_arr, xi, side='right'))
      lo = hi - 1
      w = (xi - xp_arr[lo]) / (xp_arr[hi] - xp_arr[lo])
      mat[i, lo] = 1.0 - w
      mat[i, hi] = w
  return mat


_MPC_TRAJ_MAT = _build_interp_matrix(CONTROL_N_T_IDX, T_IDXS_MPC)
_MPC_J_MAT = _build_interp_matrix(CONTROL_N_T_IDX, T_IDXS_MPC[:-1])


def get_cruise_accel(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt, a_ego=0.0,
                     a_min=A_CRUISE_MIN, a_max=ACCEL_MAX, j_pos_scale=1.0, j_neg_scale=1.0):
  # Damped velocity-error law (k_p=0.65, k_d=0.25, tau=0.45s) prevents the ~4.5s
  # limit-cycle cruise oscillation on 0.5s-delayed ESC plants while keeping crisp pulls.
  raw_target = 0.65 * (v_cruise - v_ego) - 0.25 * a_ego
  target_accel = smooth_value(raw_target, a_cruise_prev, tau=0.45, dt=dt)
  if target_accel < a_min:
    target_accel = a_min
  elif target_accel > a_max:
    target_accel = a_max
  j_cruise = _fast_interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  lo = (a_cruise_prev if a_cruise_prev < a_target_prev else a_target_prev) - j_cruise * j_neg_scale * dt
  hi = a_cruise_prev + j_cruise * j_pos_scale * dt
  if target_accel < lo:
    target_accel = lo
  elif target_accel > hi:
    target_accel = hi

  return float(target_accel)


class LongitudinalPlanner(LongitudinalPlannerSP):
  def __init__(self, CP, CP_SP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    self._openpilot_long = bool(CP.openpilotLongitudinalControl)
    self._action_t = CP.longitudinalActuatorDelay + DT_MDL
    self.mpc = LongitudinalMpc(dt=dt)
    LongitudinalPlannerSP.__init__(self, self.CP, CP_SP, self.mpc)
    self.fcw = False
    self.dt = dt
    self.accel_boost = AccelBoost()
    self.curve_speed = CurveSpeed(dt)

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = init_a
    self.output_a_target = init_a
    self.output_should_stop = False

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)

  def update(self, sm):
    LongitudinalPlannerSP.update(self, sm)

    CS = sm['carState']
    controls_state = sm['controlsState']
    ss = sm['selfdriveState']
    v_ego = CS.vEgo
    personality = ss.personality
    v_cruise_raw = CS.vCruise
    v_cruise_kph = v_cruise_raw if v_cruise_raw < V_CRUISE_MAX else V_CRUISE_MAX
    force_decel = bool(controls_state.forceDecel)
    v_cruise = 0.0 if force_decel else (v_cruise_kph * CV.KPH_TO_MS)

    long_control_off = controls_state.longControlState == LongCtrlState.off

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self._openpilot_long else not ss.enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    reset_state = reset_state or (v_cruise_raw == V_CRUISE_UNSET)

    if reset_state:
      self.v_desired_filter.x = v_ego
      a_ego = CS.aEgo
      if a_ego < ACCEL_MIN:
        a_ego = ACCEL_MIN
      elif a_ego > ACCEL_MAX:
        a_ego = ACCEL_MAX
      self.output_a_target = a_ego
      self.a_cruise = a_ego
      self.accel_boost.reset()
      self.curve_speed.reset()
      self.tbox_advisor.reset()
      self.tbox_headway_add_s = 0.0

    # Prevent divergence, smooth in current v_ego
    v_filt = self.v_desired_filter.update(v_ego)
    self.v_desired_filter.x = v_filt if v_filt > 0.0 else 0.0

    # No change cost when user is controlling the speed, or when standstill
    standstill = CS.standstill
    prev_accel_constraint = not (reset_state or standstill)

    # Get new v_cruise and a_target from Smart Cruise Control and Speed Limit Assist
    prev_output_a_target = self.output_a_target  # the cruise law's lower bound, before update_targets reseeds it
    v_cruise, self.output_a_target = LongitudinalPlannerSP.update_targets(self, sm, self.v_desired_filter.x, self.output_a_target, v_cruise)

    self.mpc.set_weights(prev_accel_constraint, personality=personality)
    if self._openpilot_long:
      self.mpc.set_cur_state(self.v_desired_filter.x, self.output_a_target)
      self.mpc.update(sm['modelV2'], sm['radarState'], personality=personality, t_follow_offset=self.tbox_headway_add_s)
    else:
      self.mpc.set_cur_state(v_ego, CS.aEgo)
      self.mpc.update(None, sm['radarState'], personality=personality, t_follow_offset=self.tbox_headway_add_s)

    np.dot(_MPC_TRAJ_MAT, self.mpc.v_solution, out=self.v_desired_trajectory)
    np.dot(_MPC_TRAJ_MAT, self.mpc.a_solution, out=self.a_desired_trajectory)
    np.dot(_MPC_J_MAT, self.mpc.j_solution, out=self.j_desired_trajectory)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Save starting point for next iteration
    a_prev = self.output_a_target

    output_a_target_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                              action_t=self._action_t)
    output_should_stop_mpc = should_stop(v_ego, output_a_target_mpc)
    pos_accel_scale, a_cruise_max, j_pos_scale, j_neg_scale, comfort_brake_scale, corner_decel_min = get_personality_dynamics(personality)
    if force_decel:
      a_cruise_min = A_FORCE_DECEL_MIN
    else:
      a_cruise_min = corner_decel_min if self.source in _CORNER_SOURCES else A_CRUISE_MIN

    model_v2 = sm['modelV2']
    curve_offset = self.curve_speed.update(model_v2, sm['vehicleParameters'].roll)
    model_action = model_v2.action
    output_a_target_e2e = model_action.desiredAcceleration + curve_offset
    output_should_stop_e2e = model_action.shouldStop

    self.a_cruise = get_cruise_accel(v_cruise, self.v_desired_filter.x, self.a_cruise, prev_output_a_target, self.dt,
                                     a_ego=CS.aEgo, a_min=a_cruise_min, a_max=a_cruise_max,
                                     j_pos_scale=j_pos_scale, j_neg_scale=j_neg_scale)
    cruise_should_stop = should_stop(v_ego, self.a_cruise)

    boost_curve_gate = curve_offset if curve_offset != 0.0 else (-1.0 if (self.source in _CORNER_SOURCES and self.a_cruise < -0.1) else 0.0)
    lead_one = sm['radarState'].leadOne
    hard_brake_pred = bool(getattr(getattr(model_v2, 'meta', None), 'hardBrakePredicted', False))
    urgent_brake_guard = self.fcw or hard_brake_pred or output_should_stop_e2e or v_ego < 5.0 or (lead_one.present and lead_one.dRel < 15.0)
    if self.fcw or hard_brake_pred or output_should_stop_e2e:
      self.accel_boost.reset()
    else:
      output_a_target_e2e = self.accel_boost.update(sm, output_a_target_e2e, boost_curve_gate)
    eff_brake_scale = comfort_brake_scale if not urgent_brake_guard else max(comfort_brake_scale, 1.0)
    output_a_target_e2e = shape_e2e_accel(output_a_target_e2e, pos_accel_scale, eff_brake_scale)

    # Select minimum acceleration candidate (matches min() tie-breaking order: mpc -> cruise -> e2e)
    output_a_target = output_a_target_mpc
    best_source = self.mpc.source
    if self.a_cruise < output_a_target:
      output_a_target = self.a_cruise
      best_source = LongitudinalPlanSource.cruise
    if output_a_target_e2e < output_a_target:
      output_a_target = output_a_target_e2e
      best_source = LongitudinalPlanSource.e2e

    self.mpc.source = best_source
    self.output_should_stop = output_should_stop_mpc or cruise_should_stop or output_should_stop_e2e
    if output_a_target < ACCEL_MIN:
      output_a_target = ACCEL_MIN
    elif output_a_target > ACCEL_MAX:
      output_a_target = ACCEL_MAX
    self.output_a_target = output_a_target

    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.output_a_target + a_prev) / 2.0

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks()

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime - sm.logMonoTime['modelV2']) / 1e9
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.present or sm['radarState'].leadTwo.present
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True

    pm.send('longitudinalPlan', plan_send)

    self.publish_longitudinal_plan_sp(sm, pm)
