from bisect import bisect_right
import math
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.realtime import DT_CTRL, DT_MDL

try:
  from openpilot.common.fast_math import interp as _fast_interp
except ImportError:
  def _fast_interp(x: float, xp, fp) -> float:
    if x != x:
      return float('nan')
    n = len(xp)
    if n == 0:
      return 0.0
    if x <= xp[0]:
      return float(fp[0])
    if x >= xp[-1]:
      return float(fp[-1])
    idx = bisect_right(xp, x)
    x0 = xp[idx - 1]
    if x == x0:
      return float(fp[idx - 1])
    x1 = xp[idx]
    y0 = fp[idx - 1]
    return float(y0 + (x - x0) * (fp[idx] - y0) / (x1 - x0))


MIN_SPEED = 1.0
CONTROL_N = 17
# This is a turn radius smaller than most cars can achieve
MAX_CURVATURE = 0.2
MIN_STABLE_DELAY = 0.3

# EU guidelines
MAX_LATERAL_JERK = 5.0  # m/s^3
MAX_LATERAL_ACCEL_NO_ROLL = 3.0  # m/s^2


def should_stop(v_ego: float, a_target: float) -> bool:
  return bool(v_ego < 0.3 and a_target < 0.1)

def clamp(val, min_val, max_val):
  if val < min_val:
    clamped_val = float(min_val)
    if clamped_val > max_val:
      clamped_val = float(max_val)
  elif val > max_val:
    clamped_val = float(max_val)
  else:
    clamped_val = float(val)
  return clamped_val, clamped_val != val

def smooth_value(val, prev_val, tau, dt=DT_MDL):
  alpha = 1.0 - math.exp(-dt / tau) if tau > 0 else 1.0
  return alpha * val + (1.0 - alpha) * prev_val

def clip_curvature(v_ego, prev_curvature, new_curvature, roll) -> tuple[float, bool]:
  # This function respects ISO lateral jerk and acceleration limits + a max curvature
  if v_ego < MIN_SPEED:
    v_ego = MIN_SPEED
  v_ego_sq = v_ego * v_ego
  max_curvature_rate_dt = (MAX_LATERAL_JERK / v_ego_sq) * DT_CTRL  # inexact calculation, check https://github.com/commaai/openpilot/pull/24755
  lo = prev_curvature - max_curvature_rate_dt
  hi = prev_curvature + max_curvature_rate_dt
  if new_curvature < lo:
    new_curvature = lo
  elif new_curvature > hi:
    new_curvature = hi

  roll_compensation = roll * ACCELERATION_DUE_TO_GRAVITY
  min_curv = (-MAX_LATERAL_ACCEL_NO_ROLL + roll_compensation) / v_ego_sq
  max_curv = (MAX_LATERAL_ACCEL_NO_ROLL + roll_compensation) / v_ego_sq
  if new_curvature < min_curv:
    new_curvature = min_curv
    limited_accel = True
  elif new_curvature > max_curv:
    new_curvature = max_curv
    limited_accel = True
  else:
    limited_accel = new_curvature != new_curvature

  if new_curvature < -MAX_CURVATURE:
    new_curvature = -MAX_CURVATURE
    limited_max_curv = True
  elif new_curvature > MAX_CURVATURE:
    new_curvature = MAX_CURVATURE
    limited_max_curv = True
  else:
    limited_max_curv = new_curvature != new_curvature

  return float(new_curvature), limited_accel or limited_max_curv


def get_accel_from_plan(speeds, accels, t_idxs, action_t=DT_MDL):
  if len(speeds) == len(t_idxs):
    v_now = speeds[0]
    a_now = accels[0]
    if action_t < MIN_STABLE_DELAY:
      v_target = v_now + (action_t / MIN_STABLE_DELAY) * (_fast_interp(MIN_STABLE_DELAY, t_idxs, speeds) - v_now)
    else:
      v_target = _fast_interp(action_t, t_idxs, speeds)
    a_target = 2 * (v_target - v_now) / (action_t) - a_now
  else:
    a_target = 0.0
  return a_target

def curv_from_psis(psi_target, psi_rate, vego, action_t):
  if vego < MIN_SPEED:
    vego = MIN_SPEED
  curv_from_psi = psi_target / (vego * action_t)
  return 2 * curv_from_psi - psi_rate / vego

def get_curvature_from_plan(yaws, yaw_rates, t_idxs, vego, action_t):
  if action_t < MIN_STABLE_DELAY:
    psi_target = (action_t / MIN_STABLE_DELAY) * _fast_interp(MIN_STABLE_DELAY, t_idxs, yaws)
  else:
    psi_target = _fast_interp(action_t, t_idxs, yaws)
  psi_rate = yaw_rates[0]
  return curv_from_psis(psi_target, psi_rate, vego, action_t)
