"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from bisect import bisect_left, bisect_right
import numpy as np

from openpilot.common.fast_math import InterpTable, clip, interp
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants

LANE_WIDTH_DEFAULT = 3.6  # m
LANE_WIDTH_CLIP = (2.8, 4.5)  # m
LOOKAHEAD_TIME = 1.5  # s
MIN_LOOKAHEAD = 10.0  # m
MIN_SPEED = 5.0  # m/s
LINE_STD = (0.2, 0.6)
POINT_STD = 0.1
YIELD = (0.2, 0.45)
X_IDXS = np.array(ModelConstants.X_IDXS)
_X_IDXS_TUPLE = tuple(ModelConstants.X_IDXS)

_SMOOTH_TAU = InterpTable((0.18, 0.53), (0.5, 0.0))
_LONE_WEIGHT = InterpTable((0.18, 0.53), (0.5, 1.0))
_LINE_STD_TRUST = InterpTable(LINE_STD, (1.0, 0.0))
_PLAN_SHARE = InterpTable((0.5, 2.0), (0.3, 0.5))
_INSIDE_CURVE_TRUST = InterpTable((0.5, 1.0), (1.0, 0.0))
_GOING_AROUND_TRUST = InterpTable((YIELD[0] / 2, YIELD[0]), (1.0, 0.0))
_AWAY_TRUST = InterpTable(YIELD, (1.0, 0.0))


def _fit_quad_a(x: np.ndarray, y: np.ndarray) -> float:
  """Leading quadratic coefficient a of y ~ a*x^2 + b*x + c via centered 3x3 normal equations."""
  n = len(x)
  if n < 3:
    return float(np.polyfit(x, y, 2)[0])
  u = x - x.mean()
  yc = y - y.mean()
  u2 = u * u
  s2 = float(u2.sum())
  s3 = float(np.dot(u2, u))
  s4 = float(np.dot(u2, u2))
  denom = s4 * s2 - s3 * s3 - (s2 * s2 * s2) / n
  if abs(denom) <= 1e-18:
    return float(np.polyfit(x, y, 2)[0])
  t1 = float(np.dot(u, yc))
  t2 = float(np.dot(u2, yc))
  return (t2 * s2 - t1 * s3) / denom


class Blendful:
  def __init__(self):
    self.lane_width = FirstOrderFilter(LANE_WIDTH_DEFAULT, 10.0, DT_MDL, initialized=False)
    self.line_gone = FirstOrderFilter(np.zeros(2), 2.0, DT_MDL)
    self.line_probs_slow = FirstOrderFilter(np.zeros(2), 3.0, DT_MDL)
    self.line_probs = FirstOrderFilter(np.zeros(2), 0.5, DT_MDL)
    self.usual_offset = FirstOrderFilter(0.0, 10.0, DT_MDL, initialized=False)
    self.going_around = False
    self.since_turning = 0.0
    self.trust = 0.0
    self.line_trust = 0.0
    self.dk = 0.0 # delta kappa; difference between lane center and model plan
    self.l_prob = 0.0
    self.r_prob = 0.0
    self.model_curvature = 0.0
    self.smooth = 0.0 # smooths the correction target below .53 lat accel
    self.curvature = 0.0

  def update(self, model_output: dict[str, np.ndarray], v_ego: float, active: bool, model_curvature: float, enabled: bool = True) -> float:
    self.l_prob = self.r_prob = 0.0
    self.model_curvature = model_curvature
    if not enabled:
      if self.curvature or self.trust:
        self.__init__()
      return 0.0
    fading = not active or v_ego < MIN_SPEED
    if fading:
      self.trust = self.line_trust = 0.0
      self.usual_offset.initialized = False
      self.lane_width.initialized = False
      self.going_around = False
    target = 0.0 if fading else self._target(model_output, v_ego, model_curvature)
    lat_accel = abs(model_curvature) * v_ego * v_ego
    target = self.smooth = self.smooth + (target - self.smooth) * DT_MDL / (DT_MDL + _SMOOTH_TAU(lat_accel))
    inv_v2 = DT_MDL / (max(v_ego, 1.0) ** 2)
    build = 0.5 * inv_v2  # jerk over 1 second
    release = (0.5 if fading else 2.0) * inv_v2  # lets go fast, but past zero it builds like any other pull
    k = self.curvature
    self.curvature = clip(target, max(k - release, -build) if k > 0 else k - build, min(k + release, build) if k < 0 else k + build)
    return self.curvature

  def _target(self, model_output: dict[str, np.ndarray], v_ego: float, model_curvature: float) -> float:
    lookahead = max(v_ego * LOOKAHEAD_TIME, MIN_LOOKAHEAD)
    half_lookahead = 0.5 * lookahead
    lines = model_output['lane_lines'][0, :, :, 0]
    stds = model_output['lane_lines_stds'][0, :, :, 0]
    raw_probs = model_output['lane_lines_prob'][0, 3:6:2]

    lone_weight = _LONE_WEIGHT(abs(model_curvature) * v_ego * v_ego)  # 0.5 on straights, 1.0 in curves
    probs = self.line_probs.update(raw_probs)
    absent = (probs < 0.3) & (lone_weight > 0.5)
    gone = self.line_gone.update((raw_probs < 0.3).astype(float))
    missing = np.where(absent, 1.0, gone)
    dropping = bool(np.any((probs < 0.6 * self.line_probs_slow.update(raw_probs)) & ~absent))
    l_prob = float(probs[0]) * _LINE_STD_TRUST(interp(half_lookahead, _X_IDXS_TUPLE, stds[1]))
    r_prob = float(probs[1]) * _LINE_STD_TRUST(interp(half_lookahead, _X_IDXS_TUPLE, stds[2]))
    self.l_prob, self.r_prob = l_prob, r_prob
    # one line steadily on its own still centers at lone_weight. a line that is disappearing gives control back to laneless
    if missing[1] > 0.8 and l_prob > 0.5:
      lane_trust = l_prob * lone_weight
    elif missing[0] > 0.8 and r_prob > 0.5:
      lane_trust = r_prob * lone_weight
    elif dropping:
      lane_trust = min(l_prob, r_prob)
    else:
      lane_trust = l_prob + r_prob - l_prob * r_prob
    if lone_weight > 0.5 and lane_trust < self.line_trust:
      lane_trust = self.line_trust + (lane_trust - self.line_trust) * DT_MDL / (lone_weight - 0.5 + DT_MDL)
    self.line_trust = lane_trust
    if lane_trust <= 0.0:
      self.trust = 0.0
      return 0.0
    if l_prob + r_prob <= 0.0:  # keep the last fit while trust lets go
      self.trust = min(self.trust, lane_trust)
      return float(self.trust * self.dk)

    i0 = bisect_left(_X_IDXS_TUPLE, half_lookahead)
    i1 = bisect_right(_X_IDXS_TUPLE, 1.5 * lookahead)
    x = X_IDXS[i0:i1]
    l1_win = lines[1, i0:i1]
    l2_win = lines[2, i0:i1]
    half_width = self.lane_width.x / 2
    both_confident = l_prob * r_prob > 0.5
    if both_confident:
      width = interp(lookahead, _X_IDXS_TUPLE, lines[2]) - interp(lookahead, _X_IDXS_TUPLE, lines[1])
      self.lane_width.update(clip(width, LANE_WIDTH_CLIP[0], LANE_WIDTH_CLIP[1]))
      half_width = np.clip(l2_win - l1_win, *LANE_WIDTH_CLIP) / 2
    s1_win = stds[1, i0:i1]
    s2_win = stds[2, i0:i1]
    l_var = (s1_win * s1_win) / max(l_prob, 1e-4)
    r_var = (s2_win * s2_win) / max(r_prob, 1e-4)
    var_sum = l_var + r_var
    center = (r_var * (l1_win + half_width) + l_var * (l2_win - half_width)) / var_sum
    weight = 1.0 / (l_var * r_var / var_sum + POINT_STD ** 2)

    # Fit curvature to place the plant in center: e ~ dk x^2 / 2
    plan = model_output['plan'][0]
    plan_x_arr = plan[:, 0]
    plan_y_arr = plan[:, 1]
    plan_x = np.interp(x, plan_x_arr, plan_y_arr)
    half_lat_disp = abs(model_curvature) * lookahead * lookahead * 0.5
    plan_share = _PLAN_SHARE(half_lat_disp) # up to 50% plan y vs curvature parabola in sharp curves
    x2 = x * x
    error = np.clip(center - ((1 - plan_share) * model_curvature * x2 * 0.5 + plan_share * plan_x), -1.0, 1.0)
    wx2 = weight * x2
    dk = float(2.0 * np.dot(wx2, error) / np.dot(wx2, x2))

    # A model planning to end up further from its usual spot in the lane than the plant is now is likely going around something
    hw_now = clip(float(lines[2, 0] - lines[1, 0]), LANE_WIDTH_CLIP[0], LANE_WIDTH_CLIP[1]) * 0.5 if both_confident else self.lane_width.x * 0.5
    center_now = (l_prob * (float(lines[1, 0]) + hw_now) + r_prob * (float(lines[2, 0]) - hw_now)) / (l_prob + r_prob)
    plan_y = interp(lookahead, plan_x_arr, plan_y_arr)
    offset = plan_y - interp(lookahead, x, center)
    if gone[0] > 0.5 and gone[1] > 0.5:  # both lines gone: turns, intersections, relearn ideal model position
      self.usual_offset.initialized = False
    usual = self.usual_offset.x if self.usual_offset.initialized else offset
    swerve = abs(offset - usual) - 0.25 * half_lat_disp
    away = swerve - abs(-center_now - usual)
    lane_curvature = 2.0 * _fit_quad_a(x, center)
    inside_curve = abs(lane_curvature) * lookahead * lookahead * 0.5 > 0.1 and (offset - usual) * lane_curvature > 0
    self.since_turning = 0.0 if half_lat_disp > 0.5 else self.since_turning + DT_MDL
    if inside_curve:
      self.going_around = False
    elif away > YIELD[0] and self.since_turning > 2.0:
      self.going_around = True
    elif swerve < YIELD[0] / 2:
      self.going_around = False
    self.usual_offset.update_alpha(20.0 if self.going_around else 10.0)
    self.usual_offset.update(offset)

    if inside_curve:
      lane_trust *= _INSIDE_CURVE_TRUST(abs(offset) - abs(center_now) - 0.25 * half_lat_disp)
    else:
      lane_trust *= _GOING_AROUND_TRUST(swerve) if self.going_around else _AWAY_TRUST(away)

    if lane_trust < self.trust:
      dk = clip(dk, min(self.dk, 0.0), max(self.dk, 0.0))
    self.trust = lane_trust if lane_trust < self.trust else self.trust + (lane_trust - self.trust) * DT_MDL / (1.5 + DT_MDL)
    self.dk = dk
    return float(self.trust * dk)
