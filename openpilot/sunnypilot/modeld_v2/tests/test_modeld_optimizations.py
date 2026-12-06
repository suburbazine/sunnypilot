"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import os
import tempfile
import types
from unittest import mock

import numpy as np

from openpilot.cereal.services import QueueSize, SERVICE_LIST
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld.constants import ModelConstants as StockModelConstants, Plan as StockPlan
from openpilot.selfdrive.modeld.fill_model_msg import (
  POLY_PINV as STOCK_POLY_PINV,
  fill_lane_line_meta as stock_fill_lane_line_meta,
  fill_lane_line_meta_np as stock_fill_lane_line_meta_np,
  fill_xyz_poly as stock_fill_xyz_poly,
  fill_xyz_poly_arr as stock_fill_xyz_poly_arr,
)
from openpilot.selfdrive.modeld.parse_model_outputs import (
  Parser as StockParser,
  safe_exp as stock_safe_exp,
  sigmoid as stock_sigmoid,
  softmax as stock_softmax,
)
from openpilot.sunnypilot.modeld_v2 import helpers as v2_helpers
from openpilot.sunnypilot.modeld_v2.blendful import (
  LANE_WIDTH_CLIP,
  LANE_WIDTH_DEFAULT,
  LINE_STD,
  LOOKAHEAD_TIME,
  MIN_LOOKAHEAD,
  MIN_SPEED,
  POINT_STD,
  X_IDXS as BLENDFUL_X_IDXS,
  YIELD,
  Blendful,
  _fit_quad_a,
)
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants, Plan
from openpilot.sunnypilot.modeld_v2.fill_model_msg import (
  POLY_PINV,
  fill_lane_line_meta,
  fill_lane_line_meta_np,
  fill_xyz_poly,
  fill_xyz_poly_arr,
  fill_xyzt,
)
from openpilot.sunnypilot.modeld_v2.frame_fusion import _Blobs, _fused_cache_stamp
from openpilot.sunnypilot.modeld_v2.parse_model_outputs import Parser, _infer_mhp, safe_exp, sigmoid, softmax
from openpilot.sunnypilot.models.helpers import plan_x_idxs_helper
from openpilot.sunnypilot.selfdrive.controls.lib.relc import RoadEdgeLaneChangeController


class _DummyBuilder:
  pass


def _ref_plan_x_idxs_helper(constants, plan, model_output) -> list[float]:
  line_t_idxs = [np.nan] * constants.IDX_N
  line_t_idxs[0] = 0.0
  plan_x = model_output['plan'][0, :, plan.POSITION][:, 0].tolist()
  for xidx in range(1, constants.IDX_N):
    tidx = 0
    while tidx < constants.IDX_N - 1 and plan_x[tidx + 1] < constants.X_IDXS[xidx]:
      tidx += 1
    if tidx == constants.IDX_N - 1:
      line_t_idxs[xidx] = constants.T_IDXS[constants.IDX_N - 1]
      break
    current_x_val = plan_x[tidx]
    next_x_val = plan_x[tidx + 1]
    p = (constants.X_IDXS[xidx] - current_x_val) / (next_x_val - current_x_val) if abs(
      next_x_val - current_x_val) > 1e-9 else float('nan')
    line_t_idxs[xidx] = p * constants.T_IDXS[tidx + 1] + (1 - p) * constants.T_IDXS[tidx]
  return line_t_idxs


def _ref_safe_exp(x, out=None):
  return np.exp(np.clip(x, -np.inf, 11), out=out)


def _ref_sigmoid(x):
  return 1. / (1. + _ref_safe_exp(-x))


def _ref_softmax(x, axis=-1):
  x = x.copy()
  x -= np.max(x, axis=axis, keepdims=True)
  if x.dtype == np.float32 or x.dtype == np.float64:
    _ref_safe_exp(x, out=x)
  else:
    x = _ref_safe_exp(x)
  x /= np.sum(x, axis=axis, keepdims=True)
  return x


def _ref_parse_mdn(raw: np.ndarray, out_shape: tuple[int, ...], in_N: int, out_N: int) -> tuple[np.ndarray, np.ndarray]:
  raw = raw.copy().reshape((raw.shape[0], max(in_N, 1), -1))
  n_values = (raw.shape[2] - out_N) // 2
  pred_mu = raw[:, :, :n_values]
  pred_std = _ref_safe_exp(raw[:, :, n_values:2 * n_values])

  if in_N > 1 and out_N > 0:
    weights = np.zeros((raw.shape[0], in_N, out_N), dtype=raw.dtype)
    for i in range(out_N):
      weights[:, :, i - out_N] = _ref_softmax(raw[:, :, i - out_N], axis=-1)
    if out_N == 1:
      for fidx in range(weights.shape[0]):
        idxs = np.argsort(weights[fidx][:, 0])[::-1]
        weights[fidx] = weights[fidx][idxs]
        pred_mu[fidx] = pred_mu[fidx][idxs]
        pred_std[fidx] = pred_std[fidx][idxs]
    pred_mu_final = np.zeros((raw.shape[0], out_N, n_values), dtype=raw.dtype)
    pred_std_final = np.zeros((raw.shape[0], out_N, n_values), dtype=raw.dtype)
    for fidx in range(weights.shape[0]):
      for hidx in range(out_N):
        idxs = np.argsort(weights[fidx, :, hidx])[::-1]
        pred_mu_final[fidx, hidx] = pred_mu[fidx, idxs[0]]
        pred_std_final[fidx, hidx] = pred_std[fidx, idxs[0]]
  else:
    pred_mu_final = pred_mu
    pred_std_final = pred_std

  if out_N > 1 or (in_N > 1 and out_N == 0):
    n_selections = out_N if out_N > 1 else in_N
    final_shape = (raw.shape[0], n_selections) + out_shape
  else:
    final_shape = (raw.shape[0],) + out_shape
  return pred_mu_final.reshape(final_shape), pred_std_final.reshape(final_shape)


class _RefBlendful:
  """Original reference Blendful using np.polyfit SVD and np.interp for parity testing."""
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
    self.dk = 0.0
    self.l_prob = 0.0
    self.r_prob = 0.0
    self.model_curvature = 0.0
    self.smooth = 0.0
    self.curvature = 0.0

  def update(self, model_output, v_ego, active, model_curvature, enabled=True):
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
    target = self.smooth = self.smooth + (target - self.smooth) * DT_MDL / (
      DT_MDL + np.interp(abs(model_curvature) * v_ego ** 2, [0.18, 0.53], [0.5, 0.0]))
    build = 0.5 / max(v_ego, 1.0) ** 2 * DT_MDL
    release = (0.5 if fading else 2.0) / max(v_ego, 1.0) ** 2 * DT_MDL
    k = self.curvature
    self.curvature = float(np.clip(target, max(k - release, -build) if k > 0 else k - build,
                                   min(k + release, build) if k < 0 else k + build))
    return self.curvature

  def _target(self, model_output, v_ego, model_curvature):
    lookahead = max(v_ego * LOOKAHEAD_TIME, MIN_LOOKAHEAD)
    lines = model_output['lane_lines'][0, :, :, 0]
    stds = model_output['lane_lines_stds'][0, :, :, 0]
    lone_weight = np.interp(abs(model_curvature) * v_ego ** 2, [0.18, 0.53], [0.5, 1.0])
    probs = self.line_probs.update(model_output['lane_lines_prob'][0, 1::2][1:3])
    absent = (probs < 0.3) & (lone_weight > 0.5)
    gone = self.line_gone.update((model_output['lane_lines_prob'][0, 1::2][1:3] < 0.3).astype(float))
    missing = np.where(absent, 1.0, gone)
    dropping = bool(np.any((probs < 0.6 * self.line_probs_slow.update(model_output['lane_lines_prob'][0, 1::2][1:3])) & ~absent))
    l_prob = float(probs[0] * np.interp(np.interp(0.5 * lookahead, BLENDFUL_X_IDXS, stds[1]), LINE_STD, [1.0, 0.0]))
    r_prob = float(probs[1] * np.interp(np.interp(0.5 * lookahead, BLENDFUL_X_IDXS, stds[2]), LINE_STD, [1.0, 0.0]))
    self.l_prob, self.r_prob = l_prob, r_prob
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
    if l_prob + r_prob <= 0.0:
      self.trust = min(self.trust, lane_trust)
      return float(self.trust * self.dk)

    win = (BLENDFUL_X_IDXS >= 0.5 * lookahead) & (BLENDFUL_X_IDXS <= 1.5 * lookahead)
    x = BLENDFUL_X_IDXS[win]
    half_width = self.lane_width.x / 2
    if l_prob * r_prob > 0.5:
      width = np.interp(lookahead, BLENDFUL_X_IDXS, lines[2]) - np.interp(lookahead, BLENDFUL_X_IDXS, lines[1])
      self.lane_width.update(float(np.clip(width, *LANE_WIDTH_CLIP)))
      half_width = np.clip(lines[2, win] - lines[1, win], *LANE_WIDTH_CLIP) / 2
    l_var = stds[1, win] ** 2 / max(l_prob, 1e-4)
    r_var = stds[2, win] ** 2 / max(r_prob, 1e-4)
    center = (r_var * (lines[1, win] + half_width) + l_var * (lines[2, win] - half_width)) / (l_var + r_var)
    weight = 1.0 / (l_var * r_var / (l_var + r_var) + POINT_STD ** 2)

    plan_x = np.interp(x, model_output['plan'][0, :, 0], model_output['plan'][0, :, 1])
    plan_share = np.interp(abs(model_curvature) * lookahead ** 2 / 2, [0.5, 2.0], [0.3, 0.5])
    error = np.clip(center - ((1 - plan_share) * model_curvature * x ** 2 / 2 + plan_share * plan_x), -1.0, 1.0)
    dk = 2.0 * np.sum(weight * error * x ** 2) / np.sum(weight * x ** 4)

    hw_now = np.clip(lines[2, 0] - lines[1, 0], *LANE_WIDTH_CLIP) / 2 if l_prob * r_prob > 0.5 else self.lane_width.x / 2
    center_now = (l_prob * (lines[1, 0] + hw_now) + r_prob * (lines[2, 0] - hw_now)) / (l_prob + r_prob)
    plan_y = np.interp(lookahead, model_output['plan'][0, :, 0], model_output['plan'][0, :, 1])
    offset = plan_y - np.interp(lookahead, x, center)
    if min(gone) > 0.5:
      self.usual_offset.initialized = False
    usual = self.usual_offset.x if self.usual_offset.initialized else offset
    swerve = abs(offset - usual) - 0.25 * abs(model_curvature) * lookahead ** 2 / 2
    away = swerve - abs(-center_now - usual)
    lane_curvature = 2.0 * np.polyfit(x, center, 2)[0]
    inside_curve = abs(lane_curvature) * lookahead ** 2 / 2 > 0.1 and (offset - usual) * lane_curvature > 0
    self.since_turning = 0.0 if abs(model_curvature) * lookahead ** 2 / 2 > 0.5 else self.since_turning + DT_MDL
    if inside_curve:
      self.going_around = False
    elif away > YIELD[0] and self.since_turning > 2.0:
      self.going_around = True
    elif swerve < YIELD[0] / 2:
      self.going_around = False
    self.usual_offset.update_alpha(20.0 if self.going_around else 10.0)
    self.usual_offset.update(offset)

    if inside_curve:
      lane_trust *= np.interp(abs(offset) - abs(center_now) - 0.25 * abs(model_curvature) * lookahead ** 2 / 2, (0.5, 1.0), [1.0, 0.0])
    else:
      lane_trust *= np.interp(swerve, (YIELD[0] / 2, YIELD[0]), [1.0, 0.0]) if self.going_around else np.interp(away, YIELD, [1.0, 0.0])

    if lane_trust < self.trust:
      dk = float(np.clip(dk, min(self.dk, 0.0), max(self.dk, 0.0)))
    self.trust = lane_trust if lane_trust < self.trust else self.trust + (lane_trust - self.trust) * DT_MDL / (1.5 + DT_MDL)
    self.dk = dk
    return float(self.trust * dk)


class TestModeldOptimizationsParity(OpenpilotTestCase):
  def test_fill_xyz_poly_pinv_parity(self):
    assert POLY_PINV.shape == (ModelConstants.POLY_PATH_DEGREE + 1, ModelConstants.IDX_N)
    np.testing.assert_array_equal(POLY_PINV, STOCK_POLY_PINV)

    rng = np.random.default_rng(123)
    for dtype in (np.float32, np.float64):
      for _ in range(100):
        xyz = (rng.standard_normal((ModelConstants.IDX_N, 3)) * 20.0).astype(dtype)
        ref = np.polynomial.polynomial.polyfit(ModelConstants.T_IDXS, xyz, deg=ModelConstants.POLY_PATH_DEGREE)

        b_v2 = _DummyBuilder()
        fill_xyz_poly(b_v2, ModelConstants.POLY_PATH_DEGREE, xyz[:, 0], xyz[:, 1], xyz[:, 2])
        b_v2_arr = _DummyBuilder()
        fill_xyz_poly_arr(b_v2_arr, ModelConstants.POLY_PATH_DEGREE, xyz)
        b_stock = _DummyBuilder()
        stock_fill_xyz_poly(b_stock, StockModelConstants.POLY_PATH_DEGREE, xyz[:, 0], xyz[:, 1], xyz[:, 2])
        b_stock_arr = _DummyBuilder()
        stock_fill_xyz_poly_arr(b_stock_arr, StockModelConstants.POLY_PATH_DEGREE, xyz)

        for b in (b_v2, b_v2_arr, b_stock, b_stock_arr):
          got = np.column_stack([b.xCoefficients, b.yCoefficients, b.zCoefficients])
          assert np.max(np.abs(got - ref)) <= 1e-13

    # Non-default degree fallback
    xyz = rng.standard_normal((ModelConstants.IDX_N, 3))
    ref_deg2 = np.polynomial.polynomial.polyfit(ModelConstants.T_IDXS, xyz, deg=2)
    b_deg2 = _DummyBuilder()
    fill_xyz_poly(b_deg2, 2, xyz[:, 0], xyz[:, 1], xyz[:, 2])
    got_deg2 = np.column_stack([b_deg2.xCoefficients, b_deg2.yCoefficients, b_deg2.zCoefficients])
    assert np.max(np.abs(got_deg2 - ref_deg2)) <= 1e-13

  def test_fill_xyzt_accepts_list_directly(self):
    y = np.linspace(-1.0, 1.0, ModelConstants.IDX_N, dtype=np.float32)
    z = np.linspace(0.0, 2.0, ModelConstants.IDX_N, dtype=np.float32)
    b_list = _DummyBuilder()
    b_arr = _DummyBuilder()
    fill_xyzt(b_list, ModelConstants.T_IDXS, ModelConstants.X_IDXS, y, z)
    fill_xyzt(b_arr, ModelConstants.T_IDXS, np.array(ModelConstants.X_IDXS), y, z)
    assert b_list.x == b_arr.x
    assert b_list.y == b_arr.y
    assert b_list.z == b_arr.z

  def test_fill_lane_line_meta_np_parity(self):
    rng = np.random.default_rng(7)
    lane_lines = rng.standard_normal((1, 4, ModelConstants.IDX_N, 2)).astype(np.float32)
    lane_probs = rng.random((1, 8)).astype(np.float32)

    mock_ll = [types.SimpleNamespace(y=lane_lines[0, i, :, 0].tolist()) for i in range(4)]
    mock_probs = lane_probs[0, 1::2].tolist()

    for fn_capnp, fn_np in ((fill_lane_line_meta, fill_lane_line_meta_np),
                            (stock_fill_lane_line_meta, stock_fill_lane_line_meta_np)):
      b_ref = _DummyBuilder()
      b_got = _DummyBuilder()
      fn_capnp(b_ref, mock_ll, mock_probs)
      fn_np(b_got, lane_lines[0], lane_probs[0])
      assert b_got.leftY == b_ref.leftY
      assert b_got.leftProb == b_ref.leftProb
      assert b_got.rightY == b_ref.rightY
      assert b_got.rightProb == b_ref.rightProb

  def test_plan_x_idxs_helper_parity(self):
    rng = np.random.default_rng(99)
    cases = [
      np.linspace(0.0, 220.0, ModelConstants.IDX_N, dtype=np.float32),  # exceeds 192m
      np.linspace(0.0, 80.0, ModelConstants.IDX_N, dtype=np.float32),   # stops short
      np.zeros(ModelConstants.IDX_N, dtype=np.float32),                 # stationary (dx == 0)
      np.array(ModelConstants.X_IDXS, dtype=np.float32),                # exact knot hits
      np.linspace(-2.0, 150.0, ModelConstants.IDX_N, dtype=np.float32), # negative start
    ]
    # Add random monotonic, non-monotonic, and NaN cases
    for _ in range(50):
      cases.append(np.cumsum(rng.uniform(0.0, 10.0, ModelConstants.IDX_N)).astype(np.float32))
      cases.append(rng.uniform(-5.0, 210.0, ModelConstants.IDX_N).astype(np.float32))
    nan_case = np.linspace(0.0, 150.0, ModelConstants.IDX_N, dtype=np.float32)
    nan_case[10] = np.nan
    cases.append(nan_case)

    for px in cases:
      plan = np.zeros((1, ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH), dtype=np.float32)
      plan[0, :, 0] = px
      out = {'plan': plan}
      ref = _ref_plan_x_idxs_helper(ModelConstants, Plan, out)
      got = plan_x_idxs_helper(ModelConstants, Plan, out)
      assert len(got) == len(ref)
      for a, b in zip(got, ref, strict=True):
        if np.isnan(b):
          assert np.isnan(a)
        else:
          assert a == b

  def test_parse_model_outputs_primitives_parity(self):
    rng = np.random.default_rng(11)
    for dt in (np.float16, np.float32, np.float64):
      vals = np.concatenate([
        rng.standard_normal(64) * 5.0,
        np.array([-30.0, -11.0, 0.0, 11.0, 25.0, -np.inf, np.nan]),
      ]).astype(dt).reshape(1, -1)

      for se_fn, sig_fn, sm_fn in ((safe_exp, sigmoid, softmax),
                                   (stock_safe_exp, stock_sigmoid, stock_softmax)):
        got_se = se_fn(vals)
        ref_se = _ref_safe_exp(vals)
        assert got_se.dtype == ref_se.dtype
        np.testing.assert_allclose(got_se, ref_se, rtol=1e-6, atol=1e-6, equal_nan=True)

        vals_orig = vals.copy()
        got_sig = sig_fn(vals)
        ref_sig = _ref_sigmoid(vals_orig)
        np.testing.assert_array_equal(vals[~np.isnan(vals)], vals_orig[~np.isnan(vals_orig)])
        assert got_sig.dtype == ref_sig.dtype
        np.testing.assert_allclose(got_sig, ref_sig, rtol=1e-6, atol=1e-6, equal_nan=True)

        finite_vals = (rng.standard_normal((2, 4, 8)) * 4.0).astype(dt)
        ref_sm = _ref_softmax(finite_vals, axis=-1)
        got_sm = sm_fn(finite_vals.copy(), axis=-1)
        assert got_sm.dtype == ref_sm.dtype
        np.testing.assert_allclose(got_sm, ref_sm, rtol=1e-5, atol=1e-6)

  def test_parse_model_outputs_mdn_parity(self):
    rng = np.random.default_rng(42)
    v2_parser = Parser()
    stock_parser = StockParser()

    for batch in (1, 3):
      plan_mhp_raw = rng.standard_normal((batch, 4955)).astype(np.float32)
      plan_single_raw = rng.standard_normal((batch, 990)).astype(np.float32)
      lead_mhp_raw = rng.standard_normal((batch, 102)).astype(np.float32)
      lane_raw = rng.standard_normal((batch, 4 * 33 * 2 * 2)).astype(np.float32)
      edge_raw = rng.standard_normal((batch, 2 * 33 * 2 * 2)).astype(np.float32)
      pose_raw = rng.standard_normal((batch, 12)).astype(np.float32)
      wide_raw = rng.standard_normal((batch, 6)).astype(np.float32)
      meta_raw = rng.standard_normal((batch, 55)).astype(np.float32)
      desire_state_raw = rng.standard_normal((batch, 8)).astype(np.float32)
      desire_pred_raw = rng.standard_normal((batch, 32)).astype(np.float32)
      lead_prob_raw = rng.standard_normal((batch, 3)).astype(np.float32)
      ll_prob_raw = rng.standard_normal((batch, 8)).astype(np.float32)

      # v2 MHP plan + MHP lead + non-MHP heads
      v2_in = {
        'plan': plan_mhp_raw.copy(),
        'lead': lead_mhp_raw.copy(),
        'lane_lines': lane_raw.copy(),
        'road_edges': edge_raw.copy(),
        'pose': pose_raw.copy(),
        'road_transform': pose_raw.copy(),
        'wide_from_device_euler': wide_raw.copy(),
        'meta': meta_raw.copy(),
        'desire_state': desire_state_raw.copy(),
        'desire_pred': desire_pred_raw.copy(),
        'lead_prob': lead_prob_raw.copy(),
        'lane_lines_prob': ll_prob_raw.copy(),
      }
      v2_out = v2_parser.parse_outputs(v2_in)
      ref_plan, ref_plan_std = _ref_parse_mdn(plan_mhp_raw, (33, 15), 5, 1)
      ref_lead, ref_lead_std = _ref_parse_mdn(lead_mhp_raw, (6, 4), 2, 3)
      ref_pose, ref_pose_std = _ref_parse_mdn(pose_raw, (6,), 1, 0)

      np.testing.assert_allclose(v2_out['plan'], ref_plan, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(v2_out['plan_stds'], ref_plan_std, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(v2_out['lead'], ref_lead, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(v2_out['lead_stds'], ref_lead_std, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(v2_out['pose'], ref_pose, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(v2_out['pose_stds'], ref_pose_std, rtol=1e-6, atol=1e-6)

      # Verify MHP cache populated
      assert ('plan', 4955, (33, 15)) in v2_parser._mhp_cache
      assert ('lead', 102, (6, 4)) in v2_parser._mhp_cache

      # Stock parser parity
      stock_in = {
        'plan': plan_single_raw.copy(),
        'lead': lead_mhp_raw.copy(),
        'lane_lines': lane_raw.copy(),
        'road_edges': edge_raw.copy(),
        'pose': pose_raw.copy(),
        'road_transform': pose_raw.copy(),
        'wide_from_device_euler': wide_raw.copy(),
        'meta': meta_raw.copy(),
        'desire_state': desire_state_raw.copy(),
        'desire_pred': desire_pred_raw.copy(),
        'lead_prob': lead_prob_raw.copy(),
        'lane_lines_prob': ll_prob_raw.copy(),
      }
      stock_out = stock_parser.parse_outputs(stock_in)
      ref_splan, ref_splan_std = _ref_parse_mdn(plan_single_raw, (33, 15), 1, 0)
      np.testing.assert_allclose(stock_out['plan'], ref_splan, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(stock_out['plan_stds'], ref_splan_std, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(stock_out['lead'], ref_lead, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(stock_out['lead_stds'], ref_lead_std, rtol=1e-6, atol=1e-6)

    # MHP without weights (in_N > 1, out_N == 0) preserves *_hypotheses
    mhp_no_w = rng.standard_normal((1, 3 * 2 * 6)).astype(np.float32)
    outs_nw = {'pose': mhp_no_w.copy()}
    v2_parser.parse_mdn('pose', outs_nw, out_shape=(6,), in_N=3, out_N=0)
    assert 'pose_hypotheses' in outs_nw and 'pose_stds_hypotheses' in outs_nw
    assert outs_nw['pose'].shape == (1, 3, 6)
    assert _infer_mhp(4955, 495) == (5, 1)

  def test_blendful_quadratic_and_trajectory_parity(self):
    rng = np.random.default_rng(2026)
    # 1. Direct _fit_quad_a vs np.polyfit(x, center, 2)[0]
    for v_ego in np.linspace(5.0, 50.0, 50):
      lookahead = max(float(v_ego) * LOOKAHEAD_TIME, MIN_LOOKAHEAD)
      win = (BLENDFUL_X_IDXS >= 0.5 * lookahead) & (BLENDFUL_X_IDXS <= 1.5 * lookahead)
      x = BLENDFUL_X_IDXS[win]
      for _ in range(4):
        k = rng.uniform(-0.02, 0.02)
        y = 0.5 * k * x ** 2 + rng.uniform(-0.1, 0.1) * x + rng.uniform(-1.0, 1.0) + rng.normal(0.0, 0.05, size=len(x))
        ref_a = float(np.polyfit(x, y, 2)[0])
        got_a = _fit_quad_a(x, y)
        assert abs(got_a - ref_a) <= 1e-13, f"v={v_ego} diff={abs(got_a - ref_a)}"

    # 2. Full stateful multi-regime trajectory parity
    bf = Blendful()
    ref = _RefBlendful()

    def make_frame(center, plan_off, k, probs, stds, width=3.5):
      road = k * BLENDFUL_X_IDXS ** 2 / 2
      lines = np.zeros((1, 4, 33, 2), dtype=np.float32)
      lane_stds = np.ones((1, 4, 33, 2), dtype=np.float32)
      for i, off in enumerate((-1.5 * width, -width / 2, width / 2, 1.5 * width)):
        lines[0, i, :, 0] = road + center + off
      lane_stds[0, 1, :, 0], lane_stds[0, 2, :, 0] = stds
      lane_probs = np.zeros((1, 8), dtype=np.float32)
      lane_probs[0, 3], lane_probs[0, 5] = probs
      path = np.zeros((1, 33, 3), dtype=np.float32)
      path[0, :, 0] = BLENDFUL_X_IDXS
      path[0, :, 1] = road + plan_off * np.clip(BLENDFUL_X_IDXS / 10, 0, 1)
      return {'lane_lines': lines, 'lane_lines_stds': lane_stds, 'lane_lines_prob': lane_probs, 'plan': path}

    regimes = [
      (60, 22.0, True, 0.0, 0.4, 0.0, (0.9, 0.9), (0.12, 0.14), True),
      (60, 18.0, True, 0.004, -0.3, 0.25, (0.9, 0.1), (0.15, 0.3), True),
      (60, 25.0, True, 0.001, 0.1, 0.8, (0.85, 0.85), (0.1, 0.1), True),
      (40, 25.0, True, -0.008, 0.2, -0.3, (0.9, 0.9), (0.2, 0.2), True),
      (20, 4.0, True, 0.0, 0.3, 0.0, (0.9, 0.9), (0.1, 0.1), True),
      (5, 20.0, True, 0.0, 0.3, 0.0, (0.9, 0.9), (0.1, 0.1), False),
    ]
    for steps, v, active, k, center, plan_off, probs, stds, enabled in regimes:
      f = make_frame(center, plan_off, k, probs, stds)
      for _ in range(steps):
        got_c = bf.update(f, v, active, k, enabled=enabled)
        ref_c = ref.update(f, v, active, k, enabled=enabled)
        assert abs(got_c - ref_c) <= 1e-12
        assert abs(bf.trust - ref.trust) <= 1e-12
        assert abs(bf.dk - ref.dk) <= 1e-12
        assert abs(bf.l_prob - ref.l_prob) <= 1e-12
        assert abs(bf.r_prob - ref.r_prob) <= 1e-12
        assert bf.going_around == ref.going_around
        assert abs(bf.lane_width.x - ref.lane_width.x) <= 1e-12

  def test_relc_update_from_outputs_parity(self):
    with mock.patch("openpilot.sunnypilot.selfdrive.controls.lib.relc.Params"):
      c_ref = RoadEdgeLaneChangeController()
      c_got = RoadEdgeLaneChangeController()
    c_ref.enabled = c_got.enabled = True
    c_ref._params_thread_started = c_got._params_thread_started = True

    rng = np.random.default_rng(5)
    for step in range(80):
      re_stds = np.zeros((1, 2, 33, 2), dtype=np.float32)
      re_stds[0, 0, 0, 0] = 0.1 if step < 40 else 0.9
      re_stds[0, 1, 0, 0] = 0.9 if step < 25 else 0.15
      ll_prob = np.full((1, 8), 0.8, dtype=np.float32)
      ll_prob[0, 1] = 0.05 if step < 40 else 0.8
      ll_prob[0, 7] = 0.05 if step >= 25 else 0.8
      re_pts = np.zeros((1, 2, 33, 2), dtype=np.float32)
      re_pts[0, 0, 0, 0] = -2.2
      re_pts[0, 1, 0, 0] = 2.4
      v_ego = 20.0 if step != 60 else 2.0
      net_out = {'road_edges_stds': re_stds, 'lane_lines_prob': ll_prob, 'road_edges': re_pts}

      mock_edges = [types.SimpleNamespace(y=re_pts[0, 0, :, 0].tolist()),
                    types.SimpleNamespace(y=re_pts[0, 1, :, 0].tolist())]
      c_ref.update(re_stds[0, :, 0, 0].tolist(), ll_prob[0, 1::2].tolist(), v_ego, mock_edges)
      got_l, got_r = c_got.update_from_outputs(net_out, v_ego)
      assert (got_l, got_r) == (c_ref.left_edge_detected, c_ref.right_edge_detected)
      assert c_got.left_edge_timer == c_ref.left_edge_timer
      assert c_got.right_edge_timer == c_ref.right_edge_timer

  def test_cache_stamps_and_invalidation(self):
    with tempfile.TemporaryDirectory() as tmp:
      warp_p = os.path.join(tmp, "warp.pkl")
      light_p = os.path.join(tmp, "light.pkl")
      with open(warp_p, "wb") as f:
        f.write(b"warp_v1")
      with open(light_p, "wb") as f:
        f.write(b"light_v1")

      # Legacy model -> empty stamp
      assert _fused_cache_stamp(warp_p, light_p, {"metadata": {}}) == ""

      # Native without light_img -> matches _parts_digest with source_paths
      extras_no_light = {"input_specs": {"new_img": ((2, 6, 128, 256), "|u1", "QCOM")}}
      s1 = _fused_cache_stamp(warp_p, light_p, extras_no_light)
      source_paths = (os.path.abspath(v2_helpers.__file__).replace("helpers.py", "frame_fusion.py"), warp_p)
      d1 = v2_helpers._parts_digest({"run": ({}, _Blobs(b"abc", source_paths=source_paths))})
      assert s1 == d1 and len(s1) == 64

      # Modifying warp invalidates stamp
      with open(warp_p, "wb") as f:
        f.write(b"warp_v2_longer")
      assert _fused_cache_stamp(warp_p, light_p, extras_no_light) != s1

      # Native with light_img -> modifying lightwarp invalidates stamp
      extras_light = {"input_specs": {"new_img": (), "light_img": ()}}
      sl1 = _fused_cache_stamp(warp_p, light_p, extras_light)
      with open(light_p, "wb") as f:
        f.write(b"light_v2_longer")
      assert _fused_cache_stamp(warp_p, light_p, extras_light) != sl1

      # tinygrad_identity fast stamp invalidates on .py edit
      fake_tg = os.path.join(tmp, "tinygrad")
      os.makedirs(fake_tg)
      init_py = os.path.join(fake_tg, "__init__.py")
      with open(init_py, "wb") as f:
        f.write(b"# v1\n")
      fake_mod = types.SimpleNamespace(__file__=init_py)
      with mock.patch.dict("sys.modules", {"tinygrad": fake_mod}):
        v2_helpers.tinygrad_identity.cache_clear()
        id1 = v2_helpers.tinygrad_identity()
        with open(init_py, "wb") as f:
          f.write(b"# v2 modified\n")
        v2_helpers.tinygrad_identity.cache_clear()
        id2 = v2_helpers.tinygrad_identity()
        assert id1 != id2
      v2_helpers.tinygrad_identity.cache_clear()

  def test_model_data_v2_sp_queue_size(self):
    assert SERVICE_LIST["modelDataV2SP"].queue_size == QueueSize.SMALL

  def test_scalar_desire_rising_edge_parity(self):
    desire_len = ModelConstants.DESIRE_LEN
    prev_ref = np.zeros(desire_len, dtype=np.float32)
    dst_ref = np.zeros(desire_len, dtype=np.float32)

    prev_opt = np.zeros(desire_len, dtype=np.float32)
    dst_opt = np.zeros(desire_len, dtype=np.float32)
    prev_idx = 0
    pulse_idx = 0

    seq = [0, 0, 1, 1, 1, 0, 2, 3, 3, 0, 0, 7, 7, -1, 8, 0, 4, 0]
    for desire in seq:
      vec = np.zeros(desire_len, dtype=np.float32)
      if 0 <= desire < desire_len:
        vec[desire] = 1.0
      vec[0] = 0.0
      dst_ref[:] = np.where(vec - prev_ref > .99, vec, 0)
      prev_ref[:] = vec

      if pulse_idx:
        dst_opt[pulse_idx] = 0.0
        pulse_idx = 0
      d = desire if 0 < desire < desire_len else 0
      if d != prev_idx:
        if prev_idx:
          prev_opt[prev_idx] = 0.0
        if d:
          dst_opt[d] = 1.0
          pulse_idx = d
          prev_opt[d] = 1.0
        prev_idx = d

      np.testing.assert_array_equal(dst_opt, dst_ref)
      np.testing.assert_array_equal(prev_opt, prev_ref)
