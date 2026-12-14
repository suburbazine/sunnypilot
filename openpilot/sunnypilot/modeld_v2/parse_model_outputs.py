import functools
import math
import numpy as np
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants

_PLAN_SHAPE = (ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH)
_LANE_LINES_SHAPE = (ModelConstants.NUM_LANE_LINES, ModelConstants.IDX_N, ModelConstants.LANE_LINES_WIDTH)
_ROAD_EDGES_SHAPE = (ModelConstants.NUM_ROAD_EDGES, ModelConstants.IDX_N, ModelConstants.LANE_LINES_WIDTH)
_POSE_SHAPE = (ModelConstants.POSE_WIDTH,)
_WIDE_FROM_DEVICE_SHAPE = (ModelConstants.WIDE_FROM_DEVICE_WIDTH,)
_LEAD_SHAPE = (ModelConstants.LEAD_TRAJ_LEN, ModelConstants.LEAD_WIDTH)
_LEAD_MHP_SIZE = ModelConstants.LEAD_MHP_N * (2 * math.prod(_LEAD_SHAPE) + ModelConstants.LEAD_MHP_SELECTION)
_LEAD_NON_MHP_SHAPE = (ModelConstants.LEAD_MHP_SELECTION, *_LEAD_SHAPE)
_LAT_PLANNER_SOLUTION_SHAPE = (ModelConstants.IDX_N, ModelConstants.LAT_PLANNER_SOLUTION_WIDTH)
_DESIRED_CURV_SHAPE = (ModelConstants.DESIRED_CURV_WIDTH,)
_ACTION_SHAPE = (ModelConstants.ACTION_WIDTH,)
_DESIRE_STATE_SHAPE = (ModelConstants.DESIRE_PRED_WIDTH,)
_DESIRE_PRED_SHAPE = (ModelConstants.DESIRE_PRED_LEN, ModelConstants.DESIRE_PRED_WIDTH)


def safe_exp(x, out=None):
  # -11 is around 10**14, more causes float16 overflow
  if out is not None:
    np.minimum(x, 11, out=out)
    return np.exp(out, out=out)
  tmp = np.minimum(x, 11)
  if isinstance(tmp, np.ndarray) and tmp.dtype.kind == 'f':
    return np.exp(tmp, out=tmp)
  return np.exp(tmp)


def sigmoid(x):
  if isinstance(x, np.ndarray) and (x.dtype == np.float32 or x.dtype == np.float64):
    out = np.negative(x)
    np.minimum(out, 11, out=out)
    np.exp(out, out=out)
    out += 1.0
    np.reciprocal(out, out=out)
    return out
  return 1. / (1. + safe_exp(-x))


def softmax(x, axis=-1):
  x -= x.max(axis=axis, keepdims=True)
  if x.dtype == np.float32 or x.dtype == np.float64:
    np.exp(x, out=x)
  else:
    x = safe_exp(x)
  x /= x.sum(axis=axis, keepdims=True)
  return x


@functools.lru_cache(maxsize=64)
def _infer_mhp(slice_size: int, prod_out_shape: int, max_in_n: int = 16, max_out_n: int = 6) -> tuple[int, int]:
  for out_n in range(max_out_n + 1):
    per = 2 * prod_out_shape + out_n
    if per <= 0:
      continue
    if slice_size % per == 0:
      in_n = slice_size // per
      if 1 <= in_n <= max_in_n:
        return in_n, out_n
  return 1, 0  # single hypothesis, no weights — matches a non-MDN output


class Parser:
  def __init__(self, ignore_missing=False):
    self.ignore_missing = ignore_missing
    self._mhp_cache: dict[tuple[str, int, tuple[int, ...]], tuple[int, int]] = {}

  def check_missing(self, outs, name):
    if name not in outs and not self.ignore_missing:
      raise ValueError(f"Missing output {name}")
    return name not in outs

  def parse_categorical_crossentropy(self, name, outs, out_shape=None):
    if self.check_missing(outs, name):
      return
    raw = outs[name]
    if out_shape is not None:
      raw = raw.reshape((raw.shape[0],) + out_shape)
    outs[name] = softmax(raw, axis=-1)

  def parse_binary_crossentropy(self, name, outs):
    if self.check_missing(outs, name):
      return
    raw = outs[name]
    outs[name] = sigmoid(raw)

  def parse_mdn(self, name, outs, out_shape, in_N=0, out_N=0):
    if self.check_missing(outs, name):
      return
    raw = outs[name]

    if in_N == 0 and out_N == 0:
      cache_key = (name, raw.shape[1], out_shape)
      cached = self._mhp_cache.get(cache_key)
      if cached is None:
        cached = _infer_mhp(raw.shape[1], math.prod(out_shape))
        self._mhp_cache[cache_key] = cached
      in_N, out_N = cached

    batch = raw.shape[0]
    raw = raw.reshape((batch, in_N, -1))
    n_values = (raw.shape[2] - out_N) // 2

    if in_N > 1 and out_N > 0:
      if out_N == 1:
        if batch == 1:
          best = int(np.argmax(raw[0, :, -1]))
          pred_mu_final = raw[:, best, :n_values]
          pred_std_final = safe_exp(raw[:, best, n_values:2 * n_values])
        else:
          best = np.argmax(raw[:, :, -1], axis=1)
          bidx = np.arange(batch)
          pred_mu_final = raw[bidx, best, :n_values]
          pred_std_final = safe_exp(raw[bidx, best, n_values:2 * n_values])
      else:
        if batch == 1:
          best = np.argmax(raw[0, :, -out_N:], axis=0)
          pred_mu_final = raw[0, best, :n_values][np.newaxis]
          if out_N <= in_N:
            pred_std_final = safe_exp(raw[0, best, n_values:2 * n_values])[np.newaxis]
          else:
            pred_std = safe_exp(raw[0, :, n_values:2 * n_values])
            pred_std_final = pred_std[best][np.newaxis]
        else:
          best = np.argmax(raw[:, :, -out_N:], axis=1)
          bidx = np.arange(batch)[:, np.newaxis]
          pred_mu_final = raw[bidx, best, :n_values]
          if out_N <= in_N:
            pred_std_final = safe_exp(raw[bidx, best, n_values:2 * n_values])
          else:
            pred_std = safe_exp(raw[:, :, n_values:2 * n_values])
            pred_std_final = pred_std[bidx, best]
    elif in_N > 1 and out_N == 0:
      # MHP without weights: keep every hypothesis intact, surface them as
      # ``*_hypotheses`` and propagate the full multi-hypothesis tensor.
      pred_mu = raw[:, :, :n_values]
      pred_std = safe_exp(raw[:, :, n_values:2 * n_values])
      full_shape = (batch, in_N) + out_shape
      outs[name + '_hypotheses'] = pred_mu.reshape(full_shape)
      outs[name + '_stds_hypotheses'] = pred_std.reshape(full_shape)
      pred_mu_final = pred_mu
      pred_std_final = pred_std
    else:
      pred_mu_final = raw[:, :, :n_values]
      pred_std_final = safe_exp(raw[:, :, n_values:2 * n_values])

    if out_N > 1 or (in_N > 1 and out_N == 0):
      n_selections = out_N if out_N > 1 else in_N
      final_shape = (batch, n_selections) + out_shape
    else:
      final_shape = (batch,) + out_shape
    outs[name] = pred_mu_final.reshape(final_shape)
    outs[name + '_stds'] = pred_std_final.reshape(final_shape)

  def parse_outputs(self, outs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if 'plan' in outs:
      self.parse_mdn('plan', outs, out_shape=_PLAN_SHAPE)
    if 'planplus' in outs:
      self.parse_mdn('planplus', outs, out_shape=_PLAN_SHAPE)
    if 'lane_lines' in outs:
      self.parse_mdn('lane_lines', outs, out_shape=_LANE_LINES_SHAPE)
    if 'road_edges' in outs:
      self.parse_mdn('road_edges', outs, out_shape=_ROAD_EDGES_SHAPE)
    if 'pose' in outs:
      self.parse_mdn('pose', outs, out_shape=_POSE_SHAPE)
    if 'road_transform' in outs:
      self.parse_mdn('road_transform', outs, out_shape=_POSE_SHAPE)
    if 'sim_pose' in outs:
      self.parse_mdn('sim_pose', outs, out_shape=_POSE_SHAPE)
    if 'wide_from_device_euler' in outs:
      self.parse_mdn('wide_from_device_euler', outs, out_shape=_WIDE_FROM_DEVICE_SHAPE)
    if 'lead' in outs:
      if outs['lead'].shape[1] == _LEAD_MHP_SIZE:
        self.parse_mdn('lead', outs, out_shape=_LEAD_SHAPE, in_N=ModelConstants.LEAD_MHP_N, out_N=ModelConstants.LEAD_MHP_SELECTION)
      else:
        self.parse_mdn('lead', outs, out_shape=_LEAD_NON_MHP_SHAPE, in_N=1, out_N=0)
    if 'lat_planner_solution' in outs:
      self.parse_mdn('lat_planner_solution', outs, out_shape=_LAT_PLANNER_SOLUTION_SHAPE)
    if 'desired_curvature' in outs:
      self.parse_mdn('desired_curvature', outs, out_shape=_DESIRED_CURV_SHAPE)
    if 'action' in outs:
      self.parse_mdn('action', outs, out_shape=_ACTION_SHAPE)
    for k in ('lead_prob', 'lane_lines_prob', 'meta'):
      if k in outs:
        self.parse_binary_crossentropy(k, outs)
    if 'desire_state' in outs:
      self.parse_categorical_crossentropy('desire_state', outs, out_shape=_DESIRE_STATE_SHAPE)
    if 'desire_pred' in outs:
      self.parse_categorical_crossentropy('desire_pred', outs, out_shape=_DESIRE_PRED_SHAPE)
    return outs

  def parse_vision_outputs(self, outs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return self.parse_outputs(outs)

  def parse_policy_outputs(self, outs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return self.parse_outputs(outs)
