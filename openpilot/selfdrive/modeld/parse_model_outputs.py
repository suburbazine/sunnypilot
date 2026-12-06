import numpy as np
from openpilot.selfdrive.modeld.constants import ModelConstants

_POSE_SHAPE = (ModelConstants.POSE_WIDTH,)
_WIDE_FROM_DEVICE_SHAPE = (ModelConstants.WIDE_FROM_DEVICE_WIDTH,)
_LANE_LINES_SHAPE = (ModelConstants.NUM_LANE_LINES, ModelConstants.IDX_N, ModelConstants.LANE_LINES_WIDTH)
_ROAD_EDGES_SHAPE = (ModelConstants.NUM_ROAD_EDGES, ModelConstants.IDX_N, ModelConstants.LANE_LINES_WIDTH)
_DESIRE_PRED_SHAPE = (ModelConstants.DESIRE_PRED_LEN, ModelConstants.DESIRE_PRED_WIDTH)
_LEAD_MHP_SHAPE = (ModelConstants.LEAD_TRAJ_LEN, ModelConstants.LEAD_WIDTH)
_LEAD_NON_MHP_SHAPE = (ModelConstants.LEAD_MHP_SELECTION, ModelConstants.LEAD_TRAJ_LEN, ModelConstants.LEAD_WIDTH)
_LEAD_NON_MHP_SIZE = ModelConstants.LEAD_MHP_SELECTION * ModelConstants.LEAD_TRAJ_LEN * ModelConstants.LEAD_WIDTH
_PLAN_SHAPE = (ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH)
_DESIRE_STATE_SHAPE = (ModelConstants.DESIRE_PRED_WIDTH,)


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


class Parser:
  def __init__(self, ignore_missing=False):
    self.ignore_missing = ignore_missing

  def check_missing(self, outs, name):
    missing = name not in outs
    if missing and not self.ignore_missing:
      raise ValueError(f"Missing output {name}")
    return missing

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

  def parse_mdn(self, name, outs, in_N=0, out_N=1, out_shape=()):
    if self.check_missing(outs, name):
      return
    raw = outs[name]
    batch = raw.shape[0]
    raw = raw.reshape((batch, max(in_N, 1), -1))

    n_values = (raw.shape[2] - out_N) // 2

    if in_N > 1:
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
    else:
      pred_mu_final = raw[:, :, :n_values]
      pred_std_final = safe_exp(raw[:, :, n_values:2 * n_values])

    if out_N > 1:
      final_shape = (batch, out_N) + out_shape
    else:
      final_shape = (batch,) + out_shape
    outs[name] = pred_mu_final.reshape(final_shape)
    outs[name + '_stds'] = pred_std_final.reshape(final_shape)

  def is_mhp(self, outs, name, shape):
    if self.check_missing(outs, name):
      return False
    if outs[name].shape[1] == 2 * shape:
      return False
    return True

  def parse_vision_outputs(self, outs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    self.parse_mdn('pose', outs, in_N=0, out_N=0, out_shape=_POSE_SHAPE)
    self.parse_mdn('wide_from_device_euler', outs, in_N=0, out_N=0, out_shape=_WIDE_FROM_DEVICE_SHAPE)
    self.parse_mdn('road_transform', outs, in_N=0, out_N=0, out_shape=_POSE_SHAPE)
    self.parse_mdn('lane_lines', outs, in_N=0, out_N=0, out_shape=_LANE_LINES_SHAPE)
    self.parse_mdn('road_edges', outs, in_N=0, out_N=0, out_shape=_ROAD_EDGES_SHAPE)
    self.parse_binary_crossentropy('lane_lines_prob', outs)
    self.parse_categorical_crossentropy('desire_pred', outs, out_shape=_DESIRE_PRED_SHAPE)
    self.parse_binary_crossentropy('meta', outs)
    self.parse_binary_crossentropy('lead_prob', outs)
    lead_mhp = self.is_mhp(outs, 'lead', _LEAD_NON_MHP_SIZE)
    lead_in_N, lead_out_N = (ModelConstants.LEAD_MHP_N, ModelConstants.LEAD_MHP_SELECTION) if lead_mhp else (0, 0)
    lead_out_shape = _LEAD_MHP_SHAPE if lead_mhp else _LEAD_NON_MHP_SHAPE
    self.parse_mdn('lead', outs, in_N=lead_in_N, out_N=lead_out_N, out_shape=lead_out_shape)
    return outs

  def parse_policy_outputs(self, outs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    self.parse_mdn('plan', outs, in_N=0, out_N=0, out_shape=_PLAN_SHAPE)
    self.parse_categorical_crossentropy('desire_state', outs, out_shape=_DESIRE_STATE_SHAPE)
    return outs

  def parse_outputs(self, outs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    outs = self.parse_vision_outputs(outs)
    outs = self.parse_policy_outputs(outs)
    return outs
