#!/usr/bin/env python3
"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from collections.abc import Callable
import gc
import os
os.environ['GMMU'] = '0'
os.environ.setdefault('QCOM_PRIORITY', '1')
from tinygrad.device import Device
import numpy as np
import threading
import time
from setproctitle import setproctitle

import openpilot.cereal.messaging as messaging
from openpilot.common.hardware import COMMA_HARDWARE
from openpilot.selfdrive.modeld.helpers import chestnut_present, wait_for_chestnut
from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.cereal.services import SERVICE_LIST
from openpilot.cereal.messaging import PubMaster, SubMaster
from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcClient, VisionBuf
from opendbc.car.car_helpers import get_demo_car_params
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params
from openpilot.common.hardware.usb import cable_connected, non_chestnut_usb_device_connected, usb_host_connected
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import config_realtime_process, drop_realtime, set_core_affinity, DT_MDL
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan, smooth_value
from openpilot.selfdrive.modeld.modeld import ChestnutGpuState

from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.modeld_v2.fill_model_msg import (
  fill_driving_model_data, fill_model_v2_msg, fill_pose_msg, PublishState, get_curvature_from_output,
)
from openpilot.sunnypilot.modeld_v2.parse_model_outputs import Parser
from openpilot.sunnypilot.modeld_v2.blendful import Blendful
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants, Plan
from openpilot.sunnypilot.modeld_v2.meta_helper import load_meta_constants
from openpilot.sunnypilot.modeld_v2.camera_offset_helper import CameraOffsetHelper
from openpilot.sunnypilot.modeld_v2.light_frame import get_light_warp_matrix
from openpilot.sunnypilot.modeld_v2.modeld_base import ModelStateBase
from openpilot.sunnypilot.modeld_v2.helpers import load_model
from openpilot.sunnypilot.modeld_v2.frame_fusion import fused_with_warp
from openpilot.sunnypilot.modeld_v2.model_adapters import get_model_adapter
from openpilot.sunnypilot.models.helpers import get_active_bundle
from openpilot.sunnypilot.selfdrive.controls.lib.relc import RoadEdgeLaneChangeController

PROCESS_NAME = "openpilot.selfdrive.modeld.modeld_tinygrad"
BIG_MODEL_TIMEOUT = 60

_DESIRE_NONE = log.Desire.none
_LANE_CHANGE_OFF = log.LaneChangeState.off
_DESIRE_LANE_CHANGE_LEFT = int(log.Desire.laneChangeLeft)
_DESIRE_LANE_CHANGE_RIGHT = int(log.Desire.laneChangeRight)


class _ModeldParamsState:
  __slots__ = ("lagd_toggle", "lagd_value_cache", "planplus_control", "blendful_enabled")

  def __init__(self, params: Params, camera_offset_helper: CameraOffsetHelper):
    self.lagd_toggle: bool = False
    self.lagd_value_cache: float = 0.0
    self.planplus_control: float = 1.0
    self.blendful_enabled: bool = False
    self.refresh(params, camera_offset_helper)

  def refresh(self, params: Params, camera_offset_helper: CameraOffsetHelper) -> None:
    lagd_toggle = params.get_bool("LagdToggle")
    if not lagd_toggle:
      self.lagd_value_cache = float(params.get("LagdValueCache", return_default=True))
    self.lagd_toggle = lagd_toggle
    self.planplus_control = params.get("PlanplusControl", return_default=True)
    camera_offset_helper.load_offset(params)
    self.blendful_enabled = params.get_bool("Blendful")


def _pkl_exists(path):
  return os.path.exists(path)


def _find_driving_pkl(bundle):
  if (override := os.environ.get('COMBINED_MODEL_PKL')) and _pkl_exists(override):
    return override
  if bundle is None or not bundle.models:
    return None
  from openpilot.common.hardware.hw import Paths
  model_root = Paths.model_root()

  pkl_name = bundle.models[0].artifact.fileName
  pkl_path = os.path.join(model_root, pkl_name)
  if _pkl_exists(pkl_path):
    return pkl_path
  return None


class FrameMeta:
  frame_id: int = 0
  timestamp_sof: int = 0
  timestamp_eof: int = 0

  def __init__(self, vipc=None):
    if vipc is not None:
      self.frame_id, self.timestamp_sof, self.timestamp_eof = vipc.frame_id, vipc.timestamp_sof, vipc.timestamp_eof


class ModelState(ModelStateBase):
  inputs: dict[str, np.ndarray]
  prev_desire: np.ndarray

  def __init__(self, cam_w: int, cam_h: int, chestnut: bool = False):
    ModelStateBase.__init__(self)

    env_pkl = os.environ.get('COMBINED_MODEL_PKL')
    if env_pkl and os.path.exists(env_pkl):
      model_bundle = None
    else:
      model_bundle = get_active_bundle(chestnut=chestnut)
    self.generation = model_bundle.generation if model_bundle is not None else None
    overrides = {override.key: override.value for override in model_bundle.overrides} if model_bundle else {}

    self.LAT_SMOOTH_SECONDS = float(overrides.get('lat', ".0"))
    self.LONG_SMOOTH_SECONDS = float(overrides.get('long', ".0"))
    self.MIN_LAT_CONTROL_SPEED = 0.3
    self.PLANPLUS_CONTROL: float = 1.0
    self.chestnut = chestnut

    pkl_path = _find_driving_pkl(model_bundle)
    assert pkl_path is not None, f"No driving pkl found for {'chestnut' if chestnut else 'small model'} — all models must be compiled with compile_modeld.py"
    self._init_combined(pkl_path, cam_w, cam_h, model_bundle)

  def _init_combined(self, pkl_path, cam_w, cam_h, bundle):
    cloudlog.warning(f"loading combined pkl: {pkl_path}")
    jits = load_model(pkl_path, extend=fused_with_warp(cam_w, cam_h, self.chestnut))

    metadata = jits['metadata']
    self.WARP_DEV = metadata.get('warp_dev', 'QCOM') if COMMA_HARDWARE else 'CPU'
    self.DEV = ('AMD' if self.chestnut else 'QCOM') if COMMA_HARDWARE else 'CPU'
    self.QUEUE_DEV = self.DEV
    self.adapter = get_model_adapter(jits, cam_w, cam_h, self.DEV, self.QUEUE_DEV, self.WARP_DEV, self.chestnut)
    self.vision_output_slices = self.adapter.vision_output_slices
    self.policy_output_slices = self.adapter.policy_output_slices
    self._policy_slices_list = self.adapter._policy_slices_list
    self._combined_model_type = self.adapter._combined_model_type
    self._vision_input_names = self.adapter._vision_input_names
    self.numpy_inputs = self.adapter.numpy_inputs
    self._policy_keys = self.adapter._policy_keys
    self._has_on_policy = self.adapter._has_on_policy
    self._desire_key = self.adapter._desire_key
    self._road_key = self.adapter._road_key
    self._wide_key = self.adapter._wide_key
    self.frame_buf_params = self.adapter.frame_buf_params

    is_20hz = bundle.is20hz if bundle else self._combined_model_type in ('split', 'multi_policy')
    if is_20hz:
      from openpilot.sunnypilot.models.split_model_constants import SplitModelConstants
      self.constants = SplitModelConstants()
    else:
      self.constants = ModelConstants()

    self.parser = Parser()
    self._desire_len = self.constants.DESIRE_LEN
    self.prev_desire = np.zeros(self._desire_len, dtype=np.float32)
    self._prev_desire_idx = 0
    self._desire_pulse_idx = 0
    self._desire_dst = self.numpy_inputs[self._desire_key].ravel() if self._desire_key in self.numpy_inputs else None
    self._prev_feat_dst = self.numpy_inputs['prev_feat'].ravel() if 'prev_feat' in self.numpy_inputs else None
    self._has_hidden_state = self._prev_feat_dst is not None and 'hidden_state' in self.vision_output_slices
    self._scalar_input_keys = tuple(k for k in ('traffic_convention', 'lateral_control_params', 'action_t', 'speed_limit') if k in self.numpy_inputs)
    self._has_light_tfm = 'light_tfm' in self.numpy_inputs
    self._has_prev_desired_curv = 'prev_desired_curv' in self.numpy_inputs
    self._off_policy_pop_keys: list[tuple[str, ...]] = []
    for i, pk in enumerate(self._policy_keys):
      if 'off' in pk and self._has_on_policy:
        pop_keys = tuple(key for key in ('plan', 'planplus', 'action')
                         if any(key in self._policy_slices_list[j] for j, k in enumerate(self._policy_keys) if 'on' in k.lower()))
        self._off_policy_pop_keys.append(pop_keys)
      else:
        self._off_policy_pop_keys.append(())

  def warmup(self) -> None:
    dummy_frames, transforms, dummy_inputs = self.adapter.get_dummy_inputs()
    self.run(dummy_frames, transforms, dummy_inputs)
    self.adapter.reset_warmup_buffers()
    self.prev_desire[:] = 0
    self._prev_desire_idx = 0
    self._desire_pulse_idx = 0

  @property
  def mlsim(self) -> bool:
    return bool(self.generation is not None and self.generation >= 11)

  @property
  def vision_input_names(self) -> list[str]:
    return self._vision_input_names

  @property
  def desire_key(self) -> str:
    return self._desire_key

  def run(self, bufs: dict[str, VisionBuf], transforms: dict[str, np.ndarray],
          inputs: dict[str, np.ndarray],
          after_enqueue: Callable[[], None] | None = None,
          desire_idx: int | None = None) -> dict[str, np.ndarray] | None:
    self.adapter.copy_frames(bufs)

    desire_dst = self._desire_dst
    if desire_idx is not None:
      if self._desire_pulse_idx:
        desire_dst[self._desire_pulse_idx] = 0.0
        self._desire_pulse_idx = 0
      d = desire_idx if 0 < desire_idx < self._desire_len else 0
      if d != self._prev_desire_idx:
        if self._prev_desire_idx:
          self.prev_desire[self._prev_desire_idx] = 0.0
        if d:
          desire_dst[d] = 1.0
          self._desire_pulse_idx = d
          self.prev_desire[d] = 1.0
        self._prev_desire_idx = d
    else:
      desire_in = inputs[self._desire_key]
      desire_in[0] = 0
      desire_dst[:] = np.where(desire_in - self.prev_desire > .99, desire_in, 0).ravel()
      self.prev_desire[:] = desire_in.ravel()
      self._prev_desire_idx = 0
      self._desire_pulse_idx = 0

    for key in self._scalar_input_keys:
      if key in inputs:
        self.numpy_inputs[key][:] = inputs[key]

    if self.adapter.is_native:
      tfm_dst = self.numpy_inputs['tfm']
      for i, key in enumerate(self._vision_input_names):
        if key in transforms:
          t = transforms[key]
          tfm_dst[i] = t if t.shape == (3, 3) else t.reshape(3, 3)
      if self._has_light_tfm and 'light' in transforms:
        lt = transforms['light']
        self.numpy_inputs['light_tfm'][0] = lt if lt.shape == (3, 3) else lt.reshape(3, 3)
    else:
      tr = transforms[self._road_key]
      tw = transforms[self._wide_key]
      self.numpy_inputs['tfm'][:, :] = tr if tr.shape == (3, 3) else tr.reshape(3, 3)
      self.numpy_inputs['big_tfm'][:, :] = tw if tw.shape == (3, 3) else tw.reshape(3, 3)

    raw_outputs = self.adapter.run()
    if self.chestnut and (err := Device[self.DEV].error_state.host.view(fmt='q')[0]):
      raise RuntimeError(f"chestnut failed with {err}")

    if after_enqueue is not None:
      after_enqueue()

    if self._combined_model_type == 'supercombo':
      model_output = raw_outputs.numpy().ravel()
      if self.chestnut and not np.all(np.isfinite(model_output)):
        raise RuntimeError("model output not finite")
      sliced = {k: model_output[np.newaxis, v] for k, v in self.vision_output_slices.items()}
      outputs = self.parser.parse_outputs(sliced)
      if self._has_hidden_state:
        self._prev_feat_dst[:] = model_output[self.vision_output_slices['hidden_state']]
    else:
      vision_output = raw_outputs[0].numpy().ravel()
      vision_sliced = {k: vision_output[np.newaxis, v] for k, v in self.vision_output_slices.items()}
      outputs = self.parser.parse_vision_outputs(vision_sliced)

      if self._has_hidden_state:
        self._prev_feat_dst[:] = vision_output[self.vision_output_slices['hidden_state']]

      for i, policy_slices in enumerate(self._policy_slices_list):
        policy_output = raw_outputs[i + 1].numpy().ravel()
        policy_sliced = {k: policy_output[np.newaxis, v] for k, v in policy_slices.items()}
        parsed = self.parser.parse_policy_outputs(policy_sliced)
        for key in self._off_policy_pop_keys[i]:
          parsed.pop(key, None)

        outputs.update(parsed)

      if 'planplus' in outputs and 'plan' in outputs:
        outputs['plan'] = outputs['plan'] + outputs['planplus']

    if self._has_prev_desired_curv and 'desired_curvature' in outputs:
      buf = self.numpy_inputs['prev_desired_curv']
      buf[0, :-1] = buf[0, 1:]
      buf[0, -1, :] = outputs['desired_curvature'][0, :] if not self.mlsim else 0

    return outputs

  def get_action_from_model(self, model_output: dict[str, np.ndarray], prev_action: log.ModelDataV2.Action,
                            lat_action_t: float, long_action_t: float, v_ego: float,
                            blendful: Blendful | Callable[[float], float] | None = None,
                            blendful_active: bool = False, blendful_enabled: bool = False) -> log.ModelDataV2.Action:
    if 'action' not in model_output:
      plan = model_output['plan'][0]
      desired_accel = get_accel_from_plan(plan[:, Plan.VELOCITY][:, 0], plan[:, Plan.ACCELERATION][:, 0], self.constants.T_IDXS,
                                          action_t=long_action_t)

      curvature_plan = (plan + (self.PLANPLUS_CONTROL - 1.0) * model_output['planplus'][0]
                        if 'planplus' in model_output and self.PLANPLUS_CONTROL != 1.0 else plan)
      desired_curvature = get_curvature_from_output(model_output, curvature_plan, v_ego, lat_action_t, self.mlsim)
    else:
      desired_accel = model_output['action'][0, 1]
      desired_curvature = model_output['action'][0, 0] / (max(2.5, v_ego))**2
    if blendful is not None:
      if isinstance(blendful, Blendful):
        desired_curvature += blendful.update(model_output, v_ego, blendful_active, desired_curvature, enabled=blendful_enabled)
      else:
        desired_curvature += blendful(desired_curvature)

    stop = v_ego < 0.3 and desired_accel < 0.1
    desired_accel = smooth_value(desired_accel, prev_action.desiredAcceleration, self.LONG_SMOOTH_SECONDS)

    if self.generation is not None and self.generation >= 10: # smooth curvature for post FOF models
      if v_ego > self.MIN_LAT_CONTROL_SPEED:
        desired_curvature = smooth_value(desired_curvature, prev_action.desiredCurvature, self.LAT_SMOOTH_SECONDS)
      else:
        desired_curvature = prev_action.desiredCurvature

    return log.ModelDataV2.Action(desiredCurvature=float(desired_curvature), desiredAcceleration=float(desired_accel), shouldStop=bool(stop))


def main(demo=False):
  cloudlog.warning("modeld init")

  cloudlog.bind(daemon=PROCESS_NAME)
  setproctitle(PROCESS_NAME)

  CHESTNUT = (
    _find_driving_pkl(get_active_bundle(chestnut=True)) is not None
    and (chestnut_present() or (cable_connected() and not usb_host_connected() and not non_chestnut_usb_device_connected()))
  )
  if CHESTNUT:
    from tinygrad.runtime.ops_amd import AMDDevice
    AMDDevice.wait_timeout_ms = 3000

  params = Params()
  params.put_bool("ChestnutLoading", CHESTNUT)
  params.remove("ChestnutActive")
  if not CHESTNUT:
    params.remove("ChestnutRetry")

  gc.disable()

  # visionipc clients
  while True:
    available_streams = VisionIpcClient.available_streams("camerad", block=False)
    if available_streams:
      use_extra_client = VisionStreamType.VISION_STREAM_WIDE_ROAD in available_streams and VisionStreamType.VISION_STREAM_NARROW_ROAD in available_streams
      main_wide_camera = VisionStreamType.VISION_STREAM_NARROW_ROAD not in available_streams
      break
    time.sleep(.1)

  vipc_client_main_stream = VisionStreamType.VISION_STREAM_WIDE_ROAD if main_wide_camera else VisionStreamType.VISION_STREAM_NARROW_ROAD
  vipc_client_main = VisionIpcClient("camerad", vipc_client_main_stream, True)
  vipc_client_extra = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, False)
  cloudlog.warning(f"vision stream set up, main_wide_camera: {main_wide_camera}, use_extra_client: {use_extra_client}")

  while not vipc_client_main.connect(False):
    time.sleep(0.1)
  while use_extra_client and not vipc_client_extra.connect(False):
    time.sleep(0.1)

  cam_w, cam_h = vipc_client_main.width, vipc_client_main.height
  assert cam_w is not None and cam_h is not None
  cloudlog.warning(f"connected main cam with buffer size: {vipc_client_main.buffer_len} ({cam_w} x {cam_h})")
  if use_extra_client:
    cloudlog.warning(f"connected extra cam with buffer size: {vipc_client_extra.buffer_len} ({vipc_client_extra.width} x {vipc_client_extra.height})")

  cloudlog.warning("loading model")
  st = time.monotonic()

  model = None
  if CHESTNUT:
    big_model = None
    def load_big():
      nonlocal big_model
      try:
        wait_for_chestnut()
        m = ModelState(cam_w=cam_w, cam_h=cam_h, chestnut=True)
        m.warmup()
        big_model = m
      except Exception:
        cloudlog.exception("chestnut load failed")
    loader = threading.Thread(target=load_big, daemon=True)
    loader.start()
    loader.join(BIG_MODEL_TIMEOUT)
    model = big_model
    if model is None and (not cable_connected() or non_chestnut_usb_device_connected()):
      cloudlog.info("chestnut not connected (cable detached or non-chestnut USB device), using small model")
      CHESTNUT = False
      params.remove("ChestnutRetry")
      params.remove("ChestnutActive")
    elif model is None and not params.get_bool("ChestnutRetry"):
      # a crank can cut the chestnut power during the load, retry once with an onroad cycle
      cloudlog.error("big model load failed, cycling onroad to retry")
      params.put_bool("ChestnutRetry", True)
      params.put_bool("OnroadCycleRequested", True)
      params.put_bool("ChestnutLoading", False)
      return
    else:
      if model is None:
        CHESTNUT = False
      params.put_bool("ChestnutActive", model is not None)

  small_model = ModelState(cam_w=cam_w, cam_h=cam_h, chestnut=False) if model is None or CHESTNUT else None
  if model is None:
    model = small_model
  params.put_bool("ChestnutLoading", False)
  assert model is not None
  cloudlog.warning(f"models loaded in {time.monotonic() - st:.1f}s, modeld starting")

  config_realtime_process(7, 54)

  # messaging
  pub_socks = ["modelV2", "drivingModelData", "cameraOdometry", "modelDataV2SP"] + (["chestnutGpuState"] if CHESTNUT else [])
  pm = PubMaster(pub_socks)
  sm = SubMaster(["deviceState", "carState", "narrowRoadCameraState", "extrinsicsCalibration", "driverMonitoringState",
                  "carControl", "controlsState", "lateralDelay"])

  publish_state = PublishState()
  chestnut_state = ChestnutGpuState(pm, model.chestnut) if CHESTNUT else None

  # setup filter to track dropped frames
  frame_dropped_filter = FirstOrderFilter(0., 10., 1. / model.constants.MODEL_FREQ)
  frame_id = 0
  last_vipc_frame_id = 0
  run_count = 0

  model_transform_main = np.zeros((3, 3), dtype=np.float32)
  model_transform_extra = np.zeros((3, 3), dtype=np.float32)
  model_transform_light = np.zeros((3, 3), dtype=np.float32)
  live_calib_seen = False
  buf_main, buf_extra = None, None
  meta_main = FrameMeta()
  meta_extra = FrameMeta()
  camera_offset_helper = CameraOffsetHelper()


  if demo:
    CP = get_demo_car_params()
  else:
    CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
  cloudlog.info("modeld got CarParams: %s", CP.brand)

  # TODO Move smooth seconds to action function
  long_delay = CP.longitudinalActuatorDelay + model.LONG_SMOOTH_SECONDS
  prev_action = log.ModelDataV2.Action()

  DH = DesireHelper()
  desire_frames = [q.shape[0] for m in (model, small_model) if m is not None for name, q in m.adapter.input_queues.items() if 'desire' in name]
  if desire_frames:
    DH.turn_repulse = min(desire_frames) - 2
  meta_constants = load_meta_constants()
  RELC = RoadEdgeLaneChangeController()
  blendful = Blendful()

  # Initial synchronous read before starting background daemon thread off RT Core 7
  DH.lane_turn_controller.read_params()
  params_state = _ModeldParamsState(params, camera_offset_helper)
  RELC._params_thread_started = True
  DH.alc._params_thread_started = True
  DH.lane_turn_controller._params_thread_started = True
  params_stop = threading.Event()

  def _params_worker() -> None:
    try:
      drop_realtime()
      set_core_affinity([0, 1, 2, 3])
    except OSError:
      pass
    bg_params = Params()
    while not params_stop.wait(PARAMS_UPDATE_PERIOD):
      try:
        params_state.refresh(bg_params, camera_offset_helper)
        RELC.read_params()
        DH.alc.read_params()
        DH.lane_turn_controller.read_params()
      except Exception:
        cloudlog.exception("modeld params refresh failed")

  params_thread = threading.Thread(target=_params_worker, daemon=True)
  params_thread.start()

  # Preallocated tiny input arrays & reusable pure-scalar modelDataV2SP builder
  traffic_convention = np.zeros(2, dtype=np.float32)
  lateral_control_params = np.zeros(2, dtype=np.float32)
  action_t = np.zeros(2, dtype=np.float32)
  speed_limit = np.zeros(1, dtype=np.float32)
  inputs: dict[str, np.ndarray] = {'traffic_convention': traffic_convention}
  bufs: dict[str, VisionBuf] = {}
  transforms: dict[str, np.ndarray] = {'light': model_transform_light}

  def _bind_model_inputs(m: ModelState) -> tuple[bool, bool, bool]:
    inputs.clear()
    inputs['traffic_convention'] = traffic_convention
    has_lat_ctrl = 'lateral_control_params' in m.numpy_inputs
    has_action_t = 'action_t' in m.numpy_inputs
    has_speed_limit = 'speed_limit' in m.numpy_inputs
    if has_lat_ctrl:
      inputs['lateral_control_params'] = lateral_control_params
    if has_action_t:
      inputs['action_t'] = action_t
    if has_speed_limit:
      inputs['speed_limit'] = speed_limit
    bufs.clear()
    transforms.clear()
    transforms['light'] = model_transform_light
    return has_lat_ctrl, has_action_t, has_speed_limit

  has_lat_ctrl, has_action_t, _ = _bind_model_inputs(model)
  mdv2sp_send = messaging.new_message('modelDataV2SP')
  mdv2sp = mdv2sp_send.modelDataV2SP
  mdv2sp_clear_write = getattr(mdv2sp_send, 'clear_write_flag', None)

  last_lat_delay_frame = -1
  cached_stock_lat_delay = 0.0
  frame_delay = DT_MDL # compensate for time passed since the frame was captured: current_time - timestamp_eof is 50ms on average
  action_delay = DT_MDL / 2 # middle of the interval between model output (current state) and next frame (expected state)
  long_action_t = long_delay + frame_delay + action_delay
  chestnut_send_period = round(model.constants.MODEL_FREQ / SERVICE_LIST['chestnutGpuState'].frequency)

  try:
    while True:
      # Keep receiving frames until we are at least 1 frame ahead of previous extra frame
      while meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
        buf_main = vipc_client_main.recv()
        meta_main = FrameMeta(vipc_client_main)
        if buf_main is None:
          break

      if buf_main is None:
        cloudlog.debug("vipc_client_main no frame")
        continue

      if use_extra_client:
        # Keep receiving extra frames until frame id matches main camera
        while True:
          buf_extra = vipc_client_extra.recv()
          meta_extra = FrameMeta(vipc_client_extra)
          if buf_extra is None or meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
            break

        if buf_extra is None:
          cloudlog.debug("vipc_client_extra no frame")
          continue

        if abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) > 10000000:
          cloudlog.error(f"frames out of sync! main: {meta_main.frame_id} ({meta_main.timestamp_sof / 1e9:.5f}),\
                         extra: {meta_extra.frame_id} ({meta_extra.timestamp_sof / 1e9:.5f})")

      else:
        # Use single camera
        buf_extra = buf_main
        meta_extra = meta_main

      sm.update(0)
      desire = DH.desire
      is_rhd = sm["driverMonitoringState"].isRHD
      frame_id = sm["narrowRoadCameraState"].frameId
      v_ego = max(sm["carState"].vEgo, 0.)
      if params_state.lagd_toggle:
        rf = sm.recv_frame["lateralDelay"]
        if sm.updated["lateralDelay"] or rf != last_lat_delay_frame:
          last_lat_delay_frame = rf
          cached_stock_lat_delay = sm["lateralDelay"].lateralDelay
        model.lat_delay = cached_stock_lat_delay
      else:
        model.lat_delay = params_state.lagd_value_cache
      model.PLANPLUS_CONTROL = params_state.planplus_control
      blendful_enabled = params_state.blendful_enabled
      lat_delay = model.lat_delay + model.LAT_SMOOTH_SECONDS
      if sm.updated["extrinsicsCalibration"] and sm.seen['narrowRoadCameraState'] and sm.seen['deviceState']:
        device_from_calib_euler = np.array(sm["extrinsicsCalibration"].rpyCalib, dtype=np.float32)
        dc = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['narrowRoadCameraState'].sensor))]
        main_intrinsics = dc.wide_road.intrinsics if main_wide_camera else dc.narrow_road.intrinsics
        model_transform_main = get_warp_matrix(device_from_calib_euler, main_intrinsics, False).astype(np.float32)
        model_transform_extra = get_warp_matrix(device_from_calib_euler, dc.wide_road.intrinsics, True).astype(np.float32)
        model_transform_main, model_transform_extra = camera_offset_helper.update(model_transform_main, model_transform_extra, sm, main_wide_camera)
        model_transform_light = get_light_warp_matrix(device_from_calib_euler, main_intrinsics)
        transforms['light'] = model_transform_light
        live_calib_seen = True

      if is_rhd:
        traffic_convention[0] = 0.0
        traffic_convention[1] = 1.0
      else:
        traffic_convention[0] = 1.0
        traffic_convention[1] = 0.0

      # tracked dropped frames
      vipc_dropped_frames = max(0, meta_main.frame_id - last_vipc_frame_id - 1)
      frames_dropped = frame_dropped_filter.update(min(vipc_dropped_frames, 10))
      if run_count < 10: # let frame drops warm up
        frame_dropped_filter.x = 0.
        frames_dropped = 0.
      run_count = run_count + 1

      frame_drop_ratio = frames_dropped / (1 + frames_dropped)

      for name in model.vision_input_names:
        if 'big' in name:
          bufs[name] = buf_extra
          transforms[name] = model_transform_extra
        else:
          bufs[name] = buf_main
          transforms[name] = model_transform_main

      lat_action_t = lat_delay + frame_delay + action_delay
      if has_lat_ctrl:
        lateral_control_params[0] = v_ego
        lateral_control_params[1] = lat_delay
      if has_action_t:
        action_t[0] = lat_action_t
        action_t[1] = long_action_t

      mt1 = time.perf_counter()
      try:
        send_chestnut = (chestnut_state is not None and run_count % chestnut_send_period == 0)
        model_output = model.run(bufs, transforms, inputs, chestnut_state.send if send_chestnut else None, desire_idx=int(desire))
      except Exception:
        if not model.chestnut:
          raise
        cloudlog.exception("big model failed, fall back to small")
        params.put_bool("ChestnutActive", False)
        assert small_model is not None
        model = small_model
        has_lat_ctrl, has_action_t, _ = _bind_model_inputs(model)
        chestnut_send_period = round(model.constants.MODEL_FREQ / SERVICE_LIST['chestnutGpuState'].frequency)
        if chestnut_state is not None:
          chestnut_state.big = False
        run_count = 0
        model_output = None
      mt2 = time.perf_counter()
      model_execution_time = mt2 - mt1

      if model_output is not None:
        lat_active = sm['carControl'].latActive
        if not lat_active:
          prev_action.desiredCurvature = sm['controlsState'].curvature
        blendful_active = desire == _DESIRE_NONE and DH.lane_change_state == _LANE_CHANGE_OFF
        action = model.get_action_from_model(model_output, prev_action, lat_action_t, long_action_t, v_ego,
                                             blendful, blendful_active, blendful_enabled)
        prev_action = action

        # Compute RELC + DH directly from numpy outputs before packing/sending modelV2
        desire_state = model_output['desire_state'][0].ravel()
        lane_change_prob = float(desire_state[_DESIRE_LANE_CHANGE_LEFT]) + float(desire_state[_DESIRE_LANE_CHANGE_RIGHT])
        left_edge, right_edge = RELC.update_from_outputs(model_output, v_ego)
        DH.update(sm['carState'], lat_active, lane_change_prob, left_edge, right_edge)

        # Critical path: pack & send modelV2 immediately before non-critical messages
        modelv2_send = messaging.new_message('modelV2')
        fill_model_v2_msg(modelv2_send, model_output, action,
                          publish_state, meta_main.frame_id, meta_extra.frame_id, frame_id,
                          frame_drop_ratio, meta_main.timestamp_eof, model_execution_time, live_calib_seen, meta_constants)
        modelv2_send.modelV2.big = model.chestnut
        modelv2_send.modelV2.meta.laneChangeState = DH.lane_change_state
        modelv2_send.modelV2.meta.laneChangeDirection = DH.lane_change_direction
        pm.send('modelV2', modelv2_send)

        # Non-critical path: drivingModelData, cameraOdometry, modelDataV2SP
        drivingdata_send = messaging.new_message('drivingModelData')
        fill_driving_model_data(drivingdata_send, model_output, action,
                                meta_main.frame_id, meta_extra.frame_id,
                                frame_drop_ratio, model_execution_time, live_calib_seen,
                                DH.lane_change_state, DH.lane_change_direction)
        pm.send('drivingModelData', drivingdata_send)

        posenet_send = messaging.new_message('cameraOdometry')
        fill_pose_msg(posenet_send, model_output, meta_main.frame_id, vipc_dropped_frames, meta_main.timestamp_eof, live_calib_seen)
        pm.send('cameraOdometry', posenet_send)

        mdv2sp_send.logMonoTime = time.monotonic_ns()
        mdv2sp_send.valid = live_calib_seen
        mdv2sp.laneTurnDirection = DH.lane_turn_direction
        mdv2sp.leftLaneChangeEdgeBlock = left_edge
        mdv2sp.rightLaneChangeEdgeBlock = right_edge
        mdv2sp.blendfulCurvature = blendful.curvature
        mdv2sp.blendfulTrust = float(blendful.trust)
        mdv2sp.modelCurvature = float(blendful.model_curvature)
        mdv2sp.blendfulGoingAround = bool(blendful.going_around)
        mdv2sp.blendfulLeftProb = blendful.l_prob
        mdv2sp.blendfulRightProb = blendful.r_prob
        mdv2sp.blendfulLaneWidth = float(blendful.lane_width.x)
        pm.send('modelDataV2SP', mdv2sp_send.to_bytes())
        if mdv2sp_clear_write is not None:
          mdv2sp_clear_write()
      last_vipc_frame_id = meta_main.frame_id
  finally:
    params_stop.set()
    params_thread.join(timeout=1.0)

if __name__ == "__main__":
  try:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='A boolean for demo mode.')
    args = parser.parse_args()
    main(demo=args.demo)
  except KeyboardInterrupt:
    cloudlog.warning(f"child {PROCESS_NAME} got SIGINT")
  except Exception:
    cloudlog.exception("modeld exception")
    raise
