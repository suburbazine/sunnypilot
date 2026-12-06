import os
import capnp
import numpy as np
from openpilot.cereal import log
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants, Plan
from openpilot.sunnypilot.models.helpers import plan_x_idxs_helper
from openpilot.selfdrive.controls.lib.drive_helpers import get_curvature_from_plan

SEND_RAW_PRED = os.getenv('SEND_RAW_PRED')

ConfidenceClass = log.ModelDataV2.ConfidenceClass

# Precomputed (POLY_PATH_DEGREE + 1, IDX_N) pseudoinverse matching np.polynomial.polynomial.polyfit(ModelConstants.T_IDXS, ..., deg=4)
POLY_PINV = np.ascontiguousarray(
  np.polynomial.polynomial.polyfit(
    ModelConstants.T_IDXS,
    np.eye(ModelConstants.IDX_N, dtype=np.float64),
    deg=ModelConstants.POLY_PATH_DEGREE,
  ),
  dtype=np.float64,
)


def get_curvature_from_output(output, plan, vego, lat_action_t, mlsim):
  if not mlsim:
    if desired_curv := output.get('desired_curvature'):  # If the model outputs the desired curvature, use that directly
      return float(desired_curv[0, 0])

  return float(get_curvature_from_plan(plan[:, Plan.T_FROM_CURRENT_EULER][:, 2], plan[:, Plan.ORIENTATION_RATE][:, 2],
                                       ModelConstants.T_IDXS, vego, lat_action_t))


class PublishState:
  def __init__(self):
    self.disengage_buffer = np.zeros(ModelConstants.CONFIDENCE_BUFFER_LEN*ModelConstants.DISENGAGE_WIDTH, dtype=np.float32)
    self.prev_brake_5ms2_probs = np.zeros(ModelConstants.FCW_5MS2_PROBS_WIDTH, dtype=np.float32)
    self.prev_brake_3ms2_probs = np.zeros(ModelConstants.FCW_3MS2_PROBS_WIDTH, dtype=np.float32)

def fill_xyzt(builder, t, x, y, z, x_std=None, y_std=None, z_std=None):
  builder.t = t
  builder.x = x if isinstance(x, list) else x.tolist()
  builder.y = y.tolist()
  builder.z = z.tolist()
  if x_std is not None:
    builder.xStd = x_std.tolist()
  if y_std is not None:
    builder.yStd = y_std.tolist()
  if z_std is not None:
    builder.zStd = z_std.tolist()

def fill_xyvat(builder, t, x, y, v, a, x_std=None, y_std=None, v_std=None, a_std=None):
  builder.t = t
  builder.x = x.tolist()
  builder.y = y.tolist()
  builder.v = v.tolist()
  builder.a = a.tolist()
  if x_std is not None:
    builder.xStd = x_std.tolist()
  if y_std is not None:
    builder.yStd = y_std.tolist()
  if v_std is not None:
    builder.vStd = v_std.tolist()
  if a_std is not None:
    builder.aStd = a_std.tolist()

def fill_xyz_poly_arr(builder, degree, xyz):
  if degree == ModelConstants.POLY_PATH_DEGREE and xyz.shape[0] == ModelConstants.IDX_N:
    coeffs = POLY_PINV @ xyz
  else:
    coeffs = np.polynomial.polynomial.polyfit(ModelConstants.T_IDXS, xyz, deg=degree)
  builder.xCoefficients = coeffs[:, 0].tolist()
  builder.yCoefficients = coeffs[:, 1].tolist()
  builder.zCoefficients = coeffs[:, 2].tolist()

def fill_xyz_poly(builder, degree, x, y, z):
  if degree == ModelConstants.POLY_PATH_DEGREE and len(x) == ModelConstants.IDX_N:
    xyz = np.empty((ModelConstants.IDX_N, 3), dtype=np.float64)
    xyz[:, 0] = x
    xyz[:, 1] = y
    xyz[:, 2] = z
    coeffs = POLY_PINV @ xyz
  else:
    xyz = np.stack([x, y, z], axis=1)
    coeffs = np.polynomial.polynomial.polyfit(ModelConstants.T_IDXS, xyz, deg=degree)
  builder.xCoefficients = coeffs[:, 0].tolist()
  builder.yCoefficients = coeffs[:, 1].tolist()
  builder.zCoefficients = coeffs[:, 2].tolist()

def fill_lane_line_meta(builder, lane_lines, lane_line_probs):
  builder.leftY = lane_lines[1].y[0]
  builder.leftProb = lane_line_probs[1]
  builder.rightY = lane_lines[2].y[0]
  builder.rightProb = lane_line_probs[2]

def fill_lane_line_meta_np(builder, lane_lines: np.ndarray, lane_line_probs: np.ndarray):
  builder.leftY = lane_lines[1, 0, 0].item()
  builder.leftProb = lane_line_probs[3].item()
  builder.rightY = lane_lines[2, 0, 0].item()
  builder.rightProb = lane_line_probs[5].item()

def fill_driving_model_data(base_msg: capnp._DynamicStructBuilder, net_output_data: dict[str, np.ndarray],
                            action: log.ModelDataV2.Action, vipc_frame_id: int, vipc_frame_id_extra: int,
                            frame_drop: float, model_execution_time: float, valid: bool,
                            lane_change_state=None, lane_change_direction=None) -> None:
  base_msg.valid = valid
  driving_model_data = base_msg.drivingModelData
  driving_model_data.frameId = vipc_frame_id
  driving_model_data.frameIdExtra = vipc_frame_id_extra
  driving_model_data.frameDropPerc = frame_drop * 100
  driving_model_data.modelExecutionTime = model_execution_time
  driving_model_data.action = action
  if lane_change_state is not None:
    driving_model_data.meta.laneChangeState = lane_change_state
  if lane_change_direction is not None:
    driving_model_data.meta.laneChangeDirection = lane_change_direction
  fill_xyz_poly_arr(driving_model_data.path, ModelConstants.POLY_PATH_DEGREE, net_output_data['plan'][0, :, Plan.POSITION])
  fill_lane_line_meta_np(driving_model_data.laneLineMeta, net_output_data['lane_lines'][0], net_output_data['lane_lines_prob'][0])

def fill_model_v2_msg(extended_msg: capnp._DynamicStructBuilder, net_output_data: dict[str, np.ndarray],
                      action: log.ModelDataV2.Action, publish_state: PublishState, vipc_frame_id: int,
                      vipc_frame_id_extra: int, frame_id: int, frame_drop: float, timestamp_eof: int,
                      model_execution_time: float, valid: bool, model_meta) -> None:
  frame_age = frame_id - vipc_frame_id if frame_id > vipc_frame_id else 0
  frame_drop_perc = frame_drop * 100
  extended_msg.valid = valid

  modelV2 = extended_msg.modelV2
  modelV2.frameId = vipc_frame_id
  modelV2.frameIdExtra = vipc_frame_id_extra
  modelV2.frameAge = frame_age
  modelV2.frameDropPerc = frame_drop_perc
  modelV2.timestampEof = timestamp_eof
  modelV2.modelExecutionTime = model_execution_time

  # plan
  plan = net_output_data['plan'][0]
  plan_stds = net_output_data['plan_stds'][0]
  t_idxs = ModelConstants.T_IDXS
  pos = plan[:, Plan.POSITION]
  pos_stds = plan_stds[:, Plan.POSITION]
  vel = plan[:, Plan.VELOCITY]
  acc = plan[:, Plan.ACCELERATION]
  ori = plan[:, Plan.T_FROM_CURRENT_EULER]
  ori_rate = plan[:, Plan.ORIENTATION_RATE]
  fill_xyzt(modelV2.position, t_idxs, pos[:, 0], pos[:, 1], pos[:, 2], pos_stds[:, 0], pos_stds[:, 1], pos_stds[:, 2])
  fill_xyzt(modelV2.velocity, t_idxs, vel[:, 0], vel[:, 1], vel[:, 2])
  fill_xyzt(modelV2.acceleration, t_idxs, acc[:, 0], acc[:, 1], acc[:, 2])
  fill_xyzt(modelV2.orientation, t_idxs, ori[:, 0], ori[:, 1], ori[:, 2])
  fill_xyzt(modelV2.orientationRate, t_idxs, ori_rate[:, 0], ori_rate[:, 1], ori_rate[:, 2])

  # temporal pose
  temporal_pose = modelV2.deprecated.temporalPose
  if 'sim_pose' in net_output_data:
    half_pose = ModelConstants.POSE_WIDTH // 2
    sim_pose = net_output_data['sim_pose'][0]
    sim_pose_stds = net_output_data['sim_pose_stds'][0]
    temporal_pose.trans = sim_pose[:half_pose].tolist()
    temporal_pose.transStd = sim_pose_stds[:half_pose].tolist()
    temporal_pose.rot = sim_pose[half_pose:].tolist()
    temporal_pose.rotStd = sim_pose_stds[half_pose:].tolist()
  else:
    temporal_pose.trans = plan[0, Plan.VELOCITY].tolist()
    temporal_pose.transStd = plan_stds[0, Plan.VELOCITY].tolist()
    temporal_pose.rot = plan[0, Plan.ORIENTATION_RATE].tolist()
    temporal_pose.rotStd = plan_stds[0, Plan.ORIENTATION_RATE].tolist()

  # action (includes lateral planning now)
  modelV2.action = action

  # times at X_IDXS of edges and lines
  LINE_T_IDXS: list[float] = plan_x_idxs_helper(ModelConstants, Plan, net_output_data)
  x_idxs = ModelConstants.X_IDXS

  # lane lines
  lane_lines_out = net_output_data['lane_lines'][0]
  lane_lines_builder = modelV2.init('laneLines', 4)
  for i in range(4):
    fill_xyzt(lane_lines_builder[i], LINE_T_IDXS, x_idxs, lane_lines_out[i, :, 0], lane_lines_out[i, :, 1])
  modelV2.laneLineStds = net_output_data['lane_lines_stds'][0, :, 0, 0].tolist()
  modelV2.laneLineProbs = net_output_data['lane_lines_prob'][0, 1::2].tolist()

  # road edges
  road_edges_out = net_output_data['road_edges'][0]
  road_edges_builder = modelV2.init('roadEdges', 2)
  for i in range(2):
    fill_xyzt(road_edges_builder[i], LINE_T_IDXS, x_idxs, road_edges_out[i, :, 0], road_edges_out[i, :, 1])
  modelV2.roadEdgeStds = net_output_data['road_edges_stds'][0, :, 0, 0].tolist()

  # leads
  leads_out = net_output_data['lead'][0]
  lead_stds_out = net_output_data['lead_stds'][0]
  lead_prob_out = net_output_data['lead_prob'][0]
  lead_t_idxs = ModelConstants.LEAD_T_IDXS
  lead_t_offsets = ModelConstants.LEAD_T_OFFSETS
  leads_builder = modelV2.init('leadsV3', 3)
  for i in range(3):
    lead = leads_builder[i]
    li = leads_out[i]
    lsi = lead_stds_out[i]
    fill_xyvat(lead, lead_t_idxs, li[:, 0], li[:, 1], li[:, 2], li[:, 3], lsi[:, 0], lsi[:, 1], lsi[:, 2], lsi[:, 3])
    lead.prob = lead_prob_out[i].tolist()
    lead.probTime = lead_t_offsets[i]

  # meta
  meta_out = net_output_data['meta'][0]
  meta = modelV2.meta
  meta.desireState = net_output_data['desire_state'][0].ravel().tolist()
  meta.desirePrediction = net_output_data['desire_pred'][0].ravel().tolist()
  meta.engagedProb = meta_out[model_meta.ENGAGED].item()
  disengage_predictions = meta.init('disengagePredictions')
  disengage_predictions.t = ModelConstants.META_T_IDXS
  brake_disengage_probs = meta_out[model_meta.BRAKE_DISENGAGE]
  gas_disengage_probs = meta_out[model_meta.GAS_DISENGAGE]
  steer_override_probs = meta_out[model_meta.STEER_OVERRIDE]
  hard_brake_3_probs = meta_out[model_meta.HARD_BRAKE_3]
  hard_brake_5_probs = meta_out[model_meta.HARD_BRAKE_5]
  disengage_predictions.brakeDisengageProbs = brake_disengage_probs.tolist()
  disengage_predictions.gasDisengageProbs = gas_disengage_probs.tolist()
  disengage_predictions.steerOverrideProbs = steer_override_probs.tolist()
  disengage_predictions.brake3MetersPerSecondSquaredProbs = hard_brake_3_probs.tolist()
  disengage_predictions.brake4MetersPerSecondSquaredProbs = meta_out[model_meta.HARD_BRAKE_4].tolist()
  disengage_predictions.brake5MetersPerSecondSquaredProbs = hard_brake_5_probs.tolist()

  if hasattr(model_meta, 'GAS_PRESS') and hasattr(model_meta, 'BRAKE_PRESS'):
    disengage_predictions.gasPressProbs = meta_out[model_meta.GAS_PRESS].tolist()
    disengage_predictions.brakePressProbs = meta_out[model_meta.BRAKE_PRESS].tolist()

  publish_state.prev_brake_5ms2_probs[:-1] = publish_state.prev_brake_5ms2_probs[1:]
  publish_state.prev_brake_5ms2_probs[-1] = hard_brake_5_probs[0]
  publish_state.prev_brake_3ms2_probs[:-1] = publish_state.prev_brake_3ms2_probs[1:]
  publish_state.prev_brake_3ms2_probs[-1] = hard_brake_3_probs[0]
  hard_brake_predicted = (publish_state.prev_brake_5ms2_probs > ModelConstants.FCW_THRESHOLDS_5MS2).all() and \
    (publish_state.prev_brake_3ms2_probs > ModelConstants.FCW_THRESHOLDS_3MS2).all()
  meta.hardBrakePredicted = hard_brake_predicted.item()

  # confidence
  if vipc_frame_id % (2*ModelConstants.MODEL_FREQ) == 0:
    # any disengage prob
    any_disengage_probs = 1-((1-brake_disengage_probs)*(1-gas_disengage_probs)*(1-steer_override_probs))
    # independent disengage prob for each 2s slice
    ind_disengage_probs = np.r_[any_disengage_probs[0], np.diff(any_disengage_probs) / (1 - any_disengage_probs[:-1])]
    # rolling buf for 2, 4, 6, 8, 10s
    publish_state.disengage_buffer[:-ModelConstants.DISENGAGE_WIDTH] = publish_state.disengage_buffer[ModelConstants.DISENGAGE_WIDTH:]
    publish_state.disengage_buffer[-ModelConstants.DISENGAGE_WIDTH:] = ind_disengage_probs

  score = 0.
  for i in range(ModelConstants.DISENGAGE_WIDTH):
    score += publish_state.disengage_buffer[i*ModelConstants.DISENGAGE_WIDTH+ModelConstants.DISENGAGE_WIDTH-1-i].item() / ModelConstants.DISENGAGE_WIDTH
  if score < ModelConstants.RYG_GREEN:
    modelV2.confidence = ConfidenceClass.green
  elif score < ModelConstants.RYG_YELLOW:
    modelV2.confidence = ConfidenceClass.yellow
  else:
    modelV2.confidence = ConfidenceClass.red

  # raw prediction if enabled
  if SEND_RAW_PRED:
    modelV2.rawPredictions = net_output_data['raw_pred'].tobytes()

def fill_model_msg(base_msg: capnp._DynamicStructBuilder, extended_msg: capnp._DynamicStructBuilder,
                   net_output_data: dict[str, np.ndarray], action: log.ModelDataV2.Action,
                   publish_state: PublishState, vipc_frame_id: int, vipc_frame_id_extra: int,
                   frame_id: int, frame_drop: float, timestamp_eof: int, model_execution_time: float,
                   valid: bool, model_meta) -> None:
  fill_model_v2_msg(extended_msg, net_output_data, action, publish_state, vipc_frame_id, vipc_frame_id_extra,
                    frame_id, frame_drop, timestamp_eof, model_execution_time, valid, model_meta)
  fill_driving_model_data(base_msg, net_output_data, action, vipc_frame_id, vipc_frame_id_extra,
                          frame_drop, model_execution_time, valid)

def fill_pose_msg(msg: capnp._DynamicStructBuilder, net_output_data: dict[str, np.ndarray],
                  vipc_frame_id: int, vipc_dropped_frames: int, timestamp_eof: int, live_calib_seen: bool) -> None:
  msg.valid = live_calib_seen & (vipc_dropped_frames < 1)
  cameraOdometry = msg.cameraOdometry

  cameraOdometry.frameId = vipc_frame_id
  cameraOdometry.timestampEof = timestamp_eof

  cameraOdometry.trans = net_output_data['pose'][0,:3].tolist()
  cameraOdometry.rot = net_output_data['pose'][0,3:].tolist()
  cameraOdometry.wideFromDeviceEuler = net_output_data['wide_from_device_euler'][0,:].tolist()
  cameraOdometry.roadTransformTrans = net_output_data['road_transform'][0,:3].tolist()
  cameraOdometry.transStd = net_output_data['pose_stds'][0,:3].tolist()
  cameraOdometry.rotStd = net_output_data['pose_stds'][0,3:].tolist()
  cameraOdometry.wideFromDeviceEulerStd = net_output_data['wide_from_device_euler_stds'][0,:].tolist()
  cameraOdometry.roadTransformTransStd = net_output_data['road_transform_stds'][0,:3].tolist()
