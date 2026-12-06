"""
Copyright (c) 2021-, rav4kumar, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.common.params import Params

NEARSIDE_PROB = 0.2
EDGE_PROB = 0.35
EDGE_REACTION_TIME = 1.0
EDGE_CLEAR_TIME = 0.3
MIN_SPEED = 20 * CV.MPH_TO_MS
VEHICLE_EDGE_MARGIN = 1.08
EDGE_CLEARANCE = 3.7


class RoadEdgeLaneChangeController:
  def __init__(self):
    self.params = Params()
    self.enabled = self.params.get_bool("RoadEdgeLaneChangeEnabled")
    self.param_read_counter = 0
    self._params_thread_started = False
    self.left_edge_detected = False
    self.right_edge_detected = False
    self.left_edge_timer = 0.0
    self.right_edge_timer = 0.0
    self.left_clear_timer = 0.0
    self.right_clear_timer = 0.0

  def read_params(self) -> None:
    self.enabled = self.params.get_bool("RoadEdgeLaneChangeEnabled")

  def update_params(self) -> None:
    if self._params_thread_started:
      return
    if self.param_read_counter % 50 == 0:
      self.read_params()
    self.param_read_counter += 1

  def reset(self) -> None:
    self.left_edge_detected = False
    self.right_edge_detected = False
    self.left_edge_timer = 0.0
    self.right_edge_timer = 0.0
    self.left_clear_timer = 0.0
    self.right_clear_timer = 0.0

  def _update_scalars(self, left_edge_std: float, right_edge_std: float,
                      left_lane_prob: float, right_lane_prob: float,
                      left_clearance: float, right_clearance: float) -> None:
    left_edge_prob = 1.0 - left_edge_std
    if left_edge_prob < 0.0:
      left_edge_prob = 0.0
    elif left_edge_prob > 1.0:
      left_edge_prob = 1.0
    right_edge_prob = 1.0 - right_edge_std
    if right_edge_prob < 0.0:
      right_edge_prob = 0.0
    elif right_edge_prob > 1.0:
      right_edge_prob = 1.0

    left_cond = left_edge_prob > EDGE_PROB and left_lane_prob < NEARSIDE_PROB and left_clearance < EDGE_CLEARANCE
    right_cond = right_edge_prob > EDGE_PROB and right_lane_prob < NEARSIDE_PROB and right_clearance < EDGE_CLEARANCE

    if left_cond:
      self.left_edge_timer = min(self.left_edge_timer + DT_MDL, EDGE_REACTION_TIME + EDGE_CLEAR_TIME)
      self.left_clear_timer = 0.0
      if self.left_edge_timer > EDGE_REACTION_TIME:
        self.left_edge_detected = True
    else:
      self.left_clear_timer += DT_MDL
      if self.left_clear_timer > EDGE_CLEAR_TIME:
        self.left_edge_timer = 0.0
        self.left_edge_detected = False

    if right_cond:
      self.right_edge_timer = min(self.right_edge_timer + DT_MDL, EDGE_REACTION_TIME + EDGE_CLEAR_TIME)
      self.right_clear_timer = 0.0
      if self.right_edge_timer > EDGE_REACTION_TIME:
        self.right_edge_detected = True
    else:
      self.right_clear_timer += DT_MDL
      if self.right_clear_timer > EDGE_CLEAR_TIME:
        self.right_edge_timer = 0.0
        self.right_edge_detected = False

  def update(self, road_edge_stds, lane_line_probs, v_ego: float, road_edges=None) -> None:
    self.update_params()

    if not self.enabled or v_ego < MIN_SPEED:
      self.reset()
      return

    if road_edges is not None and len(road_edges) == 2 and len(road_edges[0].y) > 0 and len(road_edges[1].y) > 0:
      left_clearance = abs(road_edges[0].y[0]) - VEHICLE_EDGE_MARGIN
      right_clearance = abs(road_edges[1].y[0]) - VEHICLE_EDGE_MARGIN
    else:
      left_clearance = 0.0
      right_clearance = 0.0

    self._update_scalars(road_edge_stds[0], road_edge_stds[1], lane_line_probs[0], lane_line_probs[3],
                         left_clearance, right_clearance)

  def update_from_outputs(self, net_output_data, v_ego: float) -> tuple[bool, bool]:
    self.update_params()

    if not self.enabled or v_ego < MIN_SPEED:
      self.reset()
      return False, False

    road_edge_stds = net_output_data['road_edges_stds']
    lane_line_probs = net_output_data['lane_lines_prob']
    road_edges = net_output_data['road_edges']
    self._update_scalars(
      float(road_edge_stds[0, 0, 0, 0]),
      float(road_edge_stds[0, 1, 0, 0]),
      float(lane_line_probs[0, 1]),
      float(lane_line_probs[0, 7]),
      abs(float(road_edges[0, 0, 0, 0])) - VEHICLE_EDGE_MARGIN,
      abs(float(road_edges[0, 1, 0, 0])) - VEHICLE_EDGE_MARGIN,
    )
    return self.left_edge_detected, self.right_edge_detected

  def update_and_fill(self, modelv2, mdv2sp, v_ego):
    self.update(modelv2.roadEdgeStds, modelv2.laneLineProbs, v_ego, modelv2.roadEdges)
    mdv2sp.leftLaneChangeEdgeBlock = self.left_edge_detected
    mdv2sp.rightLaneChangeEdgeBlock = self.right_edge_detected
    return self.left_edge_detected, self.right_edge_detected
