import colorsys
import numpy as np
import raylib_nb as rl
from openpilot.cereal import messaging
from opendbc.car.structs import car
from dataclasses import dataclass, field
from openpilot.common.params import Params
from openpilot.selfdrive.locationd.calibrationd import HEIGHT_INIT
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.polygon import draw_polygon, Gradient
from openpilot.system.ui.widgets import Widget

from openpilot.selfdrive.ui.sunnypilot.onroad.model_renderer import ChevronMetrics, ModelRendererSP

CLIP_MARGIN = 500
MIN_DRAW_DISTANCE = 10.0
MAX_DRAW_DISTANCE = 100.0
_IDX_N = ModelConstants.IDX_N
_X_IDXS_F32 = np.array(ModelConstants.X_IDXS, dtype=np.float32)
_ZERO_DRAW_OFFSET = np.zeros(2, dtype=np.float32)

STOCK_PATH_GRADIENT = Gradient(
  start=(0.0, 1.0),
  end=(0.0, 0.0),
  colors=[rl.Color(13, 248, 122, 102), rl.Color(114, 255, 92, 89), rl.Color(114, 255, 92, 0)],
  stops=[0.0, 0.5, 1.0],
)


@dataclass
class ModelPoints:
  raw_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))
  projected_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float32))


@dataclass
class LeadVehicle:
  glow: list[tuple[float, float]] = field(default_factory=list)
  chevron: list[tuple[float, float]] = field(default_factory=list)
  fill_alpha: int = 0


class ModelRenderer(Widget, ChevronMetrics, ModelRendererSP):
  LANE_LINE_WIDTHS = (0.025, 0.025, 0.025, 0.025)
  ROAD_EDGE_WIDTH = 0.025

  def __init__(self):
    Widget.__init__(self)
    ChevronMetrics.__init__(self)
    ModelRendererSP.__init__(self)
    self._longitudinal_control = False
    self._lane_line_probs = np.zeros(4, dtype=np.float32)
    self._road_edge_stds = np.zeros(2, dtype=np.float32)
    self._lead_vehicles = [LeadVehicle(), LeadVehicle()]
    self._path_offset_z = HEIGHT_INIT[0]
    self._counter = -1
    self._camera_offset = ui_state.params.get("CameraOffset", return_default=True) if ui_state.active_bundle else 0.0
    self._path_half_width = 0.9  # m

    # Initialize ModelPoints objects
    self._path = ModelPoints()
    self._lane_lines = [ModelPoints() for _ in range(4)]
    self._road_edges = [ModelPoints() for _ in range(2)]
    self._acceleration_x = np.empty((0,), dtype=np.float32)

    # Preallocated 3D raw-point scratch buffers (lane lines & road edges share constant X_IDXS)
    self._path_raw_buf = np.empty((_IDX_N, 3), dtype=np.float32)
    self._lane_line_raw_bufs = [np.empty((_IDX_N, 3), dtype=np.float32) for _ in range(4)]
    self._road_edge_raw_bufs = [np.empty((_IDX_N, 3), dtype=np.float32) for _ in range(2)]
    for buf in (*self._lane_line_raw_bufs, *self._road_edge_raw_bufs):
      buf[:, 0] = _X_IDXS_F32

    # Transform matrix (3x3 for car space to screen space)
    self._car_space_transform = np.zeros((3, 3), dtype=np.float32)
    self._transform_dirty = True
    self._path_dirty = False
    self._clip_region = rl.Rectangle(0, 0, 0, 0)

    self._path_gradient = Gradient(
      start=(0.0, 1.0),  # Bottom of path
      end=(0.0, 0.0),  # Top of path
      colors=[],
      stops=[],
    )

    # Get longitudinal control setting from car parameters
    if car_params := Params().get("CarParams"):
      cp = messaging.log_from_bytes(car_params, car.CarParams)
      self._longitudinal_control = cp.openpilotLongitudinalControl

  def set_transform(self, transform: np.ndarray):
    self._car_space_transform = transform.astype(np.float32)
    self._transform_dirty = True

  def _draw_offset(self) -> np.ndarray:
    return _ZERO_DRAW_OFFSET

  def _render(self, rect: rl.Rectangle):
    sm = ui_state.sm

    # Check if data is up-to-date
    if not ui_state.received_since_started("extrinsicsCalibration") or not ui_state.received_since_started("modelV2"):
      return

    # Set up clipping region
    self._clip_region = rl.Rectangle(
      rect.x - CLIP_MARGIN, rect.y - CLIP_MARGIN, rect.width + 2 * CLIP_MARGIN, rect.height + 2 * CLIP_MARGIN
    )

    # Update state
    extrinsics_calibration = sm['extrinsicsCalibration']
    self._path_offset_z = extrinsics_calibration.height[0] if extrinsics_calibration.height else HEIGHT_INIT[0]

    if self._counter % 60 == 0:
      self._camera_offset = ui_state.params.get("CameraOffset", return_default=True) if ui_state.active_bundle else 0.0
    self._counter += 1
    self._path_half_width = self._get_path_half_width()

    if sm.updated['carParams']:
      self._longitudinal_control = sm['carParams'].openpilotLongitudinalControl

    model = sm['modelV2']
    radar_state = sm['radarState'] if sm.valid['radarState'] else None
    lead_one = radar_state.leadOne if radar_state else None
    render_lead_indicator = self._longitudinal_control and radar_state is not None

    # Update model data when needed
    model_updated = sm.updated['modelV2']
    radar_updated = sm.updated['radarState']
    blendful_updated = sm.updated['modelDataV2SP']
    lanes_dirty = model_updated or self._transform_dirty
    path_dirty = lanes_dirty or radar_updated or self._path_dirty
    if path_dirty or blendful_updated:
      if model_updated:
        self._update_raw_points(model)

      path_x_array = self._path.raw_points[:, 0]
      if path_x_array.size == 0:
        return

      self._update_model(
        lead_one,
        path_x_array,
        update_lanes=lanes_dirty,
        update_blendful=lanes_dirty or blendful_updated,
        update_path=path_dirty,
      )
      if render_lead_indicator and (lanes_dirty or radar_updated):
        self._update_leads(radar_state, path_x_array)
      self._transform_dirty = False
      self._path_dirty = False

    # Draw elements
    self._draw_lane_lines()
    self._draw_path()
    self.blendful.draw(self._rect)

    if render_lead_indicator and radar_state:
      self._draw_lead_indicator()
      self.chevron_metrics.draw_lead_status(sm, radar_state, self._rect, self._lead_vehicles)

  def _update_raw_points(self, model):
    """Update raw 3D points from model data"""
    cam_off = self._camera_offset

    pos = model.position
    pos_x = pos.x
    n_pos = len(pos_x)
    if n_pos == _IDX_N:
      buf = self._path_raw_buf
      buf[:, 0] = pos_x
      buf[:, 1] = pos.y
      if cam_off != 0.0:
        buf[:, 1] += cam_off
      buf[:, 2] = pos.z
      self._path.raw_points = buf
    elif n_pos == 0:
      self._path.raw_points = np.empty((0, 3), dtype=np.float32)
    else:
      buf = np.empty((n_pos, 3), dtype=np.float32)
      buf[:, 0] = pos_x
      buf[:, 1] = pos.y
      if cam_off != 0.0:
        buf[:, 1] += cam_off
      buf[:, 2] = pos.z
      self._path.raw_points = buf

    for i, lane_line in enumerate(model.laneLines):
      ll_y = lane_line.y
      n_ll = len(ll_y)
      if n_ll == _IDX_N:
        buf = self._lane_line_raw_bufs[i]
        buf[:, 1] = ll_y
        if cam_off != 0.0:
          buf[:, 1] += cam_off
        buf[:, 2] = lane_line.z
        self._lane_lines[i].raw_points = buf
      elif n_ll == 0:
        self._lane_lines[i].raw_points = np.empty((0, 3), dtype=np.float32)
      else:
        buf = np.empty((n_ll, 3), dtype=np.float32)
        buf[:, 0] = lane_line.x
        buf[:, 1] = ll_y
        if cam_off != 0.0:
          buf[:, 1] += cam_off
        buf[:, 2] = lane_line.z
        self._lane_lines[i].raw_points = buf

    for i, road_edge in enumerate(model.roadEdges):
      re_y = road_edge.y
      n_re = len(re_y)
      if n_re == _IDX_N:
        buf = self._road_edge_raw_bufs[i]
        buf[:, 1] = re_y
        if cam_off != 0.0:
          buf[:, 1] += cam_off
        buf[:, 2] = road_edge.z
        self._road_edges[i].raw_points = buf
      elif n_re == 0:
        self._road_edges[i].raw_points = np.empty((0, 3), dtype=np.float32)
      else:
        buf = np.empty((n_re, 3), dtype=np.float32)
        buf[:, 0] = road_edge.x
        buf[:, 1] = re_y
        if cam_off != 0.0:
          buf[:, 1] += cam_off
        buf[:, 2] = road_edge.z
        self._road_edges[i].raw_points = buf

    lane_line_probs = model.laneLineProbs
    if len(lane_line_probs) == len(self._lane_line_probs):
      self._lane_line_probs[:] = lane_line_probs
    else:
      self._lane_line_probs = np.array(lane_line_probs, dtype=np.float32)

    road_edge_stds = model.roadEdgeStds
    if len(road_edge_stds) == len(self._road_edge_stds):
      self._road_edge_stds[:] = road_edge_stds
    else:
      self._road_edge_stds = np.array(road_edge_stds, dtype=np.float32)

    accel_x = model.acceleration.x
    if len(accel_x) == len(self._acceleration_x):
      self._acceleration_x[:] = accel_x
    else:
      self._acceleration_x = np.array(accel_x, dtype=np.float32)

  def _update_leads(self, radar_state, path_x_array):
    """Update positions of lead vehicles"""
    self._lead_vehicles = [LeadVehicle(), LeadVehicle()]
    leads = [radar_state.leadOne, radar_state.leadTwo]

    for i, lead_data in enumerate(leads):
      if lead_data and lead_data.present:
        d_rel, y_rel, v_rel = lead_data.dRel, lead_data.yRel, lead_data.vRel
        idx = self._get_path_length_idx(path_x_array, d_rel)

        # Get z-coordinate from path at the lead vehicle position
        z = self._path.raw_points[idx, 2] if idx < len(self._path.raw_points) else 0.0
        point = self._map_to_screen(d_rel, -y_rel + self._camera_offset, z + self._path_offset_z)
        if point:
          self._lead_vehicles[i] = self._update_lead_vehicle(d_rel, v_rel, point, self._rect)

  def _update_model(self, lead, path_x_array, update_lanes: bool = True, update_blendful: bool | None = None, update_path: bool = True):
    """Update model visualization data based on model message"""
    if update_blendful is None:
      update_blendful = update_lanes

    max_distance = float(path_x_array[-1])
    if max_distance < MIN_DRAW_DISTANCE:
      max_distance = MIN_DRAW_DISTANCE
    elif max_distance > MAX_DRAW_DISTANCE:
      max_distance = MAX_DRAW_DISTANCE

    if update_lanes or update_blendful:
      lane_max_idx = self._get_path_length_idx(self._lane_lines[0].raw_points[:, 0], max_distance)
      if update_lanes:
        # Update lane lines using raw points
        for i, lane_line in enumerate(self._lane_lines):
          lane_line.projected_points = self._map_line_to_polygon(
            lane_line.raw_points, self.LANE_LINE_WIDTHS[i] * self._lane_line_probs[i], 0.0, lane_max_idx, max_distance
          )

        # Update road edges using raw points
        for road_edge in self._road_edges:
          road_edge.projected_points = self._map_line_to_polygon(road_edge.raw_points, self.ROAD_EDGE_WIDTH, 0.0, lane_max_idx, max_distance)
      if update_blendful:
        self.blendful.update(self, lane_max_idx, max_distance)

    if not update_path:
      return

    # Update path using raw points
    if lead and lead.present:
      lead_d = lead.dRel * 2.0
      lead_max = lead_d - min(lead_d * 0.35, 10.0)
      if lead_max < 0.0:
        max_distance = 0.0
      elif lead_max < max_distance:
        max_distance = lead_max

    max_idx = self._get_path_length_idx(path_x_array, max_distance)
    self._path.projected_points = self._map_line_to_polygon(
      self._path.raw_points, self._path_half_width, self._path_offset_z, max_idx, max_distance, allow_invert=False
    )

    self._update_path_gradient()

  def _update_path_gradient(self):
    if not self._longitudinal_control:
      return

    path_pts = self._path.projected_points
    max_len = min(len(path_pts) // 2, len(self._acceleration_x))
    offset_y = float(self._draw_offset()[1])
    rect_y = self._rect.y
    rect_h = self._rect.height
    rect_y_max = rect_y + rect_h
    accel_x = self._acceleration_x

    segment_colors = []
    gradient_stops = []

    i = 0
    while i < max_len:
      # Some points (screen space) are out of frame (rect space)
      track_y = float(path_pts[i, 1]) + offset_y
      if track_y < rect_y or track_y > rect_y_max:
        i += 1
        continue

      # Calculate color based on acceleration (0 is bottom, 1 is top)
      lin_grad_point = 1.0 - (track_y - rect_y) / rect_h

      # speed up: 120, slow down: 0
      ax = float(accel_x[i])
      path_hue = 60.0 + ax * 35.0
      if path_hue < 0.0:
        path_hue = 0.0
      elif path_hue > 120.0:
        path_hue = 120.0

      saturation = abs(ax * 1.5)
      if saturation > 1.0:
        saturation = 1.0
      lightness = 0.95 + saturation * (0.62 - 0.95)
      if lin_grad_point <= 0.375:
        alpha = 0.4
      elif lin_grad_point >= 0.75:
        alpha = 0.0
      else:
        alpha = 0.4 + (lin_grad_point - 0.375) * (-0.4 / 0.375)

      # Use HSL to RGB conversion
      color = self._hsla_to_color(path_hue / 360.0, saturation, lightness, alpha)

      gradient_stops.append(lin_grad_point)
      segment_colors.append(color)

      # Skip a point, unless next is last
      i += 1 + (1 if (i + 2) < max_len else 0)

    # Store the gradient in the path object
    self._path_gradient = Gradient(
      start=(0.0, 1.0),  # Bottom of path
      end=(0.0, 0.0),  # Top of path
      colors=segment_colors,
      stops=gradient_stops,
    )

  def _update_lead_vehicle(self, d_rel, v_rel, point, rect):
    speed_buff, lead_buff = 10.0, 40.0

    # Calculate fill alpha
    fill_alpha = 0
    if d_rel < lead_buff:
      fill_alpha = 255 * (1.0 - (d_rel / lead_buff))
      if v_rel < 0:
        fill_alpha += 255 * (-1 * (v_rel / speed_buff))
      fill_alpha = min(fill_alpha, 255)

    # Calculate size and position
    sz = np.clip((25 * 30) / (d_rel / 3 + 30), 15.0, 30.0) * 2.35
    x = np.clip(point[0], 0.0, rect.width - sz / 2)
    y = min(point[1], rect.height - sz * 0.6)

    g_xo = sz / 5
    g_yo = sz / 10

    glow = [(x + (sz * 1.35) + g_xo, y + sz + g_yo), (x, y - g_yo), (x - (sz * 1.35) - g_xo, y + sz + g_yo)]
    chevron = [(x + (sz * 1.25), y + sz), (x, y), (x - (sz * 1.25), y + sz)]

    return LeadVehicle(glow=glow, chevron=chevron, fill_alpha=int(fill_alpha))

  def _draw_lane_lines(self):
    """Draw lane lines and road edges"""
    for i, lane_line in enumerate(self._lane_lines):
      if lane_line.projected_points.size == 0:
        continue

      p = float(self._lane_line_probs[i])
      alpha = 0.0 if p < 0.0 else (0.7 if p > 0.7 else p)
      color = rl.Color(255, 255, 255, int(alpha * 255))
      draw_polygon(self._rect, lane_line.projected_points, color)

    for i, road_edge in enumerate(self._road_edges):
      if road_edge.projected_points.size == 0:
        continue

      v = 1.0 - float(self._road_edge_stds[i])
      alpha = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
      color = rl.Color(255, 0, 0, int(alpha * 255))
      draw_polygon(self._rect, road_edge.projected_points, color)

  def _draw_path(self):
    if not self._path.projected_points.size:
      return

    if ui_state.rainbow_path and self._lateral_active:
      self.rainbow_path.draw_rainbow_path(self._rect, self._path)
      return

    if not self._longitudinal_control:
      draw_polygon(self._rect, self._path.projected_points, gradient=STOCK_PATH_GRADIENT)
    elif len(self._path_gradient.colors) > 1:
      draw_polygon(self._rect, self._path.projected_points, gradient=self._path_gradient)
    else:
      draw_polygon(self._rect, self._path.projected_points, rl.Color(255, 255, 255, 30))

  def _draw_lead_indicator(self):
    # Draw lead vehicles if available
    for lead in self._lead_vehicles:
      if not lead.glow or not lead.chevron:
        continue

      rl.draw_triangle_fan(lead.glow, len(lead.glow), rl.Color(218, 202, 37, 255))
      rl.draw_triangle_fan(lead.chevron, len(lead.chevron), rl.Color(201, 34, 49, lead.fill_alpha))

  @staticmethod
  def _get_path_length_idx(pos_x_array: np.ndarray, path_distance: float) -> int:
    """Get the index corresponding to the given path distance"""
    if len(pos_x_array) == 0:
      return 0
    indices = np.where(pos_x_array <= path_distance)[0]
    return indices[-1] if indices.size > 0 else 0

  def _map_to_screen(self, in_x, in_y, in_z):
    """Project a point in car space to screen space"""
    input_pt = np.array([in_x, in_y, in_z])
    pt = self._car_space_transform @ input_pt

    if abs(pt[2]) < 1e-6:
      return None

    x, y = pt[0] / pt[2], pt[1] / pt[2]

    clip = self._clip_region
    if not (clip.x <= x <= clip.x + clip.width and clip.y <= y <= clip.y + clip.height):
      return None

    return (x, y)

  def _map_line_to_polygon(self, line: np.ndarray, y_off: float, z_off: float, max_idx: int, max_distance: float, allow_invert: bool = True) -> np.ndarray:
    """Convert 3D line to 2D polygon for rendering."""
    if line.shape[0] == 0:
      return np.empty((0, 2), dtype=np.float32)

    # Slice points and filter non-negative x-coordinates
    points = line[:max_idx + 1]

    # Interpolate around max_idx so path end is smooth (max_distance is always >= p0.x)
    if 0 < max_idx < line.shape[0] - 1:
      p0 = line[max_idx]
      p1 = line[max_idx + 1]
      x0, x1 = p0[0], p1[0]
      interp_y = np.interp(max_distance, [x0, x1], [p0[1], p1[1]])
      interp_z = np.interp(max_distance, [x0, x1], [p0[2], p1[2]])
      interp_point = np.array([max_distance, interp_y, interp_z], dtype=points.dtype)
      points = np.concatenate((points, interp_point[None, :]), axis=0)

    points = points[points[:, 0] >= 0]
    if points.shape[0] == 0:
      return np.empty((0, 2), dtype=np.float32)

    N = points.shape[0]
    # Generate left and right 3D points in one array using broadcasting
    offsets = np.array([[0, -y_off, z_off], [0, y_off, z_off]], dtype=np.float32)
    points_3d = points[None, :, :] + offsets[:, None, :]  # Shape: 2xNx3
    points_3d = points_3d.reshape(2 * N, 3)  # Shape: (2*N)x3

    # Transform all points to projected space in one operation
    proj = self._car_space_transform @ points_3d.T  # Shape: 3x(2*N)
    proj = proj.reshape(3, 2, N)
    left_proj = proj[:, 0, :]
    right_proj = proj[:, 1, :]

    # Filter points where z is sufficiently large
    valid_proj = (np.abs(left_proj[2]) >= 1e-6) & (np.abs(right_proj[2]) >= 1e-6)
    if not np.any(valid_proj):
      return np.empty((0, 2), dtype=np.float32)

    # Compute screen coordinates
    left_screen = left_proj[:2, valid_proj] / left_proj[2, valid_proj][None, :]
    right_screen = right_proj[:2, valid_proj] / right_proj[2, valid_proj][None, :]

    # Define clip region bounds
    clip = self._clip_region
    x_min, x_max = clip.x, clip.x + clip.width
    y_min, y_max = clip.y, clip.y + clip.height

    # Filter points within clip region
    left_in_clip = (
      (left_screen[0] >= x_min) & (left_screen[0] <= x_max) &
      (left_screen[1] >= y_min) & (left_screen[1] <= y_max)
    )
    right_in_clip = (
      (right_screen[0] >= x_min) & (right_screen[0] <= x_max) &
      (right_screen[1] >= y_min) & (right_screen[1] <= y_max)
    )
    both_in_clip = left_in_clip & right_in_clip

    if not np.any(both_in_clip):
      return np.empty((0, 2), dtype=np.float32)

    # Select valid and clipped points
    left_screen = left_screen[:, both_in_clip]
    right_screen = right_screen[:, both_in_clip]

    # Handle Y-coordinate inversion on hills
    if not allow_invert and left_screen.shape[1] > 1:
      y = left_screen[1, :]  # y-coordinates
      keep = y == np.minimum.accumulate(y)
      if not np.any(keep):
        return np.empty((0, 2), dtype=np.float32)
      left_screen = left_screen[:, keep]
      right_screen = right_screen[:, keep]

    return np.vstack((left_screen.T, right_screen[:, ::-1].T)).astype(np.float32)

  @staticmethod
  def _hsla_to_color(h, s, l, a):
    rgb = colorsys.hls_to_rgb(h, l, s)
    return rl.Color(
      int(rgb[0] * 255),
      int(rgb[1] * 255),
      int(rgb[2] * 255),
      int(a * 255)
    )
