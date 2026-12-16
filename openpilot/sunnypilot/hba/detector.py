"""Pure-NumPy NV12 YUV vision detector for High Beam Assist (HBA).

Designed to run at ~10 Hz on LITTLE/Silver cores (0-3) in <3 ms/frame with zero
OpenCV dependency, directly consuming camerad's NV12 Y/U/V buffers.

Separates:
  - Oncoming vehicle headlights (pairs or road-corridor single/motorcycle lights)
  - Same-direction red taillights (NV12 high-V / low-U chroma in road corridor)
  - Overhead streetlights & well-lit urban corridors
  - Retroreflective road signs (yellow diamond chroma + elevated shoulder white signs)
  - Off-road porch/house lights outside the curve-projected road corridor
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


@dataclass(frozen=True)
class LightBlob:
  cx: float          # normalized x in [0, 1]
  cy: float          # normalized y in [0, 1]
  w: float           # normalized width
  h: float           # normalized height
  area_px: int       # pixel count in analysis grid
  peak_y: float      # peak luma [0..255]
  mean_y: float      # mean luma [0..255]
  mean_u: float      # mean Cb [0..255] (128 = neutral; <108 = yellow/warm)
  mean_v: float      # mean Cr [0..255] (128 = neutral; >155 = red)
  ring_y: float      # mean luma of tight surrounding ring (~0.6% frame width)
  ring_u: float      # mean Cb of tight surrounding ring
  kind: str          # 'headlight', 'taillight', 'streetlight', 'sign_yellow', 'sign_white', 'porch', 'ambiguous'
  outer_y: float = 0.0       # mean luma of outer optical bloom annulus (~0.6%..1.9% frame width, excluding bright cores)
  local_bg_y: float = 0.0    # median local background luma at same elevation (invariant to range & lit asphalt)
  fill_ratio: float = 0.0    # area / (bw_px * bh_px) rectangularity metric


@dataclass(frozen=True)
class VisionDetection:
  oncoming_vehicle: bool          # Confirmed oncoming headlight pair or road-corridor vehicle
  taillight_vehicle: bool         # Confirmed red taillights in road corridor
  ambiguous_corridor_light: bool  # Weak/single uncertain light near road horizon (defer to stock HBA if stock dims)
  urban_lit: bool                 # Well-lit street / town / gas-station canopy / daytime
  is_dark_road: bool              # Road is genuinely dark enough for high beams
  overhead_light_count: int
  noncar_light_count: int         # Signs / porch lights / overhead lights seen
  ambient_luma: float             # Median upper-corridor background luma
  horizon_y: float                # Normalized horizon y used
  corridor_center_x: float        # Normalized vanishing/corridor center x used
  blobs: tuple[LightBlob, ...] = field(default_factory=tuple)
  strong_distractor_count: int | None = None  # Substantial signs/barrels/streetlights (excludes tiny shoulder reflectors)
  barrel_count: int = 0                       # Confirmed orange+white striped construction barrels
  wide_oncoming: bool = False                 # Wide-angle flank oncoming headlight detection
  wide_taillight: bool = False                # Wide-angle flank passing/adjacent vehicle taillight detection
  mean_scene_luma: float = 0.0                # Mean ROI luma (diagnostics)


def _extract_blobs(
  mask: np.ndarray,
  y_roi: np.ndarray,
  u_roi: np.ndarray,
  v_roi: np.ndarray,
  y0_px: int,
  x0_px: int,
  full_w: int,
  full_h: int,
  min_area: int = 2,
  max_blobs: int = 32,
) -> list[tuple[float, float, float, float, int, float, float, float, float, float, float, float, float, float]]:
  """Fast 8-connected component extraction via vectorized row-run union-find (pure NumPy)."""
  if not mask.any():
    return []

  h_roi, w_roi = mask.shape
  stride_p = w_roi + 2
  padded = np.zeros((h_roi, stride_p), dtype=np.bool_)
  padded[:, 1:-1] = mask
  flat = padded.ravel()
  changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
  if changes.size == 0:
    return []

  starts = changes[0::2]
  ends = changes[1::2]
  run_lens = ends - starts
  total_px = int(run_lens.sum())

  # If scene is massively flooded (daytime or giant bright glare), return one synthetic canopy blob
  if total_px > 5000:
    ys, xs = np.nonzero(mask)
    m_y = float(y_roi[ys, xs].mean())
    m_u = float(u_roi[ys, xs].mean())
    return [(
      (x0_px + float(xs.mean())) / full_w,
      (y0_px + float(ys.mean())) / full_h,
      float(xs.max() - xs.min() + 1) / full_w,
      float(ys.max() - ys.min() + 1) / full_h,
      total_px,
      float(y_roi[ys, xs].max()),
      m_y,
      m_u,
      float(v_roi[ys, xs].mean()),
      m_y,
      m_u,
      m_y,
      m_y,
      1.0,
    )]

  r_y = (starts // stride_p).tolist()
  r_x0 = ((starts % stride_p) - 1).tolist()
  r_x1 = ((ends % stride_p) - 1).tolist()
  n_runs = len(r_y)

  # Linear two-pointer union-find across adjacent rows (8-connected: a0 <= b1 and b0 <= a1)
  parent = list(range(n_runs))

  def find(x: int) -> int:
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    return x

  prev_row = -2
  prev_start = 0
  prev_end = 0
  idx = 0
  while idx < n_runs:
    cur_row = r_y[idx]
    cur_start = idx
    while idx < n_runs and r_y[idx] == cur_row:
      idx += 1
    cur_end = idx

    if cur_row == prev_row + 1:
      pi = prev_start
      ci = cur_start
      while pi < prev_end and ci < cur_end:
        ax0, ax1 = r_x0[pi], r_x1[pi]
        bx0, bx1 = r_x0[ci], r_x1[ci]
        if ax0 <= bx1 and bx0 <= ax1:
          ra = find(pi)
          rb = find(ci)
          if ra != rb:
            parent[rb] = ra
        if ax1 < bx1:
          pi += 1
        elif bx1 < ax1:
          ci += 1
        else:
          pi += 1
          ci += 1

    prev_row = cur_row
    prev_start = cur_start
    prev_end = cur_end

  # Group runs by root component
  groups: dict[int, list[int]] = {}
  for i in range(n_runs):
    rt = find(i)
    grp = groups.get(rt)
    if grp is None:
      groups[rt] = [i]
    else:
      grp.append(i)

  ring_pad = max(2, int(round(0.006 * full_w)))
  outer_pad = max(5, int(round(0.019 * full_w)))
  bg_pad_x = max(14, int(round(0.055 * full_w)))
  bg_pad_y = max(6, int(round(0.025 * full_h)))
  outer_step = 2 if outer_pad >= 8 else 1
  bg_step_x = 4 if bg_pad_x >= 24 else 2
  raw_blobs = []
  for run_ids in groups.values():
    area = 0
    y_min = h_roi
    y_max = 0
    x_min = w_roi
    x_max = 0
    for rid in run_ids:
      ry = r_y[rid]
      rx0 = r_x0[rid]
      rx1 = r_x1[rid]
      area += rx1 - rx0
      if ry < y_min:
        y_min = ry
      if ry > y_max:
        y_max = ry
      if rx0 < x_min:
        x_min = rx0
      if rx1 - 1 > x_max:
        x_max = rx1 - 1

    if area < min_area:
      continue

    bh_px = y_max - y_min + 1
    bw_px = x_max - x_min + 1
    cm = np.zeros((bh_px, bw_px), dtype=np.bool_)
    for rid in run_ids:
      cm[r_y[rid] - y_min, r_x0[rid] - x_min : r_x1[rid] - x_min] = True

    y_sub = y_roi[y_min:y_max + 1, x_min:x_max + 1]
    u_sub = u_roi[y_min:y_max + 1, x_min:x_max + 1]
    v_sub = v_roi[y_min:y_max + 1, x_min:x_max + 1]
    ay, ax = np.nonzero(cm)
    yv = y_sub[ay, ax]
    uv = u_sub[ay, ax]
    vv = v_sub[ay, ax]

    # Luminance-weighted centroid for subpixel stability
    yv_f = yv.astype(np.float32)
    w_sum = float(yv_f.sum())
    if w_sum > 0.0:
      cx_px = x_min + float((ax * yv_f).sum() / w_sum)
      cy_px = y_min + float((ay * yv_f).sum() / w_sum)
    else:
      cx_px = x_min + float(ax.mean())
      cy_px = y_min + float(ay.mean())

    # 1. Measure tight surrounding ring (~0.6% frame width)
    py0 = max(0, y_min - ring_pad)
    py1 = min(h_roi, y_max + ring_pad + 1)
    px0 = max(0, x_min - ring_pad)
    px1 = min(w_roi, x_max + ring_pad + 1)
    ring_m = ~mask[py0:py1, px0:px1]
    if ring_m.any():
      ring_y = float(y_roi[py0:py1, px0:px1][ring_m].mean())
      ring_u = float(u_roi[py0:py1, px0:px1][ring_m].mean())
    else:
      ring_y = float(yv_f.mean())
      ring_u = float(uv.mean())

    # 2. Measure isotropic outer optical bloom annulus (~0.6%..1.9% width, strictly outside tight ring & bright cores)
    #    Using the MEDIAN (not mean) ignores adjacent signs/gantries/text-split sign halves on 1-2 sides
    #    while capturing true 360-degree radial lens/atmospheric bloom of active oncoming headlights!
    #    O(n) uint8 np.partition avoids float64 copies/sorts on ARM64 Silver cores.
    oy0 = max(0, y_min - outer_pad)
    oy1 = min(h_roi, y_max + outer_pad + 1)
    ox0 = max(0, x_min - outer_pad)
    ox1 = min(w_roi, x_max + outer_pad + 1)
    outer_m = ~mask[oy0:oy1, ox0:ox1]
    outer_m[(py0 - oy0):(py1 - oy0), (px0 - ox0):(px1 - ox0)] = False
    if outer_step > 1:
      o_vals = y_roi[oy0:oy1:outer_step, ox0:ox1:outer_step][outer_m[::outer_step, ::outer_step]]
      if o_vals.size == 0 and outer_m.any():
        o_vals = y_roi[oy0:oy1, ox0:ox1][outer_m]
    else:
      o_vals = y_roi[oy0:oy1, ox0:ox1][outer_m]
    if o_vals.size > 0:
      outer_y = float(np.partition(o_vals, o_vals.size // 2)[o_vals.size // 2])
    else:
      outer_y = ring_y

    # 3. Local background median at the same elevation (excluding outer bloom box)
    by0 = max(0, y_min - bg_pad_y)
    by1 = min(h_roi, y_max + bg_pad_y + 1)
    bx0 = max(0, x_min - bg_pad_x)
    bx1 = min(w_roi, x_max + bg_pad_x + 1)
    bg_m = ~mask[by0:by1, bx0:bx1]
    bg_m[(oy0 - by0):(oy1 - by0), (ox0 - bx0):(ox1 - bx0)] = False
    b_vals = y_roi[by0:by1:2, bx0:bx1:bg_step_x][bg_m[::2, ::bg_step_x]]
    if b_vals.size == 0 and bg_m.any():
      b_vals = y_roi[by0:by1, bx0:bx1][bg_m]
    if b_vals.size > 0:
      local_bg_y = float(np.partition(b_vals, b_vals.size // 2)[b_vals.size // 2])
    else:
      local_bg_y = outer_y

    fill_ratio = float(area) / float(max(1, bw_px * bh_px))

    raw_blobs.append((
      (x0_px + cx_px) / full_w,
      (y0_px + cy_px) / full_h,
      float(bw_px) / full_w,
      float(bh_px) / full_h,
      area,
      float(yv.max()),
      float(yv_f.mean()),
      float(uv.mean()),
      float(vv.mean()),
      ring_y,
      ring_u,
      outer_y,
      local_bg_y,
      fill_ratio,
    ))

  raw_blobs.sort(key=lambda b: (b[5], b[4]), reverse=True)
  return raw_blobs[:max_blobs]


class HbaVisionDetector:
  """Classifies night road scenes from NV12 Y/U/V planes into traffic vs non-car lights."""

  # Default os04c10 narrow-road camera aspect geometry (works at any resolution via normalized coords)
  def __init__(
    self,
    focal_norm_x: float = 1141.5 / 1344.0,
    focal_norm_y: float = 1141.5 / 760.0,
    wide_focal_norm_x: float = 425.25 / 1344.0,
    wide_focal_norm_y: float = 425.25 / 760.0,
  ):
    self.focal_norm_x = focal_norm_x
    self.focal_norm_y = focal_norm_y
    self.wide_focal_norm_x = wide_focal_norm_x
    self.wide_focal_norm_y = wide_focal_norm_y
    self._prev_corridor_tracks: list[tuple[float, float, int]] = []  # (cx, cy, hits)
    self._prev_taillight_tracks: list[tuple[float, float, int]] = []  # (cx, cy, hits) for persistent distant deep-red LEDs
    self._prev_high_beam_on: bool = False
    self._high_beam_onset_frames: int = 0
    self._pre_high_beam_bright_locs: list[tuple[float, float]] = []

  def reset(self) -> None:
    self._prev_corridor_tracks.clear()
    self._prev_taillight_tracks.clear()
    self._prev_high_beam_on = False
    self._high_beam_onset_frames = 0
    self._pre_high_beam_bright_locs.clear()

  def _road_center_x_at_y(self, cy: float, horizon_y: float, vp_x: float, road_curvature: float) -> float:
    """Shift road corridor center smoothly along curve curvature (rad/m, +left/-right)."""
    dy = max(cy - horizon_y, 0.012)
    # Approximate distance z ~ (h_cam * f_y) / dy, h_cam ~ 1.22 m, capped at model lookahead (~110 m)
    z_m = min(110.0, max(12.0, (1.22 * self.focal_norm_y) / dy))
    # Angular lateral offset of curved road at distance z: lat/z = 0.5 * k * z
    # Positive curvature (left curve) shifts vanishing road center LEFT (-x in image)
    dx_norm = max(-0.24, min(0.24, -0.5 * road_curvature * z_m * self.focal_norm_x))
    return vp_x + dx_norm

  def analyze_yuv(
    self,
    y_plane: np.ndarray,
    u_plane: np.ndarray,
    v_plane: np.ndarray,
    *,
    pitch_rad: float = 0.0,
    yaw_rad: float = 0.0,
    road_curvature: float = 0.0,
    exposure_pct: float | None = None,
    high_conversion_gain: bool | None = None,
    high_beam_currently_on: bool = False,
  ) -> VisionDetection:
    """Analyze half-res or full-res Y, U, V planes (all uint8, same spatial shape).

    Note: for NV12 (Y is HxW, U/V are H/2 x W/2), pass `y[::2, ::2]`, `u`, `v`
    so all three planes share the same (H/2, W/2) resolution with zero copies.
    """
    h, w = y_plane.shape
    # Calibrated horizon and vanishing point matching openpilot vp_from_ke(K @ get_view_frame_from_calib_frame):
    # Positive rpyCalib pitch moves horizon UP (-y); positive rpyCalib yaw moves vanishing point RIGHT (+x).
    cos_yaw = max(math.cos(yaw_rad), 0.5)
    horizon_y = float(np.clip(0.50 - (math.tan(pitch_rad) / cos_yaw) * self.focal_norm_y, 0.36, 0.64))
    vp_x = float(np.clip(0.50 + math.tan(yaw_rad) * self.focal_norm_x, 0.35, 0.65))

    # Analysis ROI excludes top visor/mirror and hood/dash bottom (>74%); keep full horizontal FOV (1%..99%)
    # because narrow_road (~61 deg) has no A-pillars and passing cars enter/exit near x=0.01..0.08!
    y0 = max(0, int((horizon_y - 0.40) * h))
    y1 = min(h, int((horizon_y + 0.24) * h))
    x0 = max(0, int(0.01 * w))
    x1 = min(w, int(0.99 * w))

    y_roi = y_plane[y0:y1, x0:x1]
    u_roi = u_plane[y0:y1, x0:x1]
    v_roi = v_plane[y0:y1, x0:x1]

    # Ambient brightness from upper-half of ROI (4x strided subsample is >20x faster with identical median)
    upper_end = max(1, int((horizon_y + 0.02) * h) - y0)
    upper_sub = y_roi[:upper_end:4, ::4]
    ambient_luma = float(np.median(upper_sub))
    upper_mean_luma = float(np.mean(upper_sub))
    mean_scene_luma = float(np.mean(y_roi[::4, ::4]))

    # Track high-beam OFF -> ON transition for retroreflective sign self-reflection & AE settle handling
    if high_beam_currently_on and not self._prev_high_beam_on:
      self._high_beam_onset_frames = 8  # ~0.8 s window right after high beams snap on
    elif self._high_beam_onset_frames > 0:
      self._high_beam_onset_frames -= 1
    self._prev_high_beam_on = high_beam_currently_on

    # Ambient darkness & daytime / well-lit check — fast short-circuit (<0.4 ms) when already bright/daytime!
    # While high beams are ON, foreground asphalt/trees inside y_roi[upper_end:] are lit by our own beams,
    # so gate on upper-frame luma (and avoid short-circuiting during the ~0.8 s AE settle transient).
    cam_says_day = (
      (high_conversion_gain is False and exposure_pct is not None and exposure_pct < 3.0)
      or (exposure_pct is not None and exposure_pct < 1.2)
    )
    if high_beam_currently_on:
      if self._high_beam_onset_frames > 0:
        is_bright_ambient = ambient_luma >= 64.0 or cam_says_day
      else:
        is_bright_ambient = ambient_luma >= 46.0 or upper_mean_luma >= 62.0 or cam_says_day
    else:
      is_bright_ambient = ambient_luma >= 42.0 or mean_scene_luma >= 58.0 or cam_says_day
    if is_bright_ambient:
      self._prev_corridor_tracks = []
      self._prev_taillight_tracks = []
      return VisionDetection(
        oncoming_vehicle=False,
        taillight_vehicle=False,
        ambiguous_corridor_light=False,
        urban_lit=True,
        is_dark_road=False,
        overhead_light_count=0,
        noncar_light_count=0,
        ambient_luma=ambient_luma,
        horizon_y=horizon_y,
        corridor_center_x=vp_x,
        blobs=(),
        strong_distractor_count=0,
        barrel_count=0,
        mean_scene_luma=mean_scene_luma,
      )

    # 1. Bright-source mask (headlights, signs, streetlights, canopies)
    # Adaptive luma threshold: slightly more sensitive on pitch-black roads to catch distant oncoming crests early
    bright_thresh = 195 if ambient_luma < 14.0 else 215
    bright_mask = y_roi >= bright_thresh

    # 2. Red taillight chroma mask (direct NV12 Cr/Cb):
    #    - Standard branch: catches normal red taillights + orange construction stripes (for barrel pairing).
    #    - Deep-red LED branch: catches dim/distant pure-red LED taillights (Y=40..67, U=104..122, V>=164, dv/du>=2.15)
    #      while strictly excluding dim orange construction signs/barrels (which stay below dv/du ~ 1.92).
    v_i16 = v_roi.astype(np.int16)
    u_i16 = u_roi.astype(np.int16)
    red_std = (y_roi >= 68) & (v_roi >= 156) & (u_roi <= 118) & ((v_i16 - u_i16) >= 48)
    red_deep_led = (
      (y_roi >= 40)
      & (v_roi >= 164)
      & (u_roi >= 104)
      & (u_roi <= 122)
      & (100 * (v_i16 - 128) >= 215 * np.maximum(1, 128 - u_i16))
    )
    red_mask = red_std | red_deep_led

    # Scale min pixel area cleanly with resolution (reference width = 672)
    scale = (w / 672.0) ** 2
    min_bright_px = max(2, int(round(3 * scale)))
    min_red_px = max(2, int(round(2 * scale)))

    raw_bright = _extract_blobs(bright_mask, y_roi, u_roi, v_roi, y0, x0, w, h, min_area=min_bright_px)
    raw_red = _extract_blobs(red_mask, y_roi, u_roi, v_roi, y0, x0, w, h, min_area=min_red_px)

    if not high_beam_currently_on:
      self._pre_high_beam_bright_locs = [(b[0], b[1]) for b in raw_bright]

    h_roi, w_roi = y_roi.shape

    def _has_adjacent_orange_barrel_stripe(cx_n: float, cy_n: float, bw_n: float, bh_n: float) -> bool:
      """Check if a low-bloom white blob is vertically stacked with an orange/red construction barrel stripe."""
      for rb in raw_red:
        rcx, rcy, rbw, rbh = rb[0], rb[1], rb[2], rb[3]
        if (
          abs(cx_n - rcx) <= max(0.015, 0.9 * max(bw_n, rbw))
          and abs(cy_n - rcy) <= max(0.025, 2.2 * (bh_n + rbh))
        ):
          return True
      # Also inspect raw Y/U/V strips directly above & below the white stripe (catches dimmer orange stripes < Y=68)
      bx0 = max(0, int(round((cx_n - 0.5 * bw_n) * w)) - x0)
      bx1 = min(w_roi, int(round((cx_n + 0.5 * bw_n) * w)) - x0 + 1)
      by0 = max(0, int(round((cy_n - 0.5 * bh_n) * h)) - y0)
      by1 = min(h_roi, int(round((cy_n + 0.5 * bh_n) * h)) - y0 + 1)
      if bx1 <= bx0:
        return False
      pad_y = max(3, min(12, (by1 - by0) + 2))
      for sy0, sy1 in ((max(0, by0 - pad_y), by0), (by1, min(h_roi, by1 + pad_y))):
        if sy1 <= sy0:
          continue
        ys = y_roi[sy0:sy1, bx0:bx1]
        us = u_roi[sy0:sy1, bx0:bx1]
        vs = v_roi[sy0:sy1, bx0:bx1]
        # Saturated safety-orange barrel stripe (V>=155, U<=98, V-U>=62); excludes warm halogen headlight bloom (V<=152, V-U<=60)
        om = (ys >= 52) & (us <= 98) & (vs >= 155) & ((vs.astype(np.int16) - us.astype(np.int16)) >= 62)
        if int(om.sum()) >= max(2, int(0.20 * ys.size)):
          return True
      return False

    classified: list[LightBlob] = []
    headlight_candidates: list[tuple[LightBlob, float, float]] = []  # (blob, dx, ang_ar)
    oncoming_pair_pool: list[tuple[LightBlob, float, float, bool]] = []  # (blob, dx, outer_excess, orange_adj)
    taillight_candidates: list[tuple[LightBlob, float]] = []         # (blob, dx)
    white_stripe_locs: list[tuple[float, float, float, float]] = []  # (cx, cy, bw, bh) low-bloom neutral white stripes
    barrel_left_count = 0
    barrel_right_count = 0
    overhead_locs: list[tuple[float, float]] = []
    high_sodium_locs: list[tuple[float, float]] = []
    green_signal_locs: list[tuple[float, float]] = []
    noncar_count = 0
    strong_distractor_count = 0
    large_canopy_area = 0

    for cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v, ring_y, ring_u, outer_y, local_bg_y, fill_ratio in raw_bright:
      dy = cy - horizon_y  # <0 above horizon, >0 below horizon
      road_cx = self._road_center_x_at_y(cy, horizon_y, vp_x, road_curvature)
      dx = cx - road_cx  # <0 left (oncoming lane in RHT), >0 right (ego shoulder)

      # Range-invariant & asphalt-invariant optical bloom metrics
      ring_excess = ring_y - local_bg_y
      outer_excess = outer_y - local_bg_y
      global_outer_excess = outer_y - ambient_luma

      # Record low-bloom neutral-white blobs (potential construction barrel white stripes) for orange-stripe pairing
      if (
        -0.025 <= dy <= 0.16
        and peak_y >= 205.0
        and outer_excess < 7.0
        and 105.0 <= mean_u <= 145.0
        and 115.0 <= mean_v <= 145.0
      ):
        white_stripe_locs.append((cx, cy, bw, bh))

      # Corridor half-width expands with proximity below horizon (perspective projection)
      depth_expand = max(0.0, dy) * 1.45
      left_limit = -(0.14 + depth_expand)       # Oncoming lane + left shoulder crest margin
      right_limit = 0.08 + depth_expand * 0.85  # Ego lane (excludes right-shoulder signs)

      in_road_x = left_limit <= dx <= right_limit
      on_road_plane = -0.030 <= dy <= 0.20

      # Physical angular aspect ratio (>1.0 = physically taller than wide, e.g. vertical signs/chevrons/mileposts)
      ang_w = bw / self.focal_norm_x
      ang_h = bh / self.focal_norm_y
      ang_ar = ang_h / max(ang_w, 1e-5)

      # Pure saturated retroreflective yellow road sign (far more yellow than sodium streetlights: U < 74)
      is_pure_yellow_sign = (mean_u < 74.0) and (mean_v > 130.0) and (dy > -0.10)
      # Yellow/amber warning sign chroma (core yellow, OR slightly saturated core with yellow sharp halo)
      is_yellow_chroma = (
        ((mean_u < 106.0) and (mean_v > 130.0) and ((mean_v - mean_u) > 26.0))
        or ((mean_u < 112.0) and (ring_u < 114.0) and (ring_y < 88.0) and (dx > 0.005))
      )
      # Pure green traffic light (elevated well above horizon or glowing; excludes right-shoulder green exit signs)
      is_green_signal = (
        (mean_v < 98.0)
        and (peak_y >= 205.0)
        and (area <= int(60 * scale))
        and (abs(dx) <= 0.25)
        and (dy < -0.038 or (dy < -0.015 and outer_excess >= 4.0))
      )
      is_green_chroma = (mean_u < 115.0) and (mean_v < 112.0)
      # Neutral-white / cool-white / warm-white headlight chroma
      is_headlight_chroma = (mean_u >= 102.0) and (mean_u <= 156.0) and (mean_v >= 104.0) and (mean_v <= 152.0)

      # Large lit structure (gas station canopy / commercial storefront — wide or massive, not a roadside sign)
      is_large_structure = (bw > 0.085) or (bh > 0.095) or (area > int(850 * scale))

      # Elevated left- or right-shoulder highway/construction signs whose tops sit above dy=-0.030
      # (excludes high overhead streetlights at dy < -0.085 so paired construction signs never trip URBAN_LIT)
      is_elevated_white_sign = (
        (-0.085 <= dy < -0.030)
        and (abs(dx) >= 0.03)
        and (ang_ar >= 1.02 or area >= int(100 * scale))
        and (ring_y < 105.0)
        and (outer_excess < 10.0)
        and (110.0 <= mean_u <= 145.0)
        and (115.0 <= mean_v <= 145.0)
      )
      is_elevated_orange_sign = (
        (-0.085 <= dy < -0.030)
        and (abs(dx) >= 0.03)
        and (area >= int(25 * scale))
        and (ring_y < 110.0)
        and (outer_excess < 9.0)
        and (mean_u < 110.0)
        and (mean_v >= 128.0)
      )

      if is_large_structure and dy < 0.05:
        large_canopy_area += area
        noncar_count += 1
        strong_distractor_count += 1
        kind = "streetlight"
        if dy < -0.02:
          overhead_locs.append((cx, cy))
      elif is_pure_yellow_sign or is_elevated_orange_sign:
        noncar_count += 1
        strong_distractor_count += 1
        kind = "sign_yellow"
      elif is_elevated_white_sign:
        noncar_count += 1
        strong_distractor_count += 1
        kind = "sign_white"
      elif is_green_signal:
        if not any(abs(cx - gx) < 0.035 and abs(cy - gy) < 0.035 for gx, gy in green_signal_locs):
          green_signal_locs.append((cx, cy))
        if not any(abs(cx - ox) < 0.05 and abs(cy - oy) < 0.04 for ox, oy in overhead_locs):
          overhead_locs.append((cx, cy))
        noncar_count += 1
        strong_distractor_count += 1
        kind = "streetlight"
      elif dy < -0.040:
        # High above horizon -> overhead streetlight or warm sodium corridor lamp
        is_high_sodium = (dy < -0.085) and (mean_u < 118.0) and (mean_v >= 140.0) and (peak_y >= 218.0) and (abs(dx) <= 0.45)
        if is_high_sodium:
          if not any(abs(cx - ox) < 0.04 and abs(cy - oy) < 0.04 for ox, oy in high_sodium_locs):
            high_sodium_locs.append((cx, cy))
          if not any(abs(cx - ox) < 0.05 and abs(cy - oy) < 0.04 for ox, oy in overhead_locs):
            overhead_locs.append((cx, cy))
          strong_distractor_count += 1
          kind = "streetlight"
        elif area >= int(5 * scale) and abs(dx) <= 0.42:
          if not any(abs(cx - ox) < 0.06 and abs(cy - oy) < 0.05 for ox, oy in overhead_locs):
            overhead_locs.append((cx, cy))
          strong_distractor_count += 1
          kind = "streetlight"
        else:
          kind = "porch"
        noncar_count += 1
      elif is_yellow_chroma and (dx > 0.008 or dy < -0.006 or ring_y < 85.0):
        # Classic yellow diamond/chevron road sign (never matches blooming warm headlights with ring_y > 100)
        noncar_count += 1
        if area >= int(8 * scale):
          strong_distractor_count += 1
        kind = "sign_yellow"
      elif is_green_chroma:
        noncar_count += 1
        if area >= int(12 * scale):
          strong_distractor_count += 1
        kind = "sign_white"
      elif dx > right_limit:
        # Outside right edge of road corridor: right-shoulder white signs & roadside porch lights
        if dy >= -0.015 and outer_excess < 7.0 and _has_adjacent_orange_barrel_stripe(cx, cy, bw, bh):
          barrel_right_count += 1
          strong_distractor_count += 1
        elif dy < 0.015 and area >= int(12 * scale):
          strong_distractor_count += 1
        noncar_count += 1
        kind = "sign_white" if dy < 0.015 else "porch"
      elif dx < left_limit:
        # Far off left edge of road: check first if it's an oncoming headlight across a divided-highway median
        # or on a right curve (neutral-white, compact, positive bloom)
        is_left_barrel = dy >= -0.015 and outer_excess < 7.0 and _has_adjacent_orange_barrel_stripe(cx, cy, bw, bh)
        if is_left_barrel:
          barrel_left_count += 1
          strong_distractor_count += 1
        if (
          -0.44 <= dx
          and -0.028 <= dy <= 0.10
          and peak_y >= 224.0
          and outer_excess >= 2.5
          and ang_ar < 1.15
          and 110.0 <= mean_u <= 146.0
          and 115.0 <= mean_v <= 146.0
        ):
          oncoming_pair_pool.append((
            LightBlob(
              cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
              ring_y, ring_u, "headlight", outer_y, local_bg_y, fill_ratio,
            ),
            dx,
            outer_excess,
            is_left_barrel,
          ))
        noncar_count += 1
        kind = "porch"
      elif on_road_plane and in_road_x and is_headlight_chroma:
        # Inside road corridor on/near road plane with headlight chroma!
        # 0. Striped orange-and-white construction barrel (low-bloom white stripe stacked with orange stripe)
        #    Real oncoming headlights cast strong radial bloom (outer_excess >= 10 or global_outer_excess >= 20)
        #    and never have orange stripes glued directly above/below them!
        if outer_excess < 7.0 and global_outer_excess < 20.0 and dy >= -0.015 and _has_adjacent_orange_barrel_stripe(cx, cy, bw, bh):
          if (
            dx <= 0.04
            and -0.028 <= dy <= 0.10
            and peak_y >= 224.0
            and outer_excess >= 2.5
            and ang_ar < 1.15
            and 110.0 <= mean_u <= 146.0
            and 115.0 <= mean_v <= 146.0
          ):
            oncoming_pair_pool.append((
              LightBlob(
                cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
                ring_y, ring_u, "headlight", outer_y, local_bg_y, fill_ratio,
              ),
              dx,
              outer_excess,
              True,
            ))
          if dx < 0.0:
            barrel_left_count += 1
          else:
            barrel_right_count += 1
          noncar_count += 1
          strong_distractor_count += 1
          kind = "sign_white"
        # 1. Own high beams lighting up close painted white fog line / right-shoulder post (<45 m ahead)
        #    Studio-swing BT.601 caps saturated headlights at Y=237; require saturation + bloom.
        elif dy > 0.055 and (peak_y < 234.0 or outer_excess < 12.0 or area < int(10 * scale)):
          noncar_count += 1
          kind = "porch"
        elif dy > 0.032 and dx > 0.032 and (peak_y < 234.0 or outer_excess < 18.0 or area < int(12 * scale)):
          # Close right-shoulder white reflector/post on fog line (real car <45m in right lane blazes >244 + huge bloom)
          noncar_count += 1
          if area >= int(14 * scale):
            strong_distractor_count += 1
          kind = "sign_white"
        # 2. Small/medium sharp non-blooming white roadside reflector / delineator post / text-split sign fragment
        #    Real oncoming headlights cast isotropic 360-deg optical bloom (outer median >= +10..+75 above sky),
        #    or on divided interstates form a tight horizontal neutral-white pair with positive bloom (+2.5..+5.0).
        elif (
          area <= int(22 * scale)
          and outer_excess < 7.5
          and global_outer_excess < 9.5
          and (ring_excess < 58.0 or dx > 0.005 or dy < -0.005)
        ):
          # Feed positive-bloom neutral-white blobs in the oncoming lane into the tight horizontal pair pool
          # (catches 150-400 m divided-highway oncoming pairs whose off-axis bloom is +3..+5 above C4's Y=27 floor)
          if (
            dx <= 0.04
            and -0.028 <= dy <= 0.10
            and peak_y >= 224.0
            and outer_excess >= 2.5
            and ang_ar < 1.15
            and 110.0 <= mean_u <= 146.0
            and 115.0 <= mean_v <= 146.0
          ):
            oncoming_pair_pool.append((
              LightBlob(
                cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
                ring_y, ring_u, "headlight", outer_y, local_bg_y, fill_ratio,
              ),
              dx,
              outer_excess,
              False,
            ))
          if (
            area <= int(10 * scale)
            and peak_y >= 220.0
            and ang_ar < 1.15
            and (
              (-0.075 <= dx <= 0.015 and -0.016 <= dy <= 0.016)
              or (-0.16 <= dx <= 0.015 and -0.022 <= dy <= 0.018 and outer_excess >= 2.5)
            )
          ):
            kind = "ambiguous"
          else:
            noncar_count += 1
            if area >= int(12 * scale):
              strong_distractor_count += 1
            kind = "sign_white"
        # 3. Tall/square sharp-bordered retroreflective road sign (chevrons, speed limits, diamonds, mileposts)
        elif ang_ar >= 0.96 and (ring_y < 92.0 or outer_excess < 10.5) and (dx > 0.0 or dy < -0.004):
          noncar_count += 1
          strong_distractor_count += 1
          kind = "sign_yellow" if mean_u < 112.0 else "sign_white"
        # 4. Medium/large sharp-edged white rectangular signboard (SPEED LIMIT / ONE WAY / regulatory sign)
        #    without isotropic outer optical bloom (never drops real blooming oncoming headlights!)
        elif (
          (outer_excess < 10.5 and global_outer_excess < 12.5)
          and (
            area >= int(14 * scale)
            or (area >= int(8 * scale) and (dx > 0.012 or dy < -0.006 or fill_ratio >= 0.70))
          )
        ):
          noncar_count += 1
          strong_distractor_count += 1
          kind = "sign_white"
        elif ring_y < 85.0 and (
          (area >= int(80 * scale))
          or (area >= int(24 * scale) and (dx > 0.015 or dy < -0.015))
        ):
          noncar_count += 1
          strong_distractor_count += 1
          kind = "sign_white"
        # 5. Self-reflection onset: high beams JUST snapped on and a non-blooming right-side reflector appeared
        elif (
          self._high_beam_onset_frames > 0
          and dx > 0.020
          and (ring_y < 95.0 or outer_excess < 14.0)
          and not any(abs(cx - px) < 0.03 and abs(cy - py) < 0.025 for px, py in self._pre_high_beam_bright_locs)
        ):
          noncar_count += 1
          if area >= int(12 * scale):
            strong_distractor_count += 1
          kind = "sign_white"
        else:
          kind = "headlight"
          blob = LightBlob(
            cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
            ring_y, ring_u, kind, outer_y, local_bg_y, fill_ratio,
          )
          headlight_candidates.append((blob, dx, ang_ar))
          if -0.44 <= dx <= 0.04 and -0.028 <= dy <= 0.10 and outer_excess >= 2.5 and ang_ar < 1.15:
            oncoming_pair_pool.append((blob, dx, outer_excess, False))
          classified.append(blob)
          continue
      else:
        kind = "ambiguous" if (on_road_plane and abs(dx) <= 0.18) else "porch"
        if kind == "porch":
          noncar_count += 1

      classified.append(LightBlob(
        cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
        ring_y, ring_u, kind, outer_y, local_bg_y, fill_ratio,
      ))

    overhead_count = len(overhead_locs)

    # Pre-count white+orange stacked construction barrels across all raw_red blobs (even far shoulder barrels)
    red_white_stacked: list[bool] = []
    for cx, cy, bw, bh, *_ in raw_red:
      dy = cy - horizon_y
      road_cx = self._road_center_x_at_y(cy, horizon_y, vp_x, road_curvature)
      dx = cx - road_cx
      stacked = any(
        abs(cx - wcx) <= max(0.015, 0.9 * max(bw, wbw))
        and abs(cy - wcy) <= max(0.025, 2.2 * (bh + wbh))
        for wcx, wcy, wbw, wbh in white_stripe_locs
      )
      red_white_stacked.append(stacked)
      if stacked and -0.020 <= dy <= 0.16:
        if dx < 0.0:
          barrel_left_count += 1
        else:
          barrel_right_count += 1

    # Process red taillight blobs (road corridor + uphill road grade + adjacent passing lanes)
    for idx_r, (cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v, ring_y, ring_u, outer_y, local_bg_y, fill_ratio) in enumerate(raw_red):
      dy = cy - horizon_y
      road_cx = self._road_center_x_at_y(cy, horizon_y, vp_x, road_curvature)
      dx = cx - road_cx
      depth_expand = max(0.0, dy) * 1.45
      std_left = -(0.16 + depth_expand)
      std_right = 0.10 + depth_expand * 0.90

      in_std_corridor = (-0.028 <= dy <= 0.20) and (std_left <= dx <= std_right)
      in_uphill_corridor = (-0.055 <= dy < -0.028) and (-0.14 <= dx <= 0.10)
      in_adj_lane = (-0.032 <= dy <= 0.18) and ((-0.48 <= dx < std_left) or (std_right < dx <= 0.36))
      if not (in_std_corridor or in_uphill_corridor or in_adj_lane):
        continue

      # Ignore giant gas-station red neon canopies or right-shoulder red LED signboards near the horizon
      if ((bw > 0.065 or bh > 0.055) and dy < 0.01) or (
        dx > std_right and dy < 0.015 and (bw > 0.030 or bh > 0.025 or area > int(100 * scale)) and (outer_y - local_bg_y) < 5.0
      ):
        large_canopy_area += area
        noncar_count += 1
        strong_distractor_count += 1
        continue
      # Ignore single elevated right-shoulder red sign/reflector (e.g. STOP / WRONG WAY / barn beacon)
      if in_std_corridor and dx > 0.045 and dy < -0.008 and area < int(18 * scale):
        noncar_count += 1
        continue

      outer_excess = outer_y - local_bg_y
      red_ratio = (mean_v - 128.0) / max(1.0, 128.0 - mean_u)
      is_pure_deep_red = (mean_u >= 102.0) and (mean_v >= 164.0) and (red_ratio >= 2.05)

      # 2-px half-res specks are accepted ONLY when pure laser-red LED chroma (excludes 2-px orange sign noise)
      if area < max(2, int(round(3 * scale))) and not is_pure_deep_red:
        continue

      same_side_barrels = barrel_left_count if dx < 0.0 else barrel_right_count
      total_barrels = barrel_left_count + barrel_right_count

      # Uphill grade zone (-0.055..-0.028): strictly require pure deep-red LEDs (rejects elevated orange signs)
      if in_uphill_corridor:
        if not is_pure_deep_red or red_white_stacked[idx_r]:
          noncar_count += 1
          if area >= int(8 * scale):
            strong_distractor_count += 1
          continue

      # Adjacent passing-lane zone (left lane -0.48..-0.16 or right lane +0.10..+0.36):
      # Strictly require substantial pure deep-red vehicle taillights, never shoulder orange barrels
      if in_adj_lane:
        if (
          red_white_stacked[idx_r]
          or mean_u < 96.0
          or mean_v < 174.0
          or red_ratio < 2.10
          or area < max(5, int(round(6 * scale)))
          or (same_side_barrels >= 2 and not (area >= int(24 * scale) and mean_v >= 182.0 and red_ratio >= 2.40))
        ):
          if red_white_stacked[idx_r] or area >= int(10 * scale):
            noncar_count += 1
            if red_white_stacked[idx_r] or area >= int(14 * scale):
              strong_distractor_count += 1
          continue

      # 1. Pure safety-orange / amber chroma (construction signs, orange barrels, amber LED boards, yellow reflectors)
      #    Real red taillights have U >= 83 and dv/du >= 0.92; fluorescent construction orange has U ~ 45..76, dv/du ~ 0.3..0.85.
      if mean_u < 78.0 or red_ratio < 0.88:
        noncar_count += 1
        if area >= int(8 * scale) or red_white_stacked[idx_r]:
          strong_distractor_count += 1
        classified.append(LightBlob(
          cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
          ring_y, ring_u, "sign_yellow", outer_y, local_bg_y, fill_ratio,
        ))
        continue

      # 2. Elevated orange/reddish construction diamond sign above the horizon (non-glowing, orange-tinted)
      #    Real distant uphill cars above dy=-0.006 have pure deep red (U >= 102, red_ratio >= 1.65).
      if dy < -0.006 and outer_excess <= 1.5 and (red_ratio < 1.55 or mean_u < 98.0):
        noncar_count += 1
        if area >= int(8 * scale):
          strong_distractor_count += 1
        classified.append(LightBlob(
          cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
          ring_y, ring_u, "sign_yellow", outer_y, local_bg_y, fill_ratio,
        ))
        continue

      # 3. Large/medium horizon-level shoulder construction diamond sign (low bloom, orange-shifted, off-center)
      if dy <= 0.002 and abs(dx) >= 0.035 and area >= int(8 * scale) and outer_excess <= 1.0 and (red_ratio < 1.48 or mean_u < 94.0):
        noncar_count += 1
        strong_distractor_count += 1
        classified.append(LightBlob(
          cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
          ring_y, ring_u, "sign_yellow", outer_y, local_bg_y, fill_ratio,
        ))
        continue

      # 4. Striped construction barrel orange band (white-stacked, OR marching along a confirmed shoulder barrel row)
      if red_white_stacked[idx_r] and (
        red_ratio < 1.55
        or mean_u < 100.0
        or (same_side_barrels >= 2 and outer_excess <= 2.5)
      ):
        noncar_count += 1
        strong_distractor_count += 1
        classified.append(LightBlob(
          cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
          ring_y, ring_u, "sign_yellow", outer_y, local_bg_y, fill_ratio,
        ))
        continue

      if (
        (
          (same_side_barrels >= 2 and abs(dx) >= 0.022)
          or (total_barrels >= 2 and abs(dx) >= 0.042)
          or (same_side_barrels >= 1 and abs(dx) >= 0.055 and area <= int(8 * scale) and mean_u <= 102.0)
        )
        and -0.012 <= dy <= 0.065
        and outer_excess <= 2.0
        and (red_ratio < 1.75 or mean_u < 105.0 or area <= int(10 * scale))
      ):
        noncar_count += 1
        strong_distractor_count += 1
        classified.append(LightBlob(
          cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
          ring_y, ring_u, "sign_yellow", outer_y, local_bg_y, fill_ratio,
        ))
        continue

      blob = LightBlob(
        cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v,
        ring_y, ring_u, "taillight", outer_y, local_bg_y, fill_ratio,
      )
      taillight_candidates.append((blob, dx))
      classified.append(blob)

    total_barrels = barrel_left_count + barrel_right_count

    # Pair detection for oncoming headlights (horizontal pair at same elevation -> confirmed vehicle!)
    has_headlight_pair = False
    for i in range(len(headlight_candidates)):
      a, dx_a, _ = headlight_candidates[i]
      for j in range(i + 1, len(headlight_candidates)):
        b, dx_b, _ = headlight_candidates[j]
        # Never pair two blobs sitting wholly off to the right shoulder (roadside reflector pairs / sign fragments)
        if dx_a > 0.045 and dx_b > 0.045:
          continue
        sep_x = abs(a.cx - b.cx)
        sep_y = abs(a.cy - b.cy)
        if 0.003 <= sep_x <= 0.28 and sep_y <= 0.020:
          has_headlight_pair = True
          break
      if has_headlight_pair:
        break

    # Tight horizontal neutral-white oncoming pair pool (catches divided-highway & curve oncoming cars 150-400 m away
    # whose off-axis bloom is +2.5..+5.0 above C4's Y=27 pedestal; uses projective levelness to distinguish real
    # oncoming truck headlights with amber markers from diagonally receding construction barrel rows!)
    if not has_headlight_pair and len(oncoming_pair_pool) >= 2:
      for i in range(len(oncoming_pair_pool)):
        a, dx_a, oex_a, adj_a = oncoming_pair_pool[i]
        for j in range(i + 1, len(oncoming_pair_pool)):
          b, dx_b, oex_b, adj_b = oncoming_pair_pool[j]
          if min(dx_a, dx_b) > 0.015 or max(dx_a, dx_b) > 0.045:
            continue
          sep_x = abs(a.cx - b.cx)
          sep_y = abs(a.cy - b.cy)
          area_ratio = float(a.area_px) / float(max(1, b.area_px))
          if (adj_a or adj_b):
            # If an amber marker/stripe sat near either blob, require a razor-level horizontal pair (not a diagonal
            # shoulder barrel row!) and exclude multi-barrel construction gauntlets (total_barrels >= 4)
            if total_barrels >= 4 or sep_y > 0.0025 or sep_y > 0.14 * sep_x:
              continue
          if (
            0.003 <= sep_x <= 0.12
            and sep_y <= 0.009
            and 0.30 <= area_ratio <= 3.33
            and min(oex_a, oex_b) >= 2.5
            and max(oex_a, oex_b) >= 3.0
          ):
            has_headlight_pair = True
            break
        if has_headlight_pair:
          break

    # Temporal tracking of single road-corridor headlight blobs (catches motorcycles & hill crests!)
    new_tracks: list[tuple[float, float, int]] = []
    persistent_corridor_headlight = False
    bright_single_headlight = False
    for b, dx, ang_ar in headlight_candidates:
      dy = b.cy - horizon_y
      depth_expand = max(0.0, dy) * 1.45
      in_oncoming_lane = dx <= (0.028 + depth_expand * 0.42)
      best_hits = 1
      for px, py, phits in self._prev_corridor_tracks:
        if abs(b.cx - px) <= 0.035 and abs(b.cy - py) <= 0.025:
          best_hits = max(best_hits, phits + 1)
      new_tracks.append((b.cx, b.cy, min(best_hits, 20)))
      # Persistent single oncoming headlight (motorcycle / distant crest) inside oncoming/ego lane
      if best_hits >= 2 and in_oncoming_lane and dy >= -0.022 and b.peak_y >= 220.0:
        persistent_corridor_headlight = True
      # Intense blooming active emitter -> dim immediately on frame 1 (even single headlight on right curve!)
      b_outer_excess = b.outer_y - b.local_bg_y
      b_global_outer = b.outer_y - ambient_luma
      if (
        b.peak_y >= 234.0
        and b.ring_y >= 95.0
        and b_outer_excess >= 10.0
        and b_global_outer >= 12.0
        and b.area_px >= int(6 * scale)
        and ang_ar <= 0.96
      ):
        bright_single_headlight = True
    self._prev_corridor_tracks = new_tracks

    # Taillight pair, strong in-lane/adjacent-lane taillight, or persistent deep-red LED taillight confirmation
    has_taillight_pair = False
    for i in range(len(taillight_candidates)):
      a = taillight_candidates[i][0]
      r_a = (a.mean_v - 128.0) / max(1.0, 128.0 - a.mean_u)
      for j in range(i + 1, len(taillight_candidates)):
        b = taillight_candidates[j][0]
        r_b = (b.mean_v - 128.0) / max(1.0, 128.0 - b.mean_u)
        sep_x = abs(a.cx - b.cx)
        sep_y = abs(a.cy - b.cy)
        if 0.003 <= sep_x <= 0.28 and sep_y <= 0.024:
          # Wide pairs (sep_x >= 0.045, implying close range <35 m) sitting near/above the horizon with
          # zero optical glow and orange-shifted chroma are flanking roadside signs, not a vehicle's taillights.
          mean_dy = 0.5 * ((a.cy - horizon_y) + (b.cy - horizon_y))
          if sep_x >= 0.045 and mean_dy < 0.006:
            max_oex = max(a.outer_y - a.local_bg_y, b.outer_y - b.local_bg_y)
            if max_oex < 1.5 and min(r_a, r_b) < 1.60:
              continue
          has_taillight_pair = True
          break
        # Vertical semi-trailer upper clearance marker + lower taillight pair (strictly pure deep-red outside barrel zones)
        if (
          total_barrels == 0
          and sep_x <= 0.012
          and 0.006 <= sep_y <= 0.026
          and min(a.mean_u, b.mean_u) >= 104.0
          and min(a.mean_v, b.mean_v) >= 164.0
          and min(r_a, r_b) >= 2.15
        ):
          has_taillight_pair = True
          break
      if has_taillight_pair:
        break

    strong_taillight = any(
      (
        b.area_px >= int(10 * scale)
        and b.mean_v >= 166.0
        and b.mean_u >= 92.0
        and ((b.mean_v - 128.0) / max(1.0, 128.0 - b.mean_u)) >= 1.25
        and (b.cy - horizon_y) >= -0.012
        and abs(dx) <= (0.065 + max(0.0, b.cy - horizon_y) * 1.0)
      )
      or (
        # Close/adjacent-lane blazing pure-red taillight (left passing lane or close right passing where twin exited FOV)
        b.area_px >= int(16 * scale)
        and b.mean_v >= 178.0
        and b.mean_u >= 96.0
        and ((b.mean_v - 128.0) / max(1.0, 128.0 - b.mean_u)) >= 2.15
        and (
          (-0.48 <= dx <= 0.10 and -0.032 <= (b.cy - horizon_y) <= 0.18)
          or (0.10 < dx <= 0.36 and 0.018 <= (b.cy - horizon_y) <= 0.18)
        )
      )
      for b, dx in taillight_candidates
    )

    # Temporal tracking of persistent single pure deep-red LED taillight (distant cars on curves/hills & motorcycles)
    new_tail_tracks: list[tuple[float, float, int]] = []
    persistent_deep_red_taillight = False
    for b, dx in taillight_candidates:
      dy = b.cy - horizon_y
      r_b = (b.mean_v - 128.0) / max(1.0, 128.0 - b.mean_u)
      same_side_b = barrel_left_count if dx < 0.0 else barrel_right_count
      if (
        same_side_b == 0
        and b.mean_u >= 104.0
        and b.mean_v >= 164.0
        and r_b >= 2.10
        and -0.055 <= dy <= 0.16
        and -0.18 <= dx <= 0.12
      ):
        best_hits = 1
        for px, py, phits in self._prev_taillight_tracks:
          if abs(b.cx - px) <= 0.030 and abs(b.cy - py) <= 0.020:
            best_hits = max(best_hits, phits + 1)
        new_tail_tracks.append((b.cx, b.cy, min(best_hits, 20)))
        if best_hits >= 3:
          persistent_deep_red_taillight = True
    self._prev_taillight_tracks = new_tail_tracks

    # Detect 1-2 px ultra-distant pure-red taillight specks near vanishing point / uphill curve (e.g. 350 m car ahead)
    # Mark as ambiguous (never dims when stock=HIGH, but defers to stock if stock=LOW saw the distant car!)
    vp_y0 = max(0, int((horizon_y - 0.012) * h) - y0)
    vp_y1 = min(h_roi, int((horizon_y + 0.022) * h) - y0 + 1)
    vp_x0 = max(0, int((vp_x - 0.035) * w) - x0)
    vp_x1 = min(w_roi, int((vp_x + 0.035) * w) - x0 + 1)
    has_distant_vp_red_speck = False
    if vp_y1 > vp_y0 and vp_x1 > vp_x0:
      vpy = y_roi[vp_y0:vp_y1, vp_x0:vp_x1]
      vpu = u_roi[vp_y0:vp_y1, vp_x0:vp_x1].astype(np.int16)
      vpv = v_roi[vp_y0:vp_y1, vp_x0:vp_x1].astype(np.int16)
      vp_red = (vpy >= 56) & (vpv >= 150) & (vpu <= 112) & (100 * (vpv - 128) >= 135 * np.maximum(1, 128 - vpu))
      has_distant_vp_red_speck = bool(vp_red.any())
    if not has_distant_vp_red_speck and total_barrels == 0:
      # Wider curve / uphill pure deep-red LED speck (strictly excludes orange signs/barrels)
      cy0 = max(0, int((horizon_y - 0.052) * h) - y0)
      cy1 = min(h_roi, int((horizon_y + 0.035) * h) - y0 + 1)
      cx0 = max(0, int((vp_x - 0.14) * w) - x0)
      cx1 = min(w_roi, int((vp_x + 0.10) * w) - x0 + 1)
      if cy1 > cy0 and cx1 > cx0:
        cpy = y_roi[cy0:cy1, cx0:cx1]
        cpu = u_roi[cy0:cy1, cx0:cx1].astype(np.int16)
        cpv = v_roi[cy0:cy1, cx0:cx1].astype(np.int16)
        cp_red = (
          (cpy >= 40)
          & (cpv >= 164)
          & (cpu >= 104)
          & (cpu <= 122)
          & (100 * (cpv - 128) >= 215 * np.maximum(1, 128 - cpu))
        )
        has_distant_vp_red_speck = bool(cp_red.any())

    oncoming_vehicle = has_headlight_pair or persistent_corridor_headlight or bright_single_headlight
    taillight_vehicle = has_taillight_pair or strong_taillight or persistent_deep_red_taillight
    ambiguous_corridor = (
      (len(headlight_candidates) > 0)
      or (len(taillight_candidates) > 0)
      or has_distant_vp_red_speck
      or any(b.kind == "ambiguous" for b in classified)
    )

    # Urban / brightly lit corridor: daytime, bright ambient, >=3 overhead lights, >=2 high sodium streetlamps,
    # >=2 distinct green traffic signals, or large lit gas station/building canopy
    urban_lit = (
      is_bright_ambient
      or overhead_count >= 3
      or len(high_sodium_locs) >= 2
      or len(green_signal_locs) >= 2
      or large_canopy_area >= int(700 * scale)
    )
    # Comma Four os04c10 limited-range ISP dark-sky pedestal sits at Y=27..31 at midnight
    is_dark_road = (not urban_lit) and (ambient_luma < 36.0)

    return VisionDetection(
      oncoming_vehicle=oncoming_vehicle,
      taillight_vehicle=taillight_vehicle,
      ambiguous_corridor_light=ambiguous_corridor,
      urban_lit=urban_lit,
      is_dark_road=is_dark_road,
      overhead_light_count=overhead_count,
      noncar_light_count=noncar_count,
      ambient_luma=ambient_luma,
      horizon_y=horizon_y,
      corridor_center_x=vp_x,
      blobs=tuple(classified),
      strong_distractor_count=strong_distractor_count,
      barrel_count=total_barrels,
      mean_scene_luma=mean_scene_luma,
    )

  def analyze_wide_yuv(
    self,
    y_plane: np.ndarray,
    u_plane: np.ndarray,
    v_plane: np.ndarray,
    *,
    pitch_rad: float = 0.0,
    yaw_rad: float = 0.0,
    narrow_barrel_zone: bool = False,
  ) -> tuple[bool, bool]:
    """Fast (<0.4 ms) wide-road flank scan for close passing taillights and wide-angle oncoming headlights.

    Only inspects the wide flanks (`|dx| >= 0.13`, outside/near the edge of narrow_road's 61-deg FOV)
    and strictly crops `dy in [-0.045, +0.130]` to exclude sky signs above and hood reflections below.
    Returns `(wide_oncoming, wide_taillight)`.
    """
    h, w = y_plane.shape
    cos_yaw = max(math.cos(yaw_rad), 0.5)
    horizon_y = float(np.clip(0.50 - (math.tan(pitch_rad) / cos_yaw) * self.wide_focal_norm_y, 0.36, 0.64))
    vp_x = float(np.clip(0.50 + math.tan(yaw_rad) * self.wide_focal_norm_x, 0.35, 0.65))

    y0 = max(0, int((horizon_y - 0.045) * h))
    y1 = min(h, int((horizon_y + 0.130) * h))
    if y1 <= y0 + 2:
      return False, False

    y_roi = y_plane[y0:y1, :]
    u_roi = u_plane[y0:y1, :]
    v_roi = v_plane[y0:y1, :]
    h_roi, w_roi = y_roi.shape
    scale = (w / 672.0) ** 2

    def _has_white_barrel_stripe(cx_n: float, cy_n: float, bw_n: float, bh_n: float) -> bool:
      """Check directly above/below a wide-flank red blob for retroreflective white horizontal barrel bands."""
      bx0 = max(0, int(round((cx_n - 0.5 * bw_n) * w)))
      bx1 = min(w_roi, int(round((cx_n + 0.5 * bw_n) * w)) + 1)
      by0 = max(0, int(round((cy_n - 0.5 * bh_n) * h)) - y0)
      by1 = min(h_roi, int(round((cy_n + 0.5 * bh_n) * h)) - y0 + 1)
      if bx1 <= bx0:
        return False
      pad_y = max(3, min(10, (by1 - by0) + 2))
      for sy0, sy1 in ((max(0, by0 - pad_y), by0), (by1, min(h_roi, by1 + pad_y))):
        if sy1 <= sy0:
          continue
        ys = y_roi[sy0:sy1, bx0:bx1]
        us = u_roi[sy0:sy1, bx0:bx1]
        vs = v_roi[sy0:sy1, bx0:bx1]
        wm = (ys >= 145) & (us >= 110) & (us <= 146) & (vs >= 112) & (vs <= 146)
        if int(wm.sum()) >= max(2, int(0.20 * ys.size)):
          return True
      return False

    def _has_orange_barrel_stripe(cx_n: float, cy_n: float, bw_n: float, bh_n: float) -> bool:
      bx0 = max(0, int(round((cx_n - 0.5 * bw_n) * w)))
      bx1 = min(w_roi, int(round((cx_n + 0.5 * bw_n) * w)) + 1)
      by0 = max(0, int(round((cy_n - 0.5 * bh_n) * h)) - y0)
      by1 = min(h_roi, int(round((cy_n + 0.5 * bh_n) * h)) - y0 + 1)
      if bx1 <= bx0:
        return False
      pad_y = max(3, min(10, (by1 - by0) + 2))
      for sy0, sy1 in ((max(0, by0 - pad_y), by0), (by1, min(h_roi, by1 + pad_y))):
        if sy1 <= sy0:
          continue
        ys = y_roi[sy0:sy1, bx0:bx1]
        us = u_roi[sy0:sy1, bx0:bx1]
        vs = v_roi[sy0:sy1, bx0:bx1]
        om = (ys >= 52) & (us <= 108) & (vs >= 144) & ((vs.astype(np.int16) - us.astype(np.int16)) >= 40)
        if int(om.sum()) >= max(2, int(0.20 * ys.size)):
          return True
      return False

    # 1. Wide-flank passing-vehicle taillights (0.13 <= |dx| <= 0.49)
    wide_taillight = False
    v_i16 = v_roi.astype(np.int16)
    u_i16 = u_roi.astype(np.int16)
    w_red_mask = (y_roi >= 55) & (v_roi >= 156) & (u_roi <= 118) & ((v_i16 - u_i16) >= 48)
    w_reds = _extract_blobs(w_red_mask, y_roi, u_roi, v_roi, y0, 0, w, h, min_area=max(4, int(round(4 * scale))))

    # Count white-stacked wide barrels on each side to catch dense close barrel walls
    wide_barrels_l = 0
    wide_barrels_r = 0
    w_red_stacked: list[bool] = []
    for cx, cy, bw, bh, *_ in w_reds:
      dx = cx - vp_x
      st = _has_white_barrel_stripe(cx, cy, bw, bh)
      w_red_stacked.append(st)
      if st:
        if dx < 0.0:
          wide_barrels_l += 1
        else:
          wide_barrels_r += 1

    in_barrel_zone = narrow_barrel_zone or (wide_barrels_l + wide_barrels_r >= 2)
    for idx_w, (cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v, ring_y, ring_u, outer_y, local_bg_y, fill_ratio) in enumerate(w_reds):
      dx = cx - vp_x
      dy = cy - horizon_y
      adx = abs(dx)
      if adx < 0.13 or adx > 0.49:
        continue
      if w_red_stacked[idx_w]:
        continue
      # On right flank, reject off-road ditch/yard signs above horizon or >~9 m lateral (dx/dy > 4.2),
      # and dim snow/asphalt ground reflections under signs (real close flank taillights hit peak_y >= 75).
      if dx > 0.0 and (dy < 0.012 or dx > 4.2 * dy or peak_y < 75.0):
        continue
      red_ratio = (mean_v - 128.0) / max(1.0, 128.0 - mean_u)
      same_side_wb = wide_barrels_l if dx < 0.0 else wide_barrels_r

      if adx < 0.25:
        # Inner wide flank (0.13..0.25): barrels can reach here at V<=175, r<=2.06 -> require pure laser-red LEDs.
        if (
          mean_v >= 178.0
          and mean_u >= 98.0
          and red_ratio >= 2.20
          and area >= max(5, int(round(5 * scale)))
          and (not in_barrel_zone or (area >= int(20 * scale) and mean_v >= 186.0 and red_ratio >= 2.50))
        ):
          wide_taillight = True
          break
      else:
        # Outer passing flank (0.25..0.49, right beside front fenders): real passing taillights sit below horizon.
        if dy < 0.012:
          continue
        if (
          mean_v >= 176.0
          and mean_u >= 94.0
          and red_ratio >= 1.80
          and area >= max(6, int(round(6 * scale)))
          and (dx < 0.0 or dy >= 0.015)
        ):
          wide_taillight = True
          break
        if (
          dx < 0.0
          and not in_barrel_zone
          and same_side_wb == 0
          and area >= max(6, int(round(6 * scale)))
          and mean_v >= 162.0
          and mean_y >= 85.0
          and 0.015 <= dy <= 0.09
          and red_ratio >= 0.65
        ):
          wide_taillight = True
          break

    # 2. Wide-flank close oncoming headlights on left flank (-0.48 <= dx <= -0.15)
    wide_oncoming = False
    left_x1 = max(1, int((vp_x - 0.14) * w))
    w_bright_mask = y_roi[:, :left_x1] >= 225
    w_brights = _extract_blobs(
      w_bright_mask,
      y_roi[:, :left_x1],
      u_roi[:, :left_x1],
      v_roi[:, :left_x1],
      y0,
      0,
      w,
      h,
      min_area=max(6, int(round(8 * scale))),
    )
    for cx, cy, bw, bh, area, peak_y, mean_y, mean_u, mean_v, ring_y, ring_u, outer_y, local_bg_y, fill_ratio in w_brights:
      dx = cx - vp_x
      dy = cy - horizon_y
      outer_excess = outer_y - local_bg_y
      if (
        -0.48 <= dx <= -0.15
        and -0.035 <= dy <= 0.08
        and peak_y >= 234.0
        and outer_excess >= 10.0
        and 108.0 <= mean_u <= 152.0
        and 112.0 <= mean_v <= 148.0
        and not _has_orange_barrel_stripe(cx, cy, bw, bh)
      ):
        wide_oncoming = True
        break

    return wide_oncoming, wide_taillight

  @staticmethod
  def fuse_wide(narrow: VisionDetection, wide_oncoming: bool, wide_taillight: bool) -> VisionDetection:
    """Combine narrow-road VisionDetection with wide-road flank flags without mutating frozen state."""
    if not (wide_oncoming or wide_taillight):
      return narrow
    return VisionDetection(
      oncoming_vehicle=narrow.oncoming_vehicle or wide_oncoming,
      taillight_vehicle=narrow.taillight_vehicle or wide_taillight,
      ambiguous_corridor_light=narrow.ambiguous_corridor_light or wide_oncoming or wide_taillight,
      urban_lit=narrow.urban_lit,
      is_dark_road=narrow.is_dark_road,
      overhead_light_count=narrow.overhead_light_count,
      noncar_light_count=narrow.noncar_light_count,
      ambient_luma=narrow.ambient_luma,
      horizon_y=narrow.horizon_y,
      corridor_center_x=narrow.corridor_center_x,
      blobs=narrow.blobs,
      strong_distractor_count=narrow.strong_distractor_count,
      barrel_count=narrow.barrel_count,
      wide_oncoming=wide_oncoming,
      wide_taillight=wide_taillight,
      mean_scene_luma=narrow.mean_scene_luma,
    )
