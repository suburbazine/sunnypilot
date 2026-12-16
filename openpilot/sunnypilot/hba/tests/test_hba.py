import tempfile
import time
import unittest
from pathlib import Path
import numpy as np

from openpilot.sunnypilot.hba.controller import HbaController, HbaInputs, HbaMode, HbaReason
from openpilot.sunnypilot.hba.detector import HbaVisionDetector
from openpilot.sunnypilot.hba.ipc import (
  CMD_HIGH_BEAM,
  CMD_LOW_BEAM,
  CMD_PASSTHROUGH,
  read_hba_car_state,
  read_hba_cmd,
  write_hba_car_state,
  write_hba_cmd,
)
from opendbc.car.hyundai.hba_ipc import (
  read_hba_override as opendbc_read_hba_override,
  write_hba_car_state as opendbc_write_hba_car_state,
)


def _blank_night_yuv(h: int = 380, w: int = 672, bg_y: int = 6):
  y = np.full((h, w), bg_y, dtype=np.uint8)
  u = np.full((h, w), 128, dtype=np.uint8)
  v = np.full((h, w), 128, dtype=np.uint8)
  return y, u, v


def _draw_blob(y, u, v, cx_norm: float, cy_norm: float, rx: int, ry: int, y_val: int, u_val: int = 128, v_val: int = 128):
  h, w = y.shape
  cx, cy = int(cx_norm * w), int(cy_norm * h)
  y0, y1 = max(0, cy - ry), min(h, cy + ry + 1)
  x0, x1 = max(0, cx - rx), min(w, cx + rx + 1)
  y[y0:y1, x0:x1] = y_val
  u[y0:y1, x0:x1] = u_val
  v[y0:y1, x0:x1] = v_val


def _draw_headlight(
  y, u, v, cx_norm: float, cy_norm: float, rx: int, ry: int,
  peak_y: int = 250, ring_y: int = 105, outer_y: int = 38,
  u_val: int = 128, v_val: int = 128,
):
  """Draw an active oncoming headlight with realistic isotropic lens/atmospheric bloom."""
  h, w = y.shape
  cx, cy = int(cx_norm * w), int(cy_norm * h)
  out_r = max(6, int(round(0.022 * w)))
  in_r = max(3, int(round(0.008 * w)))
  # Outer isotropic optical bloom
  oy0, oy1 = max(0, cy - ry - out_r), min(h, cy + ry + out_r + 1)
  ox0, ox1 = max(0, cx - rx - out_r), min(w, cx + rx + out_r + 1)
  y[oy0:oy1, ox0:ox1] = np.maximum(y[oy0:oy1, ox0:ox1], np.uint8(outer_y))
  # Inner tight halo
  iy0, iy1 = max(0, cy - ry - in_r), min(h, cy + ry + in_r + 1)
  ix0, ix1 = max(0, cx - rx - in_r), min(w, cx + rx + in_r + 1)
  y[iy0:iy1, ix0:ix1] = np.maximum(y[iy0:iy1, ix0:ix1], np.uint8(ring_y))
  # Saturated headlight core
  _draw_blob(y, u, v, cx_norm, cy_norm, rx, ry, peak_y, u_val, v_val)


class TestHba(unittest.TestCase):
  def test_ipc_binary_compat_between_openpilot_and_opendbc(self):
    with tempfile.TemporaryDirectory() as td:
      car_p = str(Path(td) / "car_state")
      cmd_p = str(Path(td) / "cmd")

      opendbc_write_hba_car_state(True, True, False, False, 1, 1, path=car_p)
      cs = read_hba_car_state(path=car_p)
      self.assertIsNotNone(cs)
      self.assertTrue(cs.hba_control_mode)
      self.assertTrue(cs.headlamp_low)
      self.assertFalse(cs.headlamp_high)
      self.assertEqual(cs.stock_hba_state, 1)
      self.assertEqual(cs.stock_hba_lamp, 1)

      write_hba_cmd(CMD_HIGH_BEAM, int(HbaMode.SUPPLEMENT), int(HbaReason.OVERRIDE_FALSE_DIP), 0.95, path=cmd_p)
      self.assertEqual(opendbc_read_hba_override(path=cmd_p), 2)

      # Stale command must fail-safe to None (stock passthrough)
      write_hba_cmd(CMD_HIGH_BEAM, int(HbaMode.SUPPLEMENT), 0, 1.0, path=cmd_p, mono_time=time.monotonic() - 2.0)
      self.assertIsNone(opendbc_read_hba_override(path=cmd_p))
      self.assertIsNone(read_hba_cmd(path=cmd_p))

      # OFF mode must fail-safe to None
      write_hba_cmd(CMD_LOW_BEAM, int(HbaMode.OFF), 0, 1.0, path=cmd_p)
      self.assertIsNone(opendbc_read_hba_override(path=cmd_p))

  def test_detector_detects_oncoming_headlight_pair_immediately(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv()
    # Two oncoming headlights in left lane just below horizon with optical bloom
    _draw_headlight(y, u, v, 0.44, 0.52, 4, 3, peak_y=250, ring_y=115, outer_y=42)
    _draw_headlight(y, u, v, 0.48, 0.52, 4, 3, peak_y=250, ring_y=115, outer_y=42)
    res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0)
    self.assertTrue(res.oncoming_vehicle)
    self.assertFalse(res.taillight_vehicle)

  def test_detector_detects_single_motorcycle_headlight_in_corridor(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv()
    _draw_headlight(y, u, v, 0.46, 0.51, 2, 2, peak_y=225, ring_y=78, outer_y=24)
    res1 = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0)
    # Frame 1 marks ambiguous corridor light (immediately defers to stock if stock dims)
    self.assertTrue(res1.ambiguous_corridor_light)
    # Frame 2 confirms persistent corridor motorcycle headlight -> instant oncoming_vehicle
    res2 = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0)
    self.assertTrue(res2.oncoming_vehicle)

  def test_detector_detects_red_taillights_directly_in_nv12(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv()
    # Dim red taillights ahead in ego lane (moderate Y=115, high Cr=188, low Cb=96)
    _draw_blob(y, u, v, 0.49, 0.52, 3, 2, 115, 96, 188)
    _draw_blob(y, u, v, 0.52, 0.52, 3, 2, 115, 96, 188)
    res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0)
    self.assertTrue(res.taillight_vehicle)
    self.assertFalse(res.oncoming_vehicle)

  def test_detector_ignores_yellow_diamond_sign_and_right_shoulder_white_sign(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv()
    # Yellow diamond warning sign on right shoulder (low U=78, warm V=150)
    _draw_blob(y, u, v, 0.56, 0.49, 5, 5, 240, 78, 150)
    # Elevated white rectangular highway sign on right shoulder (above horizon, right of lane)
    _draw_blob(y, u, v, 0.64, 0.46, 7, 9, 250, 128, 128)
    # Distant porch light far right
    _draw_blob(y, u, v, 0.72, 0.49, 3, 3, 235, 118, 138)
    res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0, high_beam_currently_on=True)
    self.assertFalse(res.oncoming_vehicle)
    self.assertFalse(res.taillight_vehicle)
    self.assertFalse(res.ambiguous_corridor_light)
    self.assertTrue(res.is_dark_road)
    self.assertGreaterEqual(res.noncar_light_count, 3)

  def test_detector_flags_urban_streetlight_corridor(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv(bg_y=14)
    # Four overhead streetlights high above horizon
    for cx, cy in ((0.28, 0.35), (0.42, 0.40), (0.58, 0.41), (0.74, 0.36)):
      _draw_blob(y, u, v, cx, cy, 4, 4, 245, 108, 142)
    res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=8.0)
    self.assertTrue(res.urban_lit)
    self.assertFalse(res.is_dark_road)
    self.assertGreaterEqual(res.overhead_light_count, 4)

  def test_controller_vetoes_lead_and_holds_anti_flicker(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv()
    dark_clear = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0)
    ctrl = HbaController(mode=HbaMode.SUPPLEMENT)

    # Stock wants HIGH, road is dark and clear, speed 45 mph -> HIGH
    out = ctrl.update(HbaInputs(10.0, 20.0, 0.0, True, True, False, False, 2, False, 999.0, dark_clear))
    self.assertEqual(out.desired_state, CMD_HIGH_BEAM)
    self.assertEqual(out.reason, HbaReason.STOCK_HIGH_OK)

    # Chronos detects lead car at 160m (even though stock HBA still says 2!) -> instant 0ms LOW
    out = ctrl.update(HbaInputs(10.1, 20.0, 0.0, True, True, True, False, 2, True, 160.0, dark_clear))
    self.assertEqual(out.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out.reason, HbaReason.LEAD_VEHICLE)

    # Lead clears 1.0s later -> still held LOW by anti-flicker timer (2.0s hold)
    out = ctrl.update(HbaInputs(11.1, 20.0, 0.0, True, True, False, False, 2, False, 999.0, dark_clear))
    self.assertEqual(out.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out.reason, HbaReason.TRAFFIC_HOLD)

    # After hold expires (12.2s) -> cleanly back to HIGH
    out = ctrl.update(HbaInputs(12.2, 20.0, 0.0, True, True, False, False, 2, False, 999.0, dark_clear))
    self.assertEqual(out.desired_state, CMD_HIGH_BEAM)

  def test_controller_overrides_stock_false_dip_for_signs_but_dims_instantly_on_oncoming(self):
    det = HbaVisionDetector()
    y_sign, u_sign, v_sign = _blank_night_yuv()
    _draw_blob(y_sign, u_sign, v_sign, 0.58, 0.48, 5, 5, 240, 78, 150)  # yellow diamond sign
    vis_sign = det.analyze_yuv(y_sign, u_sign, v_sign, high_conversion_gain=True, exposure_pct=13.0, high_beam_currently_on=True)

    ctrl = HbaController(mode=HbaMode.SUPPLEMENT)
    # High beams are ON at 50 mph
    out = ctrl.update(HbaInputs(20.0, 22.0, 0.0, True, True, True, False, 2, False, 999.0, vis_sign))
    self.assertEqual(out.desired_state, CMD_HIGH_BEAM)

    # Stock HBA falsely dips to 1 because of the yellow sign -> our controller overrides & keeps HIGH!
    for dt in (0.1, 0.5, 1.0, 2.0):
      out = ctrl.update(HbaInputs(20.0 + dt, 22.0, 0.0, True, True, True, False, 1, False, 999.0, vis_sign))
      self.assertEqual(out.desired_state, CMD_HIGH_BEAM)
      self.assertEqual(out.reason, HbaReason.OVERRIDE_FALSE_DIP)

    # Now an oncoming car crests the hill -> INSTANT 0ms drop to LOW!
    y_car, u_car, v_car = _blank_night_yuv()
    _draw_headlight(y_car, u_car, v_car, 0.44, 0.51, 4, 3, peak_y=250, ring_y=115, outer_y=42)
    _draw_headlight(y_car, u_car, v_car, 0.48, 0.51, 4, 3, peak_y=250, ring_y=115, outer_y=42)
    vis_car = det.analyze_yuv(y_car, u_car, v_car, high_conversion_gain=True, exposure_pct=13.0, high_beam_currently_on=True)
    out = ctrl.update(HbaInputs(22.1, 22.0, 0.0, True, True, True, False, 1, False, 999.0, vis_car))
    self.assertEqual(out.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out.reason, HbaReason.VISION_ONCOMING)

  def test_controller_stalk_and_manual_override(self):
    ctrl = HbaController(mode=HbaMode.SUPPLEMENT)
    # Stalk not in Auto HBA -> always passthrough
    out = ctrl.update(HbaInputs(1.0, 22.0, 0.0, False, True, False, False, 1, False, 999.0, None))
    self.assertEqual(out.desired_state, CMD_PASSTHROUGH)
    self.assertEqual(out.reason, HbaReason.STALK_INACTIVE)

    # Driver pulls manual high-beam/flash stalk -> always passthrough
    out = ctrl.update(HbaInputs(1.1, 22.0, 0.0, True, True, True, True, 1, True, 20.0, None))
    self.assertEqual(out.desired_state, CMD_PASSTHROUGH)
    self.assertEqual(out.reason, HbaReason.MANUAL_OVERRIDE)

  def test_detector_calibration_matches_vp_from_ke(self):
    from openpilot.common.transformations.camera import DEVICE_CAMERAS, get_view_frame_from_calib_frame, vp_from_ke
    nr = DEVICE_CAMERAS[("mici", "os04c10")].narrow_road
    det = HbaVisionDetector(focal_norm_x=nr.focal_length / nr.width, focal_norm_y=nr.focal_length / nr.height)
    y, u, v = _blank_night_yuv()
    for pitch, yaw in ((0.03, -0.04), (-0.00786, -0.03059), (-0.02, 0.025)):
      res = det.analyze_yuv(y, u, v, pitch_rad=pitch, yaw_rad=yaw)
      vp = vp_from_ke(nr.intrinsics @ get_view_frame_from_calib_frame(0.0, pitch, yaw, 1.22))
      self.assertAlmostEqual(res.corridor_center_x, vp[0] / nr.width, places=4)
      self.assertAlmostEqual(res.horizon_y, vp[1] / nr.height, places=4)

  def test_detector_rejects_tall_chevron_and_fog_line_reflection(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv()
    # Tall sharp-edged retroreflective white chevron sign right of center (ang_ar > 1.2, dark ring)
    _draw_blob(y, u, v, 0.54, 0.50, 2, 5, 252, 126, 129)
    # Own high beams lighting close white painted fog line at dy=+0.11 (dim peak_y=200, small)
    _draw_blob(y, u, v, 0.56, 0.61, 1, 1, 200, 120, 128)
    for _ in range(3):
      res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0, high_beam_currently_on=True)
    self.assertFalse(res.oncoming_vehicle)
    self.assertFalse(res.taillight_vehicle)
    self.assertTrue(res.is_dark_road)

  def test_detector_flags_high_overhead_sodium_boulevard_and_blocks_override(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv(bg_y=12)
    # Two high overhead orange sodium streetlamps receding down a lit boulevard
    _draw_blob(y, u, v, 0.35, 0.33, 2, 2, 240, 104, 148)
    _draw_blob(y, u, v, 0.42, 0.39, 2, 2, 232, 108, 146)
    res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0)
    self.assertTrue(res.urban_lit)
    self.assertFalse(res.is_dark_road)

    ctrl = HbaController(mode=HbaMode.SUPPLEMENT)
    out = ctrl.update(HbaInputs(10.0, 20.0, 0.0, True, True, False, False, 1, False, 999.0, res))
    self.assertEqual(out.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out.reason, HbaReason.URBAN_LIT)

  def test_hbad_submaster_extractors_do_not_use_in_operator(self):
    # cereal.messaging.SubMaster defines __getitem__ without __contains__; ensure helpers use .data.get()
    from types import SimpleNamespace
    from openpilot.sunnypilot.hba.hbad import _extract_curvature, _extract_lead, _extract_urban_map_flag

    class FakeSubMaster:
      def __init__(self, data):
        self.data = data

      def __getitem__(self, key):
        return self.data[key]

    sm = FakeSubMaster({
      "radarState": SimpleNamespace(
        leadOne=SimpleNamespace(present=True, dRel=125.0),
        leadTwo=SimpleNamespace(present=False, dRel=0.0),
      ),
      "modelV2": SimpleNamespace(
        leadsV3=[SimpleNamespace(prob=0.8, x=[110.0])],
        position=SimpleNamespace(x=[float(i * 3) for i in range(20)], y=[-2.0 if i == 14 else 0.0 for i in range(20)]),
      ),
      "liveMapDataSP": SimpleNamespace(speedLimitValid=True, speedLimit=10.0),
    })
    found, dist = _extract_lead(sm)
    self.assertTrue(found)
    self.assertAlmostEqual(dist, 110.0)
    # Left curve (y < 0 in device frame) -> positive curvature
    self.assertGreater(_extract_curvature(sm), 0.0)
    self.assertTrue(_extract_urban_map_flag(sm))

  def test_extract_half_res_yuv_with_stride_padding(self):
    from types import SimpleNamespace
    from openpilot.sunnypilot.hba.hbad import _extract_half_res_yuv

    # Simulate Qualcomm ION NV12 buffer: 1344x760 with stride=1408, uv_offset=1408*768, exact UV tail
    w, h, stride, uv_offset = 1344, 760, 1408, 1408 * 768
    raw = bytearray(uv_offset + stride * (h // 2))
    # Fill Y=200 at (row=20, col=40), U=90, V=180 at UV row=10, col pair 40..41
    raw[20 * stride + 40] = 200
    raw[uv_offset + 10 * stride + 40] = 90
    raw[uv_offset + 10 * stride + 41] = 180
    buf = SimpleNamespace(width=w, height=h, stride=stride, uv_offset=uv_offset, data=memoryview(raw))
    y_h, u_h, v_h = _extract_half_res_yuv(buf)
    self.assertEqual(y_h.shape, (h // 2, w // 2))
    self.assertEqual(u_h.shape, (h // 2, w // 2))
    self.assertEqual(v_h.shape, (h // 2, w // 2))
    self.assertEqual(int(y_h[10, 20]), 200)
    self.assertEqual(int(u_h[10, 20]), 90)
    self.assertEqual(int(v_h[10, 20]), 180)

  def test_detector_rejects_small_white_roadside_reflectors_single_and_paired(self):
    det = HbaVisionDetector()
    ctrl = HbaController(mode=HbaMode.SUPPLEMENT)
    y, u, v = _blank_night_yuv(bg_y=8)
    # Pair of small sharp white delineator reflectors along left guardrail & right shoulder (no optical bloom)
    _draw_blob(y, u, v, 0.42, 0.505, 1, 2, 238, 128, 128)
    _draw_blob(y, u, v, 0.55, 0.510, 2, 2, 236, 128, 128)
    # Close right-shoulder white post on high-beam-lit fog line (dy=+0.045, dx=+0.05)
    y[195:225, 345:405] = 32  # lit shoulder asphalt
    _draw_blob(y, u, v, 0.55, 0.545, 2, 2, 228, 128, 128)

    for k in range(8):
      res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0, high_beam_currently_on=True)
      self.assertFalse(res.oncoming_vehicle)
      self.assertFalse(res.ambiguous_corridor_light)
      self.assertTrue(res.is_dark_road)
      out = ctrl.update(HbaInputs(10.0 + k * 0.25, 22.0, 0.0, True, True, True, False, 1, False, 999.0, res))
      if k >= 6:
        self.assertEqual(out.desired_state, CMD_HIGH_BEAM)
        self.assertEqual(out.reason, HbaReason.OVERRIDE_FALSE_DIP)

  def test_detector_rejects_text_split_speed_limit_sign_and_rectangular_white_sign(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv(bg_y=8)
    # Simulate a bright retroreflective white "SPEED LIMIT 55" sign on right edge of corridor:
    # dark text across the middle splits the white rectangle into upper/lower & left/right bright fragments
    _draw_blob(y, u, v, 0.56, 0.482, 5, 2, 245, 128, 128)  # top white bar above "SPEED LIMIT"
    _draw_blob(y, u, v, 0.553, 0.495, 2, 3, 244, 128, 128)  # left white margin beside "55"
    _draw_blob(y, u, v, 0.567, 0.495, 2, 3, 244, 128, 128)  # right white margin beside "55"
    # Large crisp horizontal white rectangular regulatory sign on left curve edge (like seg43 t=46.8s)
    _draw_blob(y, u, v, 0.40, 0.482, 7, 4, 244, 128, 128)

    for _ in range(3):
      res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0, high_beam_currently_on=True)
      self.assertFalse(res.oncoming_vehicle)
      self.assertFalse(res.ambiguous_corridor_light)
      self.assertTrue(res.is_dark_road)

  def test_detector_rejects_white_plaque_stacked_between_yellow_signs(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv(bg_y=8)
    # Yellow warning diamond above & yellow speed plaque below a small white sign on the same post
    _draw_blob(y, u, v, 0.52, 0.485, 4, 4, 240, 72, 152)  # upper yellow sign
    _draw_blob(y, u, v, 0.52, 0.505, 3, 2, 242, 128, 128)  # middle white plaque
    _draw_blob(y, u, v, 0.52, 0.522, 4, 3, 238, 72, 152)  # lower yellow plaque

    for _ in range(3):
      res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.0, high_beam_currently_on=True)
      self.assertFalse(res.oncoming_vehicle)
      self.assertFalse(res.ambiguous_corridor_light)
      self.assertTrue(res.is_dark_road)

  def test_detector_rejects_orange_construction_signs_on_c4_night_floor(self):
    det = HbaVisionDetector()
    # Comma Four os04c10 midnight sky pedestal sits at Y=27 (must still register is_dark_road=True!)
    y, u, v = _blank_night_yuv(bg_y=27)
    # Pair of flanking fluorescent orange construction diamonds above horizon (seg113 f=762 / seg117 f=88)
    _draw_blob(y, u, v, 0.45, 0.485, 3, 3, 100, 88, 182)
    _draw_blob(y, u, v, 0.56, 0.485, 3, 3, 95, 92, 172)
    # Bright orange diamond construction sign on curve (U=65, V=162)
    _draw_blob(y, u, v, 0.54, 0.480, 4, 4, 155, 65, 162)
    # Elevated left-shoulder orange diamond & left-shoulder tall white WORK ZONE sign (must NOT count as streetlights)
    _draw_blob(y, u, v, 0.40, 0.435, 5, 5, 232, 95, 138)
    _draw_blob(y, u, v, 0.36, 0.432, 6, 9, 235, 126, 128)

    for _ in range(3):
      res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.23, high_beam_currently_on=True)
      self.assertFalse(res.oncoming_vehicle)
      self.assertFalse(res.taillight_vehicle)
      self.assertFalse(res.ambiguous_corridor_light)
      self.assertFalse(res.urban_lit)
      self.assertEqual(res.overhead_light_count, 0)
      self.assertTrue(res.is_dark_road)

  def test_detector_rejects_striped_construction_barrels_but_catches_real_traffic_inside_zone(self):
    det = HbaVisionDetector()
    y, u, v = _blank_night_yuv(bg_y=27)
    # Rows of orange-and-white striped construction drums on left & right shoulders (seg113 f=1138 / seg117 f=1146)
    barrels = [
      (0.36, 0.525, 3, 2),
      (0.40, 0.518, 2, 2),
      (0.43, 0.512, 2, 1),
      (0.57, 0.515, 2, 2),
      (0.61, 0.522, 3, 2),
      (0.65, 0.530, 3, 2),
    ]
    for cx, cy, rx, ry in barrels:
      # Top orange stripe + middle white stripe + bottom orange stripe (zero optical bloom)
      _draw_blob(y, u, v, cx, cy - 0.008, rx, ry, 115, 84, 174)
      _draw_blob(y, u, v, cx, cy, rx, ry, 234, 124, 131)
      _draw_blob(y, u, v, cx, cy + 0.008, rx, ry, 110, 86, 172)
    # Distant shoulder orange barrel whose white stripe hasn't hit bright_thresh yet
    _draw_blob(y, u, v, 0.455, 0.506, 2, 1, 105, 92, 170)

    for _ in range(3):
      res = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.23, high_beam_currently_on=True)
      self.assertFalse(res.oncoming_vehicle)
      self.assertFalse(res.taillight_vehicle)
      self.assertFalse(res.ambiguous_corridor_light)
      self.assertTrue(res.is_dark_road)

    # Real distant car with pure red taillights in the center lane INSIDE the same barrel zone -> MUST detect!
    y_car, u_car, v_car = y.copy(), u.copy(), v.copy()
    _draw_blob(y_car, u_car, v_car, 0.494, 0.505, 2, 1, 120, 104, 176)
    _draw_blob(y_car, u_car, v_car, 0.508, 0.505, 2, 1, 120, 104, 176)
    res_tail = det.analyze_yuv(y_car, u_car, v_car, high_conversion_gain=True, exposure_pct=13.23, high_beam_currently_on=True)
    self.assertTrue(res_tail.taillight_vehicle)

    # Real blooming oncoming car headlights INSIDE the same barrel zone -> MUST detect!
    y_on, u_on, v_on = y.copy(), u.copy(), v.copy()
    _draw_headlight(y_on, u_on, v_on, 0.45, 0.515, 3, 2, peak_y=250, ring_y=120, outer_y=55)
    _draw_headlight(y_on, u_on, v_on, 0.48, 0.515, 3, 2, peak_y=250, ring_y=120, outer_y=55)
    res_on = det.analyze_yuv(y_on, u_on, v_on, high_conversion_gain=True, exposure_pct=13.23, high_beam_currently_on=True)
    self.assertTrue(res_on.oncoming_vehicle)

  def test_hbad_extract_lead_rejects_highway_barrel_ghost_leads(self):
    from types import SimpleNamespace
    from openpilot.sunnypilot.hba.hbad import _extract_lead

    class FakeSubMaster:
      def __init__(self, data):
        self.data = data

    class CapnpLikeList:
      """Mimics pycapnp _DynamicListReader: supports len() and integer __getitem__, rejects slices."""
      def __init__(self, items):
        self._items = items

      def __len__(self):
        return len(self._items)

      def __getitem__(self, idx):
        if not isinstance(idx, int):
          raise TypeError("an integer is required")
        return self._items[idx]

    # Unconfirmed 3.7m prob=0.48 barrel ghost at 77 mph (34.4 m/s) -> must NOT block high beams
    sm_ghost = FakeSubMaster({
      "radarState": SimpleNamespace(
        leadOne=SimpleNamespace(present=False, dRel=0.0),
        leadTwo=SimpleNamespace(present=False, dRel=0.0),
      ),
      "modelV2": SimpleNamespace(
        leadsV3=CapnpLikeList([SimpleNamespace(prob=0.48, x=[3.7]), SimpleNamespace(prob=0.58, x=[2.1])]),
      ),
    })
    found, dist = _extract_lead(sm_ghost, v_ego=34.4)
    self.assertFalse(found)
    self.assertEqual(dist, 999.0)

    # Real distant lead at 115m prob=0.65 -> MUST block high beams
    sm_real = FakeSubMaster({
      "radarState": SimpleNamespace(
        leadOne=SimpleNamespace(present=False, dRel=0.0),
        leadTwo=SimpleNamespace(present=False, dRel=0.0),
      ),
      "modelV2": SimpleNamespace(
        leadsV3=[SimpleNamespace(prob=0.65, x=[115.0])],
      ),
    })
    found, dist = _extract_lead(sm_real, v_ego=34.4)
    self.assertTrue(found)
    self.assertAlmostEqual(dist, 115.0)

  def test_safety_defers_to_stock_on_distant_vp_cars_and_featureless_dark_road(self):
    det = HbaVisionDetector()
    ctrl = HbaController(mode=HbaMode.SUPPLEMENT)

    # 1. Featureless dark road (no signs/noncar distractors) with stock=1 -> NEVER override stock to HIGH
    y0, u0, v0 = _blank_night_yuv(bg_y=27)
    res0 = det.analyze_yuv(y0, u0, v0, high_conversion_gain=True, exposure_pct=13.23)
    self.assertTrue(res0.is_dark_road)
    self.assertEqual(res0.noncar_light_count, 0)
    for k in range(10):
      out = ctrl.update(HbaInputs(10.0 + k * 0.2, 34.0, 0.0, True, True, False, False, 1, False, 999.0, res0))
      self.assertEqual(out.desired_state, CMD_LOW_BEAM)
      self.assertEqual(out.reason, HbaReason.STOCK_LOW_WAIT)

    # 2. 1-pixel distant 350m red taillight speck at vanishing point + right shoulder sign -> defer to stock=1!
    y1, u1, v1 = _blank_night_yuv(bg_y=27)
    _draw_blob(y1, u1, v1, 0.60, 0.49, 4, 4, 240, 72, 150)  # right-shoulder yellow sign (noncar >= 1)
    y1[192, 338] = 95
    u1[192, 338] = 104
    v1[192, 338] = 176
    res1 = det.analyze_yuv(y1, u1, v1, high_conversion_gain=True, exposure_pct=13.23)
    self.assertTrue(res1.ambiguous_corridor_light)
    self.assertFalse(res1.taillight_vehicle)
    out1 = ctrl.update(HbaInputs(20.0, 34.0, 0.0, True, True, False, False, 1, False, 999.0, res1))
    self.assertEqual(out1.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out1.reason, HbaReason.STOCK_DIM_DEFER)

    # 3. Tiny distant oncoming headlight in vanishing zone (seg115 f=802) -> ambiguous -> defer to stock=1!
    y2, u2, v2 = _blank_night_yuv(bg_y=27)
    _draw_blob(y2, u2, v2, 0.475, 0.492, 1, 1, 234, 129, 129)
    res2 = det.analyze_yuv(y2, u2, v2, high_conversion_gain=True, exposure_pct=13.23)
    self.assertTrue(res2.ambiguous_corridor_light)
    self.assertFalse(res2.oncoming_vehicle)
    out2 = ctrl.update(HbaInputs(25.0, 34.0, 0.0, True, True, False, False, 1, False, 999.0, res2))
    self.assertEqual(out2.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out2.reason, HbaReason.STOCK_DIM_DEFER)

    # 4. Right-shoulder green highway exit sign fragments (seg117 f=328) -> must NOT trip urban_lit
    y3, u3, v3 = _blank_night_yuv(bg_y=27)
    _draw_blob(y3, u3, v3, 0.652, 0.474, 2, 1, 225, 115, 89)
    _draw_blob(y3, u3, v3, 0.656, 0.480, 2, 1, 225, 128, 92)
    res3 = det.analyze_yuv(y3, u3, v3, high_conversion_gain=True, exposure_pct=13.23)
    self.assertFalse(res3.urban_lit)

  def test_controller_does_not_self_strobe_on_high_beam_sign_reflections(self):
    from openpilot.sunnypilot.hba.detector import VisionDetection
    ctrl = HbaController(mode=HbaMode.SUPPLEMENT)
    # Simulate 06:14:44..06:14:58 feedback loop: when high=1, own beams illuminate signs (oh=2 or fleeting amb);
    # when high=0, signs darken (oh=1, amb=False). Must NOT rapidly strobe ON/OFF!
    flips = 0
    prev = None
    high_on = True
    # Start in stock=2 HIGH
    vis_clear = VisionDetection(False, False, False, False, True, 0, 2, 27.0, 0.5, 0.5)
    out = ctrl.update(HbaInputs(10.0, 34.0, 0.0, True, True, True, False, 2, False, 999.0, vis_clear))
    prev = out.desired_state
    # Now stock=1 for 10 seconds while high=1 causes oh=2 sign reflections and occasional 0.2s amb blips
    for step in range(1, 101):
      t = 10.0 + step * 0.1
      # If high beams are ON, signs reflect oh=2 (not urban_lit) and a brief 0.2s amb blip at step 20..21
      if high_on:
        amb = step in (20, 21)
        vis = VisionDetection(False, False, amb, False, True, 2, 8, 27.0, 0.5, 0.5)
      else:
        vis = VisionDetection(False, False, False, False, True, 1, 2, 27.0, 0.5, 0.5)
      out = ctrl.update(HbaInputs(t, 34.0, 0.0, True, True, high_on, False, 1, False, 999.0, vis))
      if out.desired_state != prev:
        flips += 1
        prev = out.desired_state
      high_on = out.desired_state == CMD_HIGH_BEAM
    # Should stay rock-steady HIGH across oh=2 & 0.2s amb blip -> 0 flips!
    self.assertEqual(flips, 0)
    # Now simulate sustained 0.5s amb (real distant car) -> dims cleanly and stays LOW >= 4.0s (no rapid re-strobe!)
    for step in range(101, 107):
      t = 10.0 + step * 0.1
      vis_amb = VisionDetection(False, False, True, False, True, 0, 2, 27.0, 0.5, 0.5)
      out = ctrl.update(HbaInputs(t, 34.0, 0.0, True, True, high_on, False, 1, False, 999.0, vis_amb))
      high_on = out.desired_state == CMD_HIGH_BEAM
    self.assertEqual(out.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out.reason, HbaReason.STOCK_DIM_DEFER)
    # 2.5s later with clear dark road & stock=1 -> MUST still stay LOW (respecting 4.0s MIN_LOW_BEAM_BEFORE_OVERRIDE_S)
    for step in range(107, 132):
      t = 10.0 + step * 0.1
      out = ctrl.update(HbaInputs(t, 34.0, 0.0, True, True, False, False, 1, False, 999.0, vis_clear))
      self.assertEqual(out.desired_state, CMD_LOW_BEAM)

  def test_detector_catches_deep_red_uphill_and_left_lane_taillights_and_median_oncoming_pairs(self):
    det = HbaVisionDetector()

    # 1. Uphill distant deep-red LED taillights (Y=54, U=114, V=180, dy=-0.044) like seg4 f=120
    y, u, v = _blank_night_yuv(bg_y=27)
    _draw_blob(y, u, v, 0.470, 0.456, 1, 0, 54, 114, 180)
    _draw_blob(y, u, v, 0.478, 0.456, 1, 0, 56, 112, 178)
    res_up = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.2)
    self.assertTrue(res_up.taillight_vehicle)

    # 2. Adjacent left-lane passing pickup truck taillights (dx=-0.35..-0.24, r>3.0) like seg2 f=1100
    y2, u2, v2 = _blank_night_yuv(bg_y=27)
    _draw_blob(y2, u2, v2, 0.15, 0.51, 3, 2, 82, 110, 186)
    _draw_blob(y2, u2, v2, 0.25, 0.51, 3, 2, 86, 110, 186)
    res_left = det.analyze_yuv(y2, u2, v2, high_conversion_gain=True, exposure_pct=13.2)
    self.assertTrue(res_left.taillight_vehicle)

    # 3. Divided-highway oncoming car pair on left (dx=-0.25..-0.23, modest +4 bloom above C4 Y=27 floor)
    y3, u3, v3 = _blank_night_yuv(bg_y=27)
    for cx_n in (0.25, 0.27):
      cx_px, cy_px = int(cx_n * 672), int(0.51 * 380)
      y3[cy_px - 12:cy_px + 13, cx_px - 12:cx_px + 13] = np.maximum(
        y3[cy_px - 12:cy_px + 13, cx_px - 12:cx_px + 13], np.uint8(31),
      )
      y3[cy_px - 4:cy_px + 5, cx_px - 4:cx_px + 5] = np.maximum(
        y3[cy_px - 4:cy_px + 5, cx_px - 4:cx_px + 5], np.uint8(45),
      )
      _draw_blob(y3, u3, v3, cx_n, 0.51, 2, 1, 240, 128, 128)
    res_on = det.analyze_yuv(y3, u3, v3, high_conversion_gain=True, exposure_pct=13.2)
    self.assertTrue(res_on.oncoming_vehicle)

  def test_wide_camera_detects_passing_taillights_but_ignores_wide_barrels_and_hood(self):
    det = HbaVisionDetector()

    # 1. Passing SUV on far-left flank in wide_road (dx=-0.38, dy=+0.02, warm overexposed red core) like seg4 f=460
    wy, wu, wv = _blank_night_yuv(bg_y=27)
    _draw_blob(wy, wu, wv, 0.12, 0.52, 3, 2, 125, 72, 171)
    w_on, w_tail = det.analyze_wide_yuv(wy, wu, wv, narrow_barrel_zone=False)
    self.assertFalse(w_on)
    self.assertTrue(w_tail)

    # 2. Passing semi on right flank in wide_road (dx=+0.31, dy=+0.11, pure red marker) like seg113 f=260
    wy2, wu2, wv2 = _blank_night_yuv(bg_y=27)
    _draw_blob(wy2, wu2, wv2, 0.81, 0.61, 4, 2, 80, 101, 204)
    w_on2, w_tail2 = det.analyze_wide_yuv(wy2, wu2, wv2, narrow_barrel_zone=False)
    self.assertFalse(w_on2)
    self.assertTrue(w_tail2)

    # 3. Close striped construction barrels on wide flanks (white bands stacked above/below orange) -> MUST reject!
    wy3, wu3, wv3 = _blank_night_yuv(bg_y=27)
    for cx in (0.31, 0.35, 0.68, 0.72):
      _draw_blob(wy3, wu3, wv3, cx, 0.545, 4, 1, 210, 126, 128)  # top white barrel stripe
      _draw_blob(wy3, wu3, wv3, cx, 0.558, 4, 2, 95, 88, 168)    # middle orange barrel band
      _draw_blob(wy3, wu3, wv3, cx, 0.571, 4, 1, 210, 126, 128)  # bottom white barrel stripe
    w_on3, w_tail3 = det.analyze_wide_yuv(wy3, wu3, wv3, narrow_barrel_zone=True)
    self.assertFalse(w_on3)
    self.assertFalse(w_tail3)

    # 4. Red hood reflection at bottom of wide frame (dy=+0.18) -> MUST ignore!
    wy4, wu4, wv4 = _blank_night_yuv(bg_y=27)
    _draw_blob(wy4, wu4, wv4, 0.34, 0.68, 4, 3, 120, 110, 192)
    w_on4, w_tail4 = det.analyze_wide_yuv(wy4, wu4, wv4, narrow_barrel_zone=False)
    self.assertFalse(w_on4)
    self.assertFalse(w_tail4)

    # 5. Off-road right-side Christmas display above horizon & roadside LED sign in ditch (route 001e seg10/seg17) -> MUST ignore!
    wy5, wu5, wv5 = _blank_night_yuv(bg_y=27)
    _draw_blob(wy5, wu5, wv5, 0.76, 0.48, 3, 3, 120, 95, 175)   # elevated hillside display (dx=+0.26, dy=-0.02)
    _draw_blob(wy5, wu5, wv5, 0.89, 0.48, 2, 2, 110, 108, 185)  # far-right yard light above horizon
    _draw_blob(wy5, wu5, wv5, 0.78, 0.52, 4, 3, 110, 102, 192)  # far-right ditch LED sign (dx=+0.28, dy=+0.02 -> dx/dy=14)
    _draw_blob(wy5, wu5, wv5, 0.66, 0.56, 2, 1, 62, 113, 180)   # dim ground reflection under sign (peak_y=62)
    w_on5, w_tail5 = det.analyze_wide_yuv(wy5, wu5, wv5, narrow_barrel_zone=False)
    self.assertFalse(w_on5)
    self.assertFalse(w_tail5)

    # 6. Narrow right-shoulder red LED signboard at horizon (route 001e seg9/seg10) -> MUST ignore!
    ny, nu, nv = _blank_night_yuv(bg_y=27)
    _draw_blob(ny, nu, nv, 0.75, 0.503, 14, 7, 115, 101, 192)   # large red LED signboard off right shoulder
    res_sign = det.analyze_yuv(ny, nu, nv, high_conversion_gain=True, exposure_pct=14.0, high_beam_currently_on=True)
    self.assertFalse(res_sign.taillight_vehicle)

  def test_controller_blocks_override_on_tiny_reflector_or_bsm_and_uses_leaky_amb_debounce(self):
    from openpilot.sunnypilot.hba.detector import VisionDetection
    ctrl = HbaController(mode=HbaMode.SUPPLEMENT)

    # 1. Single tiny shoulder reflector (noncar=1, strong_distractor=0) with stock=1 -> MUST NOT override!
    vis_tiny = VisionDetection(False, False, False, False, True, 0, 1, 27.0, 0.5, 0.5, strong_distractor_count=0)
    for k in range(25):
      out = ctrl.update(HbaInputs(10.0 + k * 0.1, 32.0, 0.0, True, True, False, False, 1, False, 999.0, vis_tiny))
      self.assertEqual(out.desired_state, CMD_LOW_BEAM)
      self.assertEqual(out.reason, HbaReason.STOCK_LOW_WAIT)

    # 2. BSM active blocks OVERRIDE_FALSE_DIP against stock=1, but NEVER dims stock=2 (e.g. jersey barrier)!
    vis_sign = VisionDetection(False, False, False, False, True, 0, 2, 27.0, 0.5, 0.5, strong_distractor_count=2)
    out_s2 = ctrl.update(HbaInputs(15.0, 32.0, 0.0, True, True, True, False, 2, False, 999.0, vis_sign, blindspot_active=True))
    self.assertEqual(out_s2.desired_state, CMD_HIGH_BEAM)
    self.assertEqual(out_s2.reason, HbaReason.STOCK_HIGH_OK)
    out_s1 = ctrl.update(HbaInputs(15.1, 32.0, 0.0, True, True, True, False, 1, False, 999.0, vis_sign, blindspot_active=True))
    self.assertEqual(out_s1.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out_s1.reason, HbaReason.STOCK_LOW_WAIT)

    # 3. Leaky amb debounce: flickering distant car (True, True, False, True, True) dims in <=0.5s instead of resetting!
    ctrl.reset()
    ctrl.update(HbaInputs(20.0, 32.0, 0.0, True, True, True, False, 2, False, 999.0, vis_sign))
    vis_amb = VisionDetection(False, False, True, False, True, 0, 2, 27.0, 0.5, 0.5, strong_distractor_count=2)
    pattern = (True, True, False, True, True)
    high_on = True
    for idx_p, is_amb in enumerate(pattern, start=1):
      out_p = ctrl.update(HbaInputs(20.0 + idx_p * 0.1, 32.0, 0.0, True, True, high_on, False, 1, False, 999.0, vis_amb if is_amb else vis_sign))
      high_on = out_p.desired_state == CMD_HIGH_BEAM
    self.assertEqual(out_p.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out_p.reason, HbaReason.STOCK_DIM_DEFER)

  def test_detector_studio_swing_ceiling_catches_close_single_and_wide_headlights(self):
    det = HbaVisionDetector()

    # 1. Close oncoming headlight at dy=+0.08 capped at BT.601 studio-swing Y=237 -> instant oncoming
    y, u, v = _blank_night_yuv(bg_y=27)
    _draw_headlight(y, u, v, 0.44, 0.58, 4, 3, peak_y=237, ring_y=120, outer_y=55)
    res_close = det.analyze_yuv(y, u, v, high_conversion_gain=True, exposure_pct=13.2)
    self.assertTrue(res_close.oncoming_vehicle)

    # 2. Single blooming oncoming headlight on curve capped at Y=237 -> frame-1 oncoming
    det.reset()
    y_s, u_s, v_s = _blank_night_yuv(bg_y=27)
    _draw_headlight(y_s, u_s, v_s, 0.46, 0.52, 4, 2, peak_y=237, ring_y=115, outer_y=50)
    res_single = det.analyze_yuv(y_s, u_s, v_s, high_conversion_gain=True, exposure_pct=13.2)
    self.assertTrue(res_single.oncoming_vehicle)

    # 3. Wide-camera flank oncoming headlight capped at Y=237 -> wide_oncoming=True
    wy, wu, wv = _blank_night_yuv(bg_y=27)
    _draw_headlight(wy, wu, wv, 0.25, 0.52, 4, 3, peak_y=237, ring_y=120, outer_y=55)
    w_on, w_tail = det.analyze_wide_yuv(wy, wu, wv, narrow_barrel_zone=False)
    self.assertTrue(w_on)
    self.assertFalse(w_tail)

    # 4. Close non-blooming white fog line at dy=+0.08 even at Y=237 -> still rejected
    det.reset()
    y_f, u_f, v_f = _blank_night_yuv(bg_y=27)
    _draw_blob(y_f, u_f, v_f, 0.55, 0.58, 3, 2, 237, 128, 128)
    res_fog = det.analyze_yuv(y_f, u_f, v_f, high_conversion_gain=True, exposure_pct=13.2, high_beam_currently_on=True)
    self.assertFalse(res_fog.oncoming_vehicle)

  def test_detector_high_beam_onset_foreground_luma_does_not_trip_urban_lit(self):
    det = HbaVisionDetector()
    y_low, u_low, v_low = _blank_night_yuv(bg_y=28)
    res_low = det.analyze_yuv(y_low, u_low, v_low, high_conversion_gain=True, exposure_pct=13.2, high_beam_currently_on=False)
    self.assertFalse(res_low.urban_lit)
    self.assertTrue(res_low.is_dark_road)

    # High beams turn ON and brightly illuminate foreground road below horizon (mean_scene_luma > 70, dark sky Y=28)
    y_hi, u_hi, v_hi = _blank_night_yuv(bg_y=28)
    y_hi[200:, :] = 155
    for _ in range(12):
      res_hi = det.analyze_yuv(y_hi, u_hi, v_hi, high_conversion_gain=True, exposure_pct=13.2, high_beam_currently_on=True)
      self.assertFalse(res_hi.urban_lit)
      self.assertTrue(res_hi.is_dark_road)
      self.assertGreater(res_hi.mean_scene_luma, 58.0)

    # Real oncoming car during high-beam onset must still be detected immediately (never skipped by short-circuit)
    y_car, u_car, v_car = y_hi.copy(), u_hi.copy(), v_hi.copy()
    _draw_headlight(y_car, u_car, v_car, 0.44, 0.51, 4, 3, peak_y=237, ring_y=120, outer_y=55)
    _draw_headlight(y_car, u_car, v_car, 0.48, 0.51, 4, 3, peak_y=237, ring_y=120, outer_y=55)
    res_car = det.analyze_yuv(y_car, u_car, v_car, high_conversion_gain=True, exposure_pct=13.2, high_beam_currently_on=True)
    self.assertTrue(res_car.oncoming_vehicle)

    # Genuinely bright upper sky after onset still flags urban_lit
    y_lit, u_lit, v_lit = _blank_night_yuv(bg_y=52)
    res_lit = det.analyze_yuv(y_lit, u_lit, v_lit, high_conversion_gain=True, exposure_pct=13.2, high_beam_currently_on=True)
    self.assertTrue(res_lit.urban_lit)
    self.assertFalse(res_lit.is_dark_road)

  def test_controller_debounces_urban_and_enforces_min_on_and_min_off_holds(self):
    from openpilot.sunnypilot.hba.detector import VisionDetection
    ctrl = HbaController(mode=HbaMode.SUPPLEMENT)
    vis_dark = VisionDetection(False, False, False, False, True, 0, 0, 28.0, 0.5, 0.5)
    vis_urban = VisionDetection(False, False, False, True, False, 3, 3, 46.0, 0.5, 0.5)
    vis_car = VisionDetection(True, False, False, False, True, 0, 0, 28.0, 0.5, 0.5)

    # Turn HIGH on dark road with stock=2
    out = ctrl.update(HbaInputs(10.0, 22.0, 0.0, True, True, False, False, 2, False, 999.0, vis_dark))
    self.assertEqual(out.desired_state, CMD_HIGH_BEAM)

    # Transient 0.3s urban_lit glitch right after high beams ignite -> MUST NOT self-strobe!
    for step in range(1, 4):
      out = ctrl.update(HbaInputs(10.0 + step * 0.1, 22.0, 0.0, True, True, True, False, 2, False, 999.0, vis_urban))
      self.assertEqual(out.desired_state, CMD_HIGH_BEAM)
    # Scene settles dark -> remains steady HIGH past 1.5s without delayed urban hold firing
    for step in range(4, 20):
      out = ctrl.update(HbaInputs(10.0 + step * 0.1, 22.0, 0.0, True, True, True, False, 2, False, 999.0, vis_dark))
      self.assertEqual(out.desired_state, CMD_HIGH_BEAM)

    # Sustained urban_lit (>= 0.8s) after min ON hold smoothly dims to URBAN_LIT
    for step in range(20, 29):
      out = ctrl.update(HbaInputs(10.0 + step * 0.1, 22.0, 0.0, True, True, True, False, 2, False, 999.0, vis_urban))
    self.assertEqual(out.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out.reason, HbaReason.URBAN_LIT)

    # Real oncoming car dims in 0 ms even 0.1 s after high beams turn on (never delayed by MIN_HIGH_BEAM_HOLD_S!)
    ctrl.reset()
    out = ctrl.update(HbaInputs(30.0, 22.0, 0.0, True, True, False, False, 2, False, 999.0, vis_dark))
    self.assertEqual(out.desired_state, CMD_HIGH_BEAM)
    out = ctrl.update(HbaInputs(30.1, 22.0, 0.0, True, True, True, False, 2, False, 999.0, vis_car))
    self.assertEqual(out.desired_state, CMD_LOW_BEAM)
    self.assertEqual(out.reason, HbaReason.VISION_ONCOMING)

    # Rapid stock 2 -> 1 -> 2 flicker: held ON during <1.5s glitch, and once OFF held LOW >= 2.0s even if stock=2
    ctrl.reset()
    out = ctrl.update(HbaInputs(50.0, 22.0, 0.0, True, True, False, False, 2, False, 999.0, vis_dark))
    self.assertEqual(out.desired_state, CMD_HIGH_BEAM)
    out = ctrl.update(HbaInputs(50.3, 22.0, 0.0, True, True, True, False, 1, False, 999.0, vis_dark))
    self.assertEqual(out.desired_state, CMD_HIGH_BEAM)
    # After MIN_HIGH_BEAM_HOLD_S (51.6s), featureless stock=1 drops cleanly to LOW
    out = ctrl.update(HbaInputs(51.6, 22.0, 0.0, True, True, True, False, 1, False, 999.0, vis_dark))
    self.assertEqual(out.desired_state, CMD_LOW_BEAM)
    # 0.5s later (52.1s), stock flickers back to 2 -> MUST stay LOW for MIN_LOW_BEAM_HOLD_S (2.0s)
    out = ctrl.update(HbaInputs(52.1, 22.0, 0.0, True, True, False, False, 2, False, 999.0, vis_dark))
    self.assertEqual(out.desired_state, CMD_LOW_BEAM)
    # At 53.7s (>= 2.0s since 51.6s), cleanly turns back HIGH
    out = ctrl.update(HbaInputs(53.7, 22.0, 0.0, True, True, False, False, 2, False, 999.0, vis_dark))
    self.assertEqual(out.desired_state, CMD_HIGH_BEAM)


if __name__ == "__main__":
  unittest.main()
