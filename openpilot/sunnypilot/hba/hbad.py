#!/usr/bin/env python3
"""Custom High Beam Assist daemon (hbad) for Comma Four / sunnypilot.

Runs at ~10 Hz pinned to LITTLE/Silver cores (0-3) with nice +10 so it never
contends with driving cores (4-7). Reads NV12 frames from camerad's
VISION_STREAM_NARROW_ROAD, fuses Chronos leads + calibration + exposure +
stock MFC HBA state, and publishes atomic HBA commands via /dev/shm/hba_cmd.
"""
from __future__ import annotations

import os
import time
import numpy as np

from openpilot.sunnypilot.hba.controller import HbaController, HbaInputs, HbaMode, HbaReason
from openpilot.sunnypilot.hba.detector import HbaVisionDetector
from openpilot.sunnypilot.hba.ipc import CMD_PASSTHROUGH, read_hba_car_state, write_hba_cmd

TARGET_HZ = 10.0
MIN_PERIOD_S = 1.0 / TARGET_HZ
# Speed limit below which OSM marks a residential/urban street (25 mph = 11.176 m/s)
URBAN_SPEED_LIMIT_MS = 11.2


def _extract_half_res_yuv(buf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Zero-copy half-res (H/2, W/2) Y, U, V views from camerad NV12 VisionBuf."""
  h = int(buf.height)
  w = int(buf.width)
  stride = int(buf.stride)
  uv_offset = int(buf.uv_offset)
  uv_h = h // 2

  raw = memoryview(buf.data)
  y_full = np.frombuffer(raw, dtype=np.uint8, count=stride * h).reshape((h, stride))[:, :w]
  uv_full = np.frombuffer(raw, dtype=np.uint8, offset=uv_offset, count=stride * uv_h).reshape((uv_h, stride))[:, :w]

  y_half = y_full[::2, ::2]
  u_half = uv_full[:, 0::2]
  v_half = uv_full[:, 1::2]
  # Match shapes safely if height/width was odd
  mh = min(y_half.shape[0], u_half.shape[0])
  mw = min(y_half.shape[1], u_half.shape[1])
  return y_half[:mh, :mw], u_half[:mh, :mw], v_half[:mh, :mw]


def _read_mode(mode_file: str = "/data/hba_mode") -> HbaMode:
  # Default to SUPPLEMENT (2) when enabled; allow runtime override via /data/hba_mode if set
  try:
    if os.path.exists(mode_file):
      with open(mode_file) as f:
        val = f.read().strip().lower()
      if val in ("0", "off"):
        return HbaMode.OFF
      if val in ("1", "veto", "veto_only"):
        return HbaMode.VETO_ONLY
      if val in ("2", "supplement", "full"):
        return HbaMode.SUPPLEMENT
  except OSError:
    pass
  return HbaMode.SUPPLEMENT


def _extract_lead(sm, v_ego: float = 0.0) -> tuple[bool, float]:
  """Check radarState and primary modelV2.leadsV3 for closest real lead vehicle."""
  best_dist = 1e9
  found = False

  radar_state = sm.data.get("radarState")
  if radar_state is not None:
    for lead in (radar_state.leadOne, radar_state.leadTwo):
      if lead.present and 0.0 < lead.dRel < best_dist:
        best_dist = float(lead.dRel)
        found = True

  model_v2 = sm.data.get("modelV2")
  if model_v2 is not None and len(model_v2.leadsV3) > 0:
    # capnp _DynamicListReader supports integer indexing, not slicing ([:2])
    n_leads = min(len(model_v2.leadsV3), 2)
    for idx_l in range(n_leads):
      lead = model_v2.leadsV3[idx_l]
      if lead.prob >= 0.55 and len(lead.x) > 0:
        d = float(lead.x[0])
        # Reject brief unconfirmed vision-only <6 m ghosts (e.g. close construction barrels at highway speed)
        if v_ego >= 15.0 and d < 6.0 and lead.prob < 0.85:
          continue
        if 0.0 < d < best_dist:
          best_dist = d
          found = True

  return found, (best_dist if found else 999.0)


def _extract_curvature(sm) -> float:
  """Estimate road curvature ahead (~40-80 m) from modelV2.position or yaw rate."""
  model_v2 = sm.data.get("modelV2")
  if model_v2 is not None and len(model_v2.position.x) >= 15 and len(model_v2.position.y) >= 15:
    # Look ~3-4 s ahead (around index 12..16 of 33-point plan)
    x = float(model_v2.position.x[14])
    y = float(model_v2.position.y[14])
    if x > 15.0:
      # In openpilot device frame, +x forward, +y right -> left curve has y < 0; return +left curvature
      return float(np.clip(-2.0 * y / (x * x), -0.02, 0.02))
  return 0.0


def _extract_urban_map_flag(sm) -> bool:
  map_data = sm.data.get("liveMapDataSP")
  if map_data is None:
    return False
  try:
    if map_data.speedLimitValid and 0.0 < map_data.speedLimit < URBAN_SPEED_LIMIT_MS:
      return True
  except Exception:
    pass
  return False


def main() -> None:
  from msgq.visionipc import VisionIpcClient
  import openpilot.cereal.messaging as messaging
  from openpilot.cereal.visionipc import VisionStreamType
  from openpilot.common.hardware import COMMA_HARDWARE
  from openpilot.common.realtime import set_core_affinity
  from openpilot.common.swaglog import cloudlog
  from openpilot.common.transformations.camera import DEVICE_CAMERAS

  if COMMA_HARDWARE:
    try:
      set_core_affinity([0, 1, 2, 3])
    except Exception:
      cloudlog.exception("hbad: failed to set core affinity")
    try:
      # Higher priority than nice +10 4K Atlas encoding on Silver cores so 0.6s IPC never starves
      os.nice(5)
    except OSError:
      pass

  controller = HbaController(mode=_read_mode())
  detector: HbaVisionDetector | None = None

  sm = messaging.SubMaster(
    [
      "carState",
      "radarState",
      "modelV2",
      "extrinsicsCalibration",
      "narrowRoadCameraState",
      "liveMapDataSP",
    ],
    ignore_alive=["liveMapDataSP"],
    ignore_avg_freq=["liveMapDataSP"],
    ignore_valid=["liveMapDataSP"],
  )

  vipc = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  vipc_wide = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True)
  last_run_t = 0.0
  last_mode_check_t = 0.0
  prev_log_state: tuple[int, int, int] | None = None

  cloudlog.warning("hbad: started (Smart High Beam Assist)")

  try:
    while True:
      sm.update(50)
      now = time.monotonic()

      if now - last_mode_check_t >= 2.0:
        controller.mode = _read_mode()
        last_mode_check_t = now

      if now - last_run_t < MIN_PERIOD_S:
        time.sleep(0.01)
        continue
      last_run_t = now

      if not vipc.is_connected() or not vipc_wide.is_connected():
        avail = VisionIpcClient.available_streams("camerad", block=False)
        if not vipc.is_connected() and VisionStreamType.VISION_STREAM_NARROW_ROAD in avail:
          if vipc.connect(False):
            cloudlog.warning("hbad: connected to camerad VISION_STREAM_NARROW_ROAD")
        if not vipc_wide.is_connected() and VisionStreamType.VISION_STREAM_WIDE_ROAD in avail:
          if vipc_wide.connect(False):
            cloudlog.warning("hbad: connected to camerad VISION_STREAM_WIDE_ROAD")

      # Drain VisionIpc only on the 10 Hz processing tick so frames are never discarded between ticks
      buf = None
      if vipc.is_connected():
        while True:
          b = vipc.recv(timeout_ms=0)
          if b is None:
            break
          buf = b
        if buf is None:
          buf = vipc.recv(timeout_ms=15)

      wide_buf = None
      if vipc_wide.is_connected():
        while True:
          wb = vipc_wide.recv(timeout_ms=0)
          if wb is None:
            break
          wide_buf = wb

      car_hba = read_hba_car_state(now=now)
      if car_hba is None:
        # card hasn't written car state yet -> stay passthrough
        write_hba_cmd(CMD_PASSTHROUGH, int(controller.mode), int(HbaReason.PASSTHROUGH), 0.0, mono_time=now)
        continue

      # Initialize camera geometry once sensor is known
      cam_state = sm.data.get("narrowRoadCameraState")
      if detector is None:
        sensor_name = str(cam_state.sensor) if cam_state is not None else "os04c10"
        dev_cam = DEVICE_CAMERAS.get(("mici", sensor_name), DEVICE_CAMERAS[("mici", "os04c10")])
        nr = dev_cam.narrow_road
        wr = dev_cam.wide_road
        detector = HbaVisionDetector(
          focal_norm_x=nr.focal_length / float(nr.width),
          focal_norm_y=nr.focal_length / float(nr.height),
          wide_focal_norm_x=wr.focal_length / float(wr.width),
          wide_focal_norm_y=wr.focal_length / float(wr.height),
        )

      # Only spend CPU on vision when Auto HBA stalk & low beams are actually active!
      vis_result = None
      exp_pct = float(cam_state.exposureValPercent) if cam_state is not None else None
      if car_hba.hba_control_mode and car_hba.headlamp_low and not car_hba.headlamp_high_sw and buf is not None:
        calib = sm.data.get("extrinsicsCalibration")
        pitch = float(calib.rpyCalib[1]) if (calib is not None and len(calib.rpyCalib) == 3) else 0.0
        yaw = float(calib.rpyCalib[2]) if (calib is not None and len(calib.rpyCalib) == 3) else 0.0
        hcg = bool(cam_state.highConversionGain) if cam_state is not None else None
        curvature = _extract_curvature(sm)
        y_h, u_h, v_h = _extract_half_res_yuv(buf)
        vis_result = detector.analyze_yuv(
          y_h,
          u_h,
          v_h,
          pitch_rad=pitch,
          yaw_rad=yaw,
          road_curvature=curvature,
          exposure_pct=exp_pct,
          high_conversion_gain=hcg,
          high_beam_currently_on=car_hba.headlamp_high,
        )
        if wide_buf is not None and not vis_result.urban_lit:
          wy_h, wu_h, wv_h = _extract_half_res_yuv(wide_buf)
          w_on, w_tail = detector.analyze_wide_yuv(
            wy_h,
            wu_h,
            wv_h,
            pitch_rad=pitch,
            yaw_rad=yaw,
            narrow_barrel_zone=(vis_result.barrel_count >= 2),
          )
          vis_result = HbaVisionDetector.fuse_wide(vis_result, w_on, w_tail)
      elif not car_hba.hba_control_mode and detector is not None:
        detector.reset()

      cs = sm.data.get("carState")
      v_ego = float(cs.vEgo) if cs is not None else 0.0
      steer_deg = float(cs.steeringAngleDeg) if cs is not None else 0.0
      bsm_active = bool(getattr(cs, "leftBlindspot", False) or getattr(cs, "rightBlindspot", False)) if cs is not None else False
      lead_present, lead_dist = _extract_lead(sm, v_ego=v_ego)
      urban_map = _extract_urban_map_flag(sm)

      out = controller.update(HbaInputs(
        mono_time=now,
        v_ego=v_ego,
        steering_angle_deg=steer_deg,
        hba_control_mode=car_hba.hba_control_mode,
        headlamp_low=car_hba.headlamp_low,
        headlamp_high=car_hba.headlamp_high,
        headlamp_high_sw=car_hba.headlamp_high_sw,
        stock_hba_state=car_hba.stock_hba_state,
        lead_present=lead_present,
        lead_dist_m=lead_dist,
        vision=vis_result,
        urban_map_suppress=urban_map,
        blindspot_active=bsm_active,
      ))

      write_hba_cmd(
        desired_state=out.desired_state,
        mode=int(controller.mode),
        reason_code=int(out.reason),
        confidence=out.confidence,
        mono_time=now,
      )

      log_key = (out.desired_state, int(out.reason), car_hba.stock_hba_state)
      if log_key != prev_log_state and car_hba.hba_control_mode:
        prev_log_state = log_key
        exp_str = f" exp={exp_pct:.1f}%" if exp_pct is not None else ""
        vis_str = (
          f"oncoming={vis_result.oncoming_vehicle} tail={vis_result.taillight_vehicle} "
          f"w_on={vis_result.wide_oncoming} w_tail={vis_result.wide_taillight} "
          f"amb={vis_result.ambiguous_corridor_light} urban={vis_result.urban_lit} "
          f"dark={vis_result.is_dark_road} oh={vis_result.overhead_light_count} "
          f"noncar={vis_result.noncar_light_count} dist={vis_result.strong_distractor_count} "
          f"bsm={int(bsm_active)} luma={vis_result.ambient_luma:.1f} mean={vis_result.mean_scene_luma:.1f}{exp_str}"
          if vis_result is not None else "vision=off"
        )
        cloudlog.info(
          f"hbad: cmd={out.desired_state} reason={out.reason.name} stock={car_hba.stock_hba_state} "
          f"high={int(car_hba.headlamp_high)} v={v_ego*2.237:.1f}mph lead={lead_dist:.0f}m {vis_str}"
        )
  finally:
    write_hba_cmd(CMD_PASSTHROUGH, int(HbaMode.OFF), int(HbaReason.PASSTHROUGH), 0.0)


if __name__ == "__main__":
  main()
