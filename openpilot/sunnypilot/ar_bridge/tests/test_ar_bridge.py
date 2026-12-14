"""Unit and live async integration tests for Comma AR Link v1 (openpilot.sunnypilot.ar_bridge).

Uses Python stdlib unittest exclusively (zero pytest dependency) so the suite runs
identically on Windows development hosts and Comma Four hardware.
"""
from __future__ import annotations

import ast
import asyncio
import base64
import json
import math
import os
import socket
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openpilot.sunnypilot.ar_bridge.ar_streamd import (
  TELEMETRY_SERVICES,
  VIDEO_SERVICES,
  ArStreamDaemon,
)
from openpilot.sunnypilot.ar_bridge.protocol import (
  BINARY_MAGIC,
  BINARY_VERSION,
  CAMERAS,
  CODEC_H264,
  CODEC_HEVC,
  DISCOVERY_PROBE_TOKEN,
  FRAME_FLAG_KEYFRAME,
  PROTO_VERSION,
  V4L2_BUF_FLAG_KEYFRAME,
  VIDEO_HEADER_FMT,
  VIDEO_HEADER_SIZE,
  GopCache,
  build_discovery_beacon,
  build_telemetry,
  build_video_packet_from_encode_data,
  compute_calib_transform,
  extract_telemetry_base,
  pack_video_frame,
  read_hyundai_adas_ext,
  read_mando_radar_ext,
  unpack_video_frame,
)
from openpilot.sunnypilot.ar_bridge.ws_server import (
  CLIENT_QUEUE_MAXSIZE,
  WS_OP_BINARY,
  WS_OP_CLOSE,
  WS_OP_CONTINUATION,
  WS_OP_PING,
  WS_OP_PONG,
  WS_OP_TEXT,
  ArBridgeServer,
  compute_ws_accept,
  encode_ws_frame,
  read_ws_frame,
)


class _StrictSubMaster:
  """Mock SubMaster implementing __getitem__ WITHOUT __contains__ (matching real cereal SubMaster)."""

  def __init__(self, data: dict[str, Any] | None = None) -> None:
    self.data: dict[str, Any] = dict(data or {})
    self.updated: dict[str, bool] = {}
    self.seen: dict[str, bool] = {k: True for k in self.data}
    self.recv_time: dict[str, float] = {k: 100.0 for k in self.data}
    self.logMonoTime: dict[str, int] = {}

  def __getitem__(self, key: str) -> Any:
    if isinstance(key, int):
      # Guard against accidental `'key' in sm` falling back to sequence iteration
      raise AssertionError("Forbidden `'key' in sm` detected on SubMaster; use `sm.data.get(...)`!")
    return self.data[key]

  def update(self, timeout: int = 0) -> None:
    _ = timeout


def _make_xyzt(xs: list[float], ys: list[float], zs: list[float]) -> SimpleNamespace:
  return SimpleNamespace(x=xs, y=ys, z=zs)


def _make_full_mock_sm(
  *,
  started: bool = True,
  cam_height: float = 1.28,
  rpy: list[float] | None = None,
  wide_euler: list[float] | None = None,
  lat_mode: str = "pidState",
  lat_active: bool = True,
  radar_present: bool = True,
  gps_sp: Any = None,
  gps_ext: Any = None,
  gps_qcom: Any = None,
) -> _StrictSubMaster:
  n = 33
  xs = [float(i * 3) for i in range(n)]
  pos = _make_xyzt(xs, [0.05 * i for i in range(n)], [0.01 * i for i in range(n)])
  lanes = [
    _make_xyzt(xs, [-5.4] * n, [1.22] * n),
    _make_xyzt(xs, [-1.8] * n, [1.22] * n),
    _make_xyzt(xs, [1.8] * n, [1.22] * n),
    _make_xyzt(xs, [5.4] * n, [1.22] * n),
  ]
  edges = [
    _make_xyzt(xs, [-3.6] * n, [1.22] * n),
    _make_xyzt(xs, [3.6] * n, [1.22] * n),
  ]
  leads_v3 = [
    SimpleNamespace(prob=0.88, x=[35.5], y=[-0.4], v=[20.0]),
  ]
  model_v2 = SimpleNamespace(
    frameId=42150,
    timestampEof=123456789000,
    position=pos,
    laneLines=lanes,
    laneLineProbs=[0.2, 0.92, 0.87, 0.15],
    roadEdges=edges,
    leadsV3=leads_v3,
  )
  calib = SimpleNamespace(
    rpyCalib=[0.01, -0.03, 0.02] if rpy is None else rpy,
    wideFromDeviceEuler=[-0.005, 0.008, -0.012] if wide_euler is None else wide_euler,
    height=[cam_height],
  )
  radar_state = SimpleNamespace(
    leadOne=SimpleNamespace(present=radar_present, dRel=42.5, yRel=-0.3, vRel=-1.2, modelProb=0.98, radar=True),
    leadTwo=SimpleNamespace(present=False, dRel=0.0, yRel=0.0, vRel=0.0, modelProb=0.0, radar=False),
  )
  car_state = SimpleNamespace(
    vEgo=22.4,
    steeringAngleDeg=-2.1,
    leftBlinker=False,
    rightBlinker=True,
    gearShifter="drive",
    leftBlindspot=False,
    rightBlindspot=False,
  )
  lcs_kwargs: dict[str, Any] = {
    "which": lambda: lat_mode,
    lat_mode: SimpleNamespace(active=lat_active),
  }
  controls_state = SimpleNamespace(lateralControlState=SimpleNamespace(**lcs_kwargs))
  selfdrive_state = SimpleNamespace(enabled=True)
  selfdrive_state_sp = SimpleNamespace(mads=SimpleNamespace(enabled=False))
  device_state = SimpleNamespace(started=started, deviceType="mici")
  cam_state = SimpleNamespace(sensor="os04c10")
  car_params = SimpleNamespace(carFingerprint="HYUNDAI_PALISADE_2022")

  data: dict[str, Any] = {
    "modelV2": model_v2,
    "extrinsicsCalibration": calib,
    "radarState": radar_state,
    "carState": car_state,
    "controlsState": controls_state,
    "selfdriveState": selfdrive_state,
    "selfdriveStateSP": selfdrive_state_sp,
    "deviceState": device_state,
    "narrowRoadCameraState": cam_state,
    "carParams": car_params,
  }
  if gps_ext is not None:
    data["gpsLocationExternal"] = gps_ext
  else:
    data["gpsLocationExternal"] = SimpleNamespace(
      hasFix=True, latitude=38.12, longitude=-85.65, bearingDeg=142.3, altitude=182.0
    )
  if gps_qcom is not None:
    data["gpsLocation"] = gps_qcom
  if gps_sp is not None:
    data["gpsLocationSP"] = gps_sp

  sm = _StrictSubMaster(data)
  sm.updated["modelV2"] = True
  return sm


def _encode_client_ws_frame(opcode: int, payload: bytes, mask_key: bytes = b"\x37\xfa\x21\x3d", fin: bool = True) -> bytes:
  """Encode a masked client-to-server RFC-6455 frame for testing."""
  n = len(payload)
  b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
  if n < 126:
    hdr = bytes((b0, 0x80 | n))
  elif n <= 0xFFFF:
    hdr = struct.pack("!BBH", b0, 0x80 | 126, n)
  else:
    hdr = struct.pack("!BBQ", b0, 0x80 | 127, n)
  masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
  return hdr + mask_key + masked


class TestProtocolAndGopCache(unittest.TestCase):
  def test_video_header_size_and_pack_unpack(self) -> None:
    self.assertEqual(VIDEO_HEADER_SIZE, 28)
    self.assertEqual(struct.calcsize(VIDEO_HEADER_FMT), 28)

    for cam, expected_id, expected_codec, expected_w, expected_h in (
      ("wide", 0, CODEC_HEVC, 1344, 760),
      ("narrow", 1, CODEC_HEVC, 1344, 760),
      ("qcam", 2, CODEC_H264, 526, 330),
    ):
      payload = b"\x00\x00\x00\x01\x40\x01test-" + cam.encode()
      pkt = pack_video_frame(
        cam=cam,
        payload=payload,
        frame_id=1001 + expected_id,
        timestamp_eof_ns=987654321000 + expected_id,
        is_keyframe=True,
      )
      self.assertEqual(len(pkt), 28 + len(payload))

      raw_fields = struct.unpack_from("<4sBBBBHHIQI", pkt, 0)
      self.assertEqual(raw_fields[0], BINARY_MAGIC)
      self.assertEqual(raw_fields[1], BINARY_VERSION)
      self.assertEqual(raw_fields[2], expected_id)
      self.assertEqual(raw_fields[3], expected_codec)
      self.assertEqual(raw_fields[4], FRAME_FLAG_KEYFRAME)
      self.assertEqual(raw_fields[5], expected_w)
      self.assertEqual(raw_fields[6], expected_h)
      self.assertEqual(raw_fields[7], 1001 + expected_id)
      self.assertEqual(raw_fields[8], 987654321000 + expected_id)
      self.assertEqual(raw_fields[9], len(payload))

      hdr, unpacked_payload = unpack_video_frame(pkt)
      self.assertTrue(hdr.is_keyframe)
      self.assertEqual(unpacked_payload, payload)

  def test_build_video_packet_keyframe_concatenation(self) -> None:
    vps_sps_pps = b"\x00\x00\x00\x01\x40\x01\x0c\x01"
    idr_slice = b"\x00\x00\x00\x01\x26\x01\xaf\x88"
    p_slice = b"\x00\x00\x00\x01\x02\x01\x99\x11"

    # Case 1: V4L2 keyframe flag + header -> concatenate header + data
    enc_kf = SimpleNamespace(
      idx=SimpleNamespace(frameId=55, timestampEof=55000000000, flags=V4L2_BUF_FLAG_KEYFRAME, type="fullHEVC"),
      header=vps_sps_pps,
      data=idr_slice,
      width=1344,
      height=760,
    )
    built = build_video_packet_from_encode_data("wide", enc_kf)
    assert built is not None
    pkt, is_kf = built
    self.assertTrue(is_kf)
    hdr, payload = unpack_video_frame(pkt)
    self.assertEqual(hdr.flags, FRAME_FLAG_KEYFRAME)
    self.assertEqual(payload, vps_sps_pps + idr_slice)

    # Case 2: flags=0 but header non-empty -> still treated as keyframe!
    enc_hdr_only = SimpleNamespace(
      idx=SimpleNamespace(frameId=56, timestampEof=56000000000, flags=0, type="fullHEVC"),
      header=vps_sps_pps,
      data=idr_slice,
      width=1344,
      height=760,
    )
    built2 = build_video_packet_from_encode_data("narrow", enc_hdr_only)
    assert built2 is not None
    pkt2, is_kf2 = built2
    self.assertTrue(is_kf2)
    hdr2, payload2 = unpack_video_frame(pkt2)
    self.assertTrue(hdr2.is_keyframe)
    self.assertEqual(payload2, vps_sps_pps + idr_slice)

    # Case 3: P-frame -> data only, flags=0
    enc_p = SimpleNamespace(
      idx=SimpleNamespace(frameId=57, timestampEof=57000000000, flags=0, type="qcameraH264"),
      header=b"",
      data=p_slice,
      width=526,
      height=330,
    )
    built3 = build_video_packet_from_encode_data("qcam", enc_p)
    assert built3 is not None
    pkt3, is_kf3 = built3
    self.assertFalse(is_kf3)
    hdr3, payload3 = unpack_video_frame(pkt3)
    self.assertEqual(hdr3.codec, CODEC_H264)
    self.assertEqual(hdr3.flags, 0)
    self.assertEqual(payload3, p_slice)

  def test_gop_cache_lifecycle_and_cap(self) -> None:
    cache = GopCache(max_frames=35)
    self.assertFalse(cache.has_keyframe)
    self.assertEqual(cache.get_gop(), [])

    # Orphan P-frames before first IDR must not be cached
    cache.push(b"orphan1", is_keyframe=False)
    cache.push(b"orphan2", is_keyframe=False)
    self.assertFalse(cache.has_keyframe)
    self.assertEqual(cache.get_gop(), [])
    self.assertEqual(cache.stats(), {"frames": 2, "hasKeyframe": False})

    # IDR initializes cache; subsequent P-frames cap cleanly at 35 without losing IDR
    cache.push(b"idr_1", is_keyframe=True)
    for i in range(45):
      cache.push(f"p_{i}".encode(), is_keyframe=False)
    gop = cache.get_gop()
    self.assertEqual(len(gop), 35)
    self.assertEqual(gop[0], b"idr_1")
    self.assertEqual(gop[-1], b"p_33")
    self.assertEqual(cache.stats(), {"frames": 48, "hasKeyframe": True})

    # New IDR resets GOP cleanly
    cache.push(b"idr_2", is_keyframe=True)
    cache.push(b"p2_0", is_keyframe=False)
    self.assertEqual(cache.get_gop(), [b"idr_2", b"p2_0"])

    # Clear resets GOP and hasKeyframe
    cache.clear()
    self.assertFalse(cache.has_keyframe)
    self.assertEqual(cache.get_gop(), [])


class TestCalibrationAndTelemetry(unittest.TestCase):
  def test_calib_transform_matches_openpilot_camera_math(self) -> None:
    import numpy as np
    from openpilot.common.transformations.camera import DEVICE_CAMERAS, view_frame_from_device_frame
    from openpilot.common.transformations.orientation import rot_from_euler

    rpy = [0.015, -0.042, 0.028]
    wfd = [-0.008, 0.011, -0.019]
    mici = DEVICE_CAMERAS[("mici", "os04c10")]

    # narrow: K_narrow @ view_frame_from_device_frame @ rot_from_euler(rpy)
    expected_narrow = mici.narrow_road.intrinsics @ view_frame_from_device_frame @ rot_from_euler(rpy)
    got_narrow = np.array(compute_calib_transform("narrow", rpy, wfd)).reshape(3, 3)
    self.assertTrue(np.allclose(got_narrow, expected_narrow, atol=1e-11))

    # wide: K_wide @ view_frame_from_device_frame @ rot_from_euler(wfd) @ rot_from_euler(rpy)
    expected_wide = mici.wide_road.intrinsics @ view_frame_from_device_frame @ rot_from_euler(wfd) @ rot_from_euler(rpy)
    got_wide = np.array(compute_calib_transform("wide", rpy, wfd)).reshape(3, 3)
    self.assertTrue(np.allclose(got_wide, expected_wide, atol=1e-11))

    # qcam: K_qcam @ view_frame_from_device_frame @ rot_from_euler(rpy)
    k_qcam = np.array([
      [1141.5 * 526.0 / 1344.0, 0.0, 263.0],
      [0.0, 1141.5 * 330.0 / 760.0, 165.0],
      [0.0, 0.0, 1.0],
    ])
    expected_qcam = k_qcam @ view_frame_from_device_frame @ rot_from_euler(rpy)
    got_qcam = np.array(compute_calib_transform("qcam", rpy, wfd)).reshape(3, 3)
    self.assertTrue(np.allclose(got_qcam, expected_qcam, atol=1e-11))

    # Sanity check: road point 20 m ahead on flat road (z=+1.22 down) projects below horizon
    road_pt = np.array([20.0, 0.0, 1.22])
    for cam, cx, cy in (("wide", 672.0, 380.0), ("narrow", 672.0, 380.0), ("qcam", 263.0, 165.0)):
      m = np.array(compute_calib_transform(cam, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])).reshape(3, 3)
      p = m @ road_pt
      u, v = p[0] / p[2], p[1] / p[2]
      self.assertAlmostEqual(u, cx, places=5)
      self.assertGreater(v, cy)

    # NaN sanitization
    m_nan = compute_calib_transform("wide", [math.nan, 0.0, 0.0], [math.inf, 0.0, 0.0])
    self.assertEqual(len(m_nan), 9)
    self.assertTrue(all(math.isfinite(x) for x in m_nan))

  def test_telemetry_extraction_strict_submaster(self) -> None:
    sm = _make_full_mock_sm(cam_height=1.28, lat_mode="torqueState", lat_active=True)
    telem = build_telemetry(sm, cam="wide", hba_status=(True, True, "OVERRIDE_FALSE_DIP"), adas_ext=None)

    expected_keys = {
      "type", "tsNs", "frameId", "cam", "camWidth", "camHeight", "focalPx", "isFisheye",
      "calibTransform", "rpyCalib", "wideFromDeviceEuler", "camHeightM", "vEgoMps",
      "steerDeg", "leftBlinker", "rightBlinker", "gear", "leftBlindspot", "rightBlindspot",
      "engaged", "latActive", "latMode",
      "hbaActive", "hbaHigh", "hbaReason", "started", "gpsValid", "gpsLat", "gpsLon",
      "gpsBearingDeg", "gpsAltM", "path", "lanes", "edges", "leads",
      "radarAvailable", "radarErrors", "radarTracks", "accelMps2",
      "bsm", "parking", "mfc",
    }
    self.assertEqual(set(telem.keys()), expected_keys)
    self.assertEqual(telem["type"], "telemetry")
    self.assertEqual(telem["tsNs"], 123456789000)
    self.assertEqual(telem["frameId"], 42150)
    self.assertEqual(telem["cam"], "wide")
    self.assertEqual(telem["camWidth"], 1344)
    self.assertEqual(telem["camHeight"], 760)
    self.assertAlmostEqual(telem["focalPx"], 425.25, places=3)
    self.assertTrue(telem["isFisheye"])
    self.assertEqual(len(telem["calibTransform"]), 9)
    self.assertAlmostEqual(telem["camHeightM"], 1.28, places=4)
    self.assertAlmostEqual(telem["vEgoMps"], 22.4, places=2)
    self.assertAlmostEqual(telem["steerDeg"], -2.1, places=2)
    self.assertFalse(telem["leftBlinker"])
    self.assertTrue(telem["rightBlinker"])
    self.assertEqual(telem["gear"], "drive")
    self.assertFalse(telem["leftBlindspot"])
    self.assertFalse(telem["rightBlindspot"])
    self.assertIsNone(telem["bsm"])
    self.assertIsNone(telem["parking"])
    self.assertIsNone(telem["mfc"])
    self.assertTrue(telem["engaged"])
    self.assertTrue(telem["latActive"])
    self.assertEqual(telem["latMode"], "torqueState")
    self.assertTrue(telem["hbaActive"])
    self.assertTrue(telem["hbaHigh"])
    self.assertEqual(telem["hbaReason"], "OVERRIDE_FALSE_DIP")
    self.assertTrue(telem["started"])
    self.assertTrue(telem["gpsValid"])
    self.assertAlmostEqual(telem["gpsLat"], 38.12, places=5)
    self.assertAlmostEqual(telem["gpsLon"], -85.65, places=5)
    self.assertAlmostEqual(telem["gpsBearingDeg"], 142.3, places=2)
    self.assertAlmostEqual(telem["gpsAltM"], 182.0, places=2)

    # Path subsampled every 2nd of 33 -> 17 points, with z += camHeightM
    self.assertEqual(len(telem["path"]), 17)
    self.assertAlmostEqual(telem["path"][0][2], 1.28, places=3)
    self.assertAlmostEqual(telem["path"][1][0], 6.0, places=3)

    # Lanes: laneLines[1] and laneLines[2] with probs and road-surface z
    self.assertEqual(len(telem["lanes"]), 2)
    self.assertAlmostEqual(telem["lanes"][0]["prob"], 0.92, places=3)
    self.assertAlmostEqual(telem["lanes"][1]["prob"], 0.87, places=3)
    self.assertEqual(len(telem["lanes"][0]["pts"]), 17)
    self.assertAlmostEqual(telem["lanes"][0]["pts"][0][1], -1.8, places=3)
    self.assertAlmostEqual(telem["lanes"][0]["pts"][0][2], 1.22, places=3)

    # Road edges: roadEdges[0] and roadEdges[1]
    self.assertEqual(len(telem["edges"]), 2)
    self.assertEqual(len(telem["edges"][0]), 17)
    self.assertAlmostEqual(telem["edges"][0][0][1], -3.6, places=3)
    self.assertAlmostEqual(telem["edges"][1][0][1], 3.6, places=3)

    # Leads from radarState
    self.assertEqual(len(telem["leads"]), 1)
    self.assertEqual(telem["leads"][0], {"dRel": 42.5, "yRel": -0.3, "vRel": -1.2, "prob": 0.98, "radar": True})
    self.assertTrue(telem["radarAvailable"])
    self.assertEqual(telem["radarErrors"], [])
    self.assertEqual(telem["radarTracks"], [])
    self.assertEqual(telem["accelMps2"], [])

  def test_native_radar_tracks_shim_sorting_lead_matching_and_gating(self) -> None:
    self.assertIn("radarTracks", TELEMETRY_SERVICES)

    sm = _make_full_mock_sm()
    sm.data["carParams"] = SimpleNamespace(carFingerprint="KIA_STINGER", radarUnavailable=False)
    sm.data["radarState"] = SimpleNamespace(
      radarErrors=SimpleNamespace(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False),
      leadOne=SimpleNamespace(present=True, dRel=42.5, yRel=-0.3, vRel=-1.2, modelProb=0.98, radar=True, radarTrackId=101),
      leadTwo=SimpleNamespace(present=True, dRel=78.0, yRel=0.2, vRel=-0.5, modelProb=0.82, radar=True, radarTrackId=202),
    )
    sm.data["radarTracks"] = SimpleNamespace(
      errors=SimpleNamespace(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False),
      points=[
        # Out of order + adjacent lane + leadOne + leadTwo + invalid/out-of-bounds noise
        SimpleNamespace(trackId=202, dRel=78.04, yRel=0.22, vRel=-0.51, aRel=-0.12, yvRel=0.05),
        SimpleNamespace(trackId=303, dRel=18.25, yRel=3.45, vRel=2.60, aRel=0.30, yvRel=-0.42),
        SimpleNamespace(trackId=101, dRel=42.51, yRel=-0.31, vRel=-1.20),  # aRel/yvRel absent -> 0.0
        SimpleNamespace(trackId=900, dRel=0.10, yRel=0.0, vRel=0.0),      # too close (< 0.5 m) -> filtered
        SimpleNamespace(trackId=901, dRel=250.0, yRel=0.0, vRel=0.0),     # too far (> 200 m) -> filtered
        SimpleNamespace(trackId=902, dRel=30.0, yRel=45.0, vRel=0.0),     # |yRel| > 40 m -> filtered
        SimpleNamespace(trackId=903, dRel=math.nan, yRel=0.0, vRel=0.0),  # NaN -> filtered
        SimpleNamespace(trackId=904, dRel=35.0, yRel=0.0, vRel=120.0),    # |vRel| > 100 m/s -> filtered
      ],
    )
    sm.seen["radarTracks"] = True
    sm.valid = {"radarTracks": True}

    telem = build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"), radar_ext={})
    self.assertTrue(telem["radarAvailable"])
    self.assertEqual(telem["radarErrors"], [])
    tracks = telem["radarTracks"]
    self.assertEqual([t["trackId"] for t in tracks], [303, 101, 202])
    self.assertEqual(tracks[0], {
      "trackId": 303,
      "dRel": 18.25,
      "yRel": 3.45,
      "vRel": 2.6,
      "vLead": 25.0,
      "aRel": 0.3,
      "yvRel": -0.42,
      "leadIndex": -1,
      "rcs": None,
      "state": 0,
      "state2": 0,
    })
    self.assertEqual(tracks[1], {
      "trackId": 101,
      "dRel": 42.51,
      "yRel": -0.31,
      "vRel": -1.2,
      "vLead": 21.2,
      "aRel": 0.0,
      "yvRel": 0.0,
      "leadIndex": 0,
      "rcs": None,
      "state": 0,
      "state2": 0,
    })
    self.assertEqual(tracks[2]["leadIndex"], 1)

    # Mando extended metadata via /dev/shm MRDE v1 binary IPC enriches rcs, state, state2, and aRel fallback
    with tempfile.TemporaryDirectory() as tmp:
      ext_path = os.path.join(tmp, "mando_radar_ext")
      try:
        from opendbc.car.hyundai.radar_ext_ipc import write_mando_radar_ext
        write_mando_radar_ext(
          [
            (101, 14, 3, 3, 2, -1.36),
            (202, -4, 4, 0, 9, -0.50),
          ],
          path=ext_path,
          mono_time=500.0,
        )
      except ModuleNotFoundError:
        payload = bytearray(struct.pack("<4sBdB", b"MRDE", 1, 500.0, 2))
        payload += struct.pack("<QbBBBf", 101, 14, 3, 3, 2, -1.36)
        payload += struct.pack("<QbBBBf", 202, -4, 4, 0, 9, -0.50)
        with open(ext_path, "wb") as f:
          f.write(payload)

      parsed_ext = read_mando_radar_ext(now=500.1, path=ext_path)
      self.assertIsNotNone(parsed_ext)
      self.assertIsNone(read_mando_radar_ext(now=501.0, path=ext_path, max_age_s=0.6))

      telem_ext = build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"), radar_ext=parsed_ext)
      ext_by_id = {tr["trackId"]: tr for tr in telem_ext["radarTracks"]}
      # Track 101 had no pt.aRel -> falls back to Mando REL_ACCEL (-1.36)
      self.assertEqual(ext_by_id[101]["rcs"], 14)
      self.assertEqual(ext_by_id[101]["state"], 3)
      self.assertEqual(ext_by_id[101]["state2"], 3)
      self.assertAlmostEqual(ext_by_id[101]["aRel"], -1.36, places=2)
      # Track 202 already had pt.aRel=-0.12 -> preserves non-zero RadarPoint.aRel
      self.assertEqual(ext_by_id[202]["rcs"], -4)
      self.assertEqual(ext_by_id[202]["state"], 4)
      self.assertEqual(ext_by_id[202]["state2"], 0)
      self.assertAlmostEqual(ext_by_id[202]["aRel"], -0.12, places=2)
      # Track 303 not in ext snapshot -> rcs=None, state=0, state2=0
      self.assertIsNone(ext_by_id[303]["rcs"])
      self.assertEqual(ext_by_id[303]["state"], 0)
      self.assertEqual(ext_by_id[303]["state2"], 0)

    # Cap at 32 nearest tracks
    sm.data["radarTracks"] = SimpleNamespace(
      errors=SimpleNamespace(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False),
      points=[SimpleNamespace(trackId=i, dRel=float(5 + i), yRel=0.0, vRel=0.0) for i in range(40)],
    )
    telem_capped = build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"), radar_ext={})
    self.assertEqual(len(telem_capped["radarTracks"]), 32)
    self.assertEqual(telem_capped["radarTracks"][0]["trackId"], 0)
    self.assertEqual(telem_capped["radarTracks"][-1]["trackId"], 31)

    # Radar CAN error gates radarAvailable=False, surfaces radarErrors, and drops stale tracks
    sm.data["radarTracks"].errors = SimpleNamespace(
      canError=True, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False,
    )
    telem_err = build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"), radar_ext={})
    self.assertFalse(telem_err["radarAvailable"])
    self.assertEqual(telem_err["radarErrors"], ["canError"])
    self.assertEqual(telem_err["radarTracks"], [])

    # carParams.radarUnavailable=True suppresses tracks & marks unavailable
    sm.data["radarTracks"].errors = SimpleNamespace(
      canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False,
    )
    sm.data["carParams"] = SimpleNamespace(carFingerprint="KIA_STINGER", radarUnavailable=True)
    telem_unavail = build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"), radar_ext={})
    self.assertFalse(telem_unavail["radarAvailable"])
    self.assertEqual(telem_unavail["radarErrors"], [])
    self.assertEqual(telem_unavail["radarTracks"], [])

    # Health payload reflects native radar availability & track count
    sm.data["carParams"] = SimpleNamespace(carFingerprint="KIA_STINGER", radarUnavailable=False)
    base = extract_telemetry_base(sm, hba_status=(False, False, "NONE"), radar_ext={}, adas_ext=None)
    server = ArBridgeServer(host="127.0.0.1", ws_port=0, discovery_port=0, enable_discovery=False)
    server.on_telemetry_base(base)
    health = server.health_payload()
    self.assertEqual(health["radar"], {"available": True, "trackCount": 32, "errors": []})
    self.assertEqual(health["adas"], {"bsm": False, "parking": False, "mfc": False})

  def test_hyundai_adas_ext_bsm_parking_mfc_and_fallbacks(self) -> None:
    sm = _make_full_mock_sm()
    sm.data["carState"] = SimpleNamespace(
      vEgo=1.2,
      steeringAngleDeg=-15.0,
      leftBlinker=False,
      rightBlinker=False,
      gearShifter="reverse",
      leftBlindspot=False,
      rightBlindspot=True,
    )

    # 1. Absent/stale IPC -> synthesizes BSM fallback from carState.leftBlindspot/rightBlindspot; parking/mfc None
    telem_fb = build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"), radar_ext={}, adas_ext=None)
    self.assertEqual(telem_fb["gear"], "reverse")
    self.assertFalse(telem_fb["leftBlindspot"])
    self.assertTrue(telem_fb["rightBlindspot"])
    self.assertEqual(telem_fb["bsm"], {
      "available": True,
      "stat": 2,
      "indLeft": 0,
      "indRight": 1,
      "rctaStat": 0,
      "rctaLeft": 0,
      "rctaRight": 0,
      "rcwStat": 0,
      "rcwWarning": 0,
      "soundWarnStat": 0,
      "cornerWarnMask": 0,
      "cluSoundWarn": False,
    })
    self.assertIsNone(telem_fb["parking"])
    self.assertIsNone(telem_fb["mfc"])

    # 2. Full HAEX v1 binary wire interop (opendbc writer -> ar_bridge stdlib reader)
    with tempfile.TemporaryDirectory() as tmp:
      ext_path = os.path.join(tmp, "hyundai_adas_ext")
      full_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
      try:
        from opendbc.car.hyundai.adas_ext_ipc import HyundaiAdasExt, write_hyundai_adas_ext
        write_hyundai_adas_ext(
          HyundaiAdasExt(
            avail_mask=full_mask,
            bsm_stat=2, bsm_ind_left=0, bsm_ind_right=2,
            bsm_rcta_stat=1, bsm_rcta_left=1, bsm_rcta_right=2,
            bsm_rcw_stat=1, bsm_rcw_warning=1,
            bsm_sound_warn_stat=1, bsm_corner_warn_mask=0b1100, bsm_clu_sound_warn=1,
            pas_option=2, pas_system_on=1, pas_distance_mode=0,
            pas_fl=1, pas_fc=0, pas_fr=2, pas_rl=2, pas_rc=3, pas_rr=1,
            pas_front_sound=1, pas_rear_sound=3, pas_check_sound=0,
            avm_view=4, avm_ready=2,
            mfc_fcw_sys_state=2, mfc_fcw_warning=1, mfc_fcw_bas_req=1, mfc_fusion_state=1,
            mfc_ldws_left_warning=0, mfc_ldws_right_warning=2, mfc_sys_warning=4,
            mfc_hba_sys_state=1, mfc_hba_lamp=0,
            mfc_daw_status=2, mfc_tsr_status=1, mfc_tsr_speed_kph=80,
            fca_status=1, fca_warn=1, fca_cmd_act=0, fca_stop_req=0,
            fca_ttc_ms=950, fca_rel_vel_mps=-6.4,
          ),
          path=ext_path,
          mono_time=500.0,
        )
      except ModuleNotFoundError:
        fmt = "<4sBdB" + ("B" * 11) + ("B" * 14) + ("B" * 12) + "BBBBHf"
        payload = struct.pack(
          fmt,
          b"HAEX", 1, 500.0, full_mask,
          2, 0, 2, 1, 1, 2, 1, 1, 1, 0b1100, 1,
          2, 1, 0, 1, 0, 2, 2, 3, 1, 1, 3, 0, 4, 2,
          2, 1, 1, 1, 0, 2, 4, 1, 0, 2, 1, 80,
          1, 1, 0, 0, 950, -6.4,
        )
        with open(ext_path, "wb") as f:
          f.write(payload)

      parsed = read_hyundai_adas_ext(now=500.1, path=ext_path)
      self.assertIsNotNone(parsed)
      self.assertIsNone(read_hyundai_adas_ext(now=500.9, path=ext_path, max_age_s=0.6))

      telem = build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"), radar_ext={}, adas_ext=parsed)
      self.assertEqual(telem["bsm"], {
        "available": True,
        "stat": 2,
        "indLeft": 0,
        "indRight": 2,
        "rctaStat": 1,
        "rctaLeft": 1,
        "rctaRight": 2,
        "rcwStat": 1,
        "rcwWarning": 1,
        "soundWarnStat": 1,
        "cornerWarnMask": 0b1100,
        "cluSoundWarn": True,
      })
      self.assertEqual(telem["parking"], {
        "available": True,
        "option": 2,
        "systemOn": 1,
        "distanceMode": 0,
        "fl": 1, "fc": 0, "fr": 2,
        "rl": 2, "rc": 3, "rr": 1,
        "frontSound": 1, "rearSound": 3, "checkSound": 0,
        "avmActive": True,
        "avmView": 4,
      })
      self.assertEqual(telem["mfc"], {
        "available": True,
        "fcwSysState": 2,
        "fcwWarning": 1,
        "fcwBasReq": True,
        "fusionState": 1,
        "ldwsLeftWarning": 0,
        "ldwsRightWarning": 2,
        "sysWarning": 4,
        "hbaSysState": 1,
        "hbaLamp": False,
        "fcaStatus": 1,
        "fcaWarn": 1,
        "fcaCmdAct": False,
        "fcaStopReq": False,
        "fcaTtcMs": 950,
        "fcaRelVelMps": -6.4,
        "dawStatus": 2,
        "tsrStatus": 1,
        "tsrSpeedKph": 80,
        "objects": [],
      })

      # Idle AVM_View=1 -> avmActive=False, and absent FCA11 -> fcaTtcMs=2550 default
      cruise_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)
      fmt = "<4sBdB" + ("B" * 11) + ("B" * 14) + ("B" * 12) + "BBBBHf"
      with open(ext_path, "wb") as f:
        f.write(struct.pack(
          fmt,
          b"HAEX", 1, 501.0, cruise_mask,
          2, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0,
          2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2,
          0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
          0, 0, 0, 0, 0, 0.0,
        ))
      parsed_cruise = read_hyundai_adas_ext(now=501.1, path=ext_path)
      assert parsed_cruise is not None
      self.assertFalse(parsed_cruise["parking"]["avmActive"])
      self.assertEqual(parsed_cruise["parking"]["avmView"], 1)
      self.assertEqual(parsed_cruise["mfc"]["fcaTtcMs"], 2550)
      self.assertEqual(parsed_cruise["mfc"]["fcaStatus"], 0)

      # /health["adas"] reflects live BSM, parking, and MFC presence
      base = extract_telemetry_base(sm, hba_status=(False, False, "NONE"), radar_ext={}, adas_ext=parsed)
      server = ArBridgeServer(host="127.0.0.1", ws_port=0, discovery_port=0, enable_discovery=False)
      server.on_telemetry_base(base)
      self.assertEqual(server.health_payload()["adas"], {"bsm": True, "parking": True, "mfc": True})

  def test_accelerometer_imu_export_and_gating(self) -> None:
    self.assertIn("accelerometer", TELEMETRY_SERVICES)

    # Valid 3-axis IMU reading
    sm = _make_full_mock_sm()
    sm.data["accelerometer"] = SimpleNamespace(
      which=lambda: "acceleration",
      acceleration=SimpleNamespace(v=[0.1234, -0.3567, 9.7912]),
    )
    sm.seen["accelerometer"] = True
    sm.valid = {"accelerometer": True}
    telem = build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"))
    self.assertEqual(telem["accelMps2"], [0.123, -0.357, 9.791])

    # Invalid flag -> empty list
    sm.valid["accelerometer"] = False
    self.assertEqual(build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"))["accelMps2"], [])

    # Unseen (offroad) -> empty list
    sm.valid["accelerometer"] = True
    sm.seen["accelerometer"] = False
    self.assertEqual(build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"))["accelMps2"], [])

    # Uninitialized zero vector or NaN -> empty list
    sm.seen["accelerometer"] = True
    sm.data["accelerometer"] = SimpleNamespace(
      which=lambda: "acceleration",
      acceleration=SimpleNamespace(v=[0.0, 0.0, 0.0]),
    )
    self.assertEqual(build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"))["accelMps2"], [])
    sm.data["accelerometer"] = SimpleNamespace(
      which=lambda: "acceleration",
      acceleration=SimpleNamespace(v=[math.nan, 0.0, 9.81]),
    )
    self.assertEqual(build_telemetry(sm, cam="wide", hba_status=(False, False, "NONE"))["accelMps2"], [])

  def test_telemetry_vision_lead_fallback_mads_and_fused_gps(self) -> None:
    gps_sp = SimpleNamespace(hasFix=True, gpsOK=True, latitude=38.25, longitude=-85.75, bearingDeg=90.5)
    sm = _make_full_mock_sm(radar_present=False, gps_sp=gps_sp)
    sm.data["selfdriveState"] = SimpleNamespace(enabled=False)
    sm.data["selfdriveStateSP"] = SimpleNamespace(mads=SimpleNamespace(enabled=True))

    telem = build_telemetry(sm, cam="qcam", hba_status=(False, False, "STALK_INACTIVE"))
    self.assertTrue(telem["engaged"])
    self.assertEqual(telem["camWidth"], 526)
    self.assertEqual(telem["camHeight"], 330)
    self.assertFalse(telem["isFisheye"])
    # Vision lead fallback: yRel is left-positive (-leadsV3.y[0])
    self.assertEqual(len(telem["leads"]), 1)
    self.assertAlmostEqual(telem["leads"][0]["dRel"], 35.5, places=2)
    self.assertAlmostEqual(telem["leads"][0]["yRel"], 0.4, places=2)
    self.assertFalse(telem["leads"][0]["radar"])
    # Fused GPS lat/lon/bearing with altitude preserved from raw GPS
    self.assertTrue(telem["gpsValid"])
    self.assertAlmostEqual(telem["gpsLat"], 38.25, places=5)
    self.assertAlmostEqual(telem["gpsLon"], -85.75, places=5)
    self.assertAlmostEqual(telem["gpsBearingDeg"], 90.5, places=2)
    self.assertAlmostEqual(telem["gpsAltM"], 182.0, places=2)

  def test_offroad_unseen_submaster_defaults(self) -> None:
    sm = _StrictSubMaster({})
    sm.seen["controlsState"] = False
    telem = build_telemetry(sm, cam="wide", now_ns=555555, hba_status=(False, False, "OFF"))
    self.assertFalse(telem["started"])
    self.assertFalse(telem["engaged"])
    self.assertFalse(telem["latActive"])
    self.assertEqual(telem["latMode"], "none")
    self.assertFalse(telem["gpsValid"])
    self.assertEqual(telem["path"], [])
    self.assertEqual(telem["lanes"], [])
    self.assertEqual(telem["edges"], [])
    self.assertEqual(telem["leads"], [])
    self.assertEqual(telem["tsNs"], 555555)
    self.assertAlmostEqual(telem["camHeightM"], 1.22, places=3)

  def test_discovery_beacon_schema(self) -> None:
    beacon = build_discovery_beacon(
      dongle_id="abcd1234",
      device_type="mici",
      car_fingerprint="HYUNDAI_PALISADE",
      ws_port=8091,
      started=True,
    )
    self.assertEqual(
      beacon,
      {
        "proto": PROTO_VERSION,
        "dongleId": "abcd1234",
        "deviceType": "mici",
        "carFingerprint": "HYUNDAI_PALISADE",
        "wsPort": 8091,
        "cameras": ["wide", "narrow", "qcam"],
        "started": True,
      },
    )


class TestRfc6455Codec(unittest.IsolatedAsyncioTestCase):
  def test_ws_accept_rfc6455_vector(self) -> None:
    # Official RFC-6455 Section 1.3 vector
    self.assertEqual(
      compute_ws_accept("dGhlIHNhbXBsZSBub25jZQ=="),
      "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
    )

  async def test_encode_decode_sizes_and_masking(self) -> None:
    for size in (0, 12, 126, 2048, 70000):
      payload = bytes((i % 251 for i in range(size)))

      # Unmasked server frame
      raw = encode_ws_frame(WS_OP_BINARY, payload)
      reader = asyncio.StreamReader(limit=2 * 1024 * 1024)
      reader.feed_data(raw)
      reader.feed_eof()
      parsed = await read_ws_frame(reader, max_payload=2 * 1024 * 1024)
      self.assertIsNotNone(parsed)
      assert parsed is not None
      self.assertEqual(parsed, (True, WS_OP_BINARY, payload))

      # Masked client frame
      raw_masked = _encode_client_ws_frame(WS_OP_TEXT, payload)
      reader2 = asyncio.StreamReader(limit=2 * 1024 * 1024)
      reader2.feed_data(raw_masked)
      reader2.feed_eof()
      parsed2 = await read_ws_frame(reader2, max_payload=2 * 1024 * 1024)
      self.assertEqual(parsed2, (True, WS_OP_TEXT, payload))


class TestLiveServerAsync(unittest.IsolatedAsyncioTestCase):
  async def _open_ws(self, port: int, path: str = "/ar?cam=wide") -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    req = (
      f"GET {path} HTTP/1.1\r\n"
      f"Host: 127.0.0.1:{port}\r\n"
      "Upgrade: websocket\r\n"
      "Connection: Upgrade\r\n"
      f"Sec-WebSocket-Key: {key}\r\n"
      "Sec-WebSocket-Version: 13\r\n"
      "\r\n"
    ).encode("ascii")
    writer.write(req)
    await writer.drain()

    resp = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
    resp_text = resp.decode("ascii")
    self.assertIn("101 Switching Protocols", resp_text)
    self.assertIn(f"Sec-WebSocket-Accept: {compute_ws_accept(key)}", resp_text)
    return reader, writer

  async def _http_get(self, port: int, path: str) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
      writer.write(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode("ascii"))
      await writer.drain()
      raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
      body = await asyncio.wait_for(reader.read(), timeout=2.0)
      lines = raw_hdr.decode("latin-1").split("\r\n")
      status = int(lines[0].split()[1])
      hdrs: dict[str, str] = {}
      for line in lines[1:]:
        if ":" in line:
          k, v = line.split(":", 1)
          hdrs[k.strip().lower()] = v.strip()
      return status, hdrs, body
    finally:
      writer.close()

  async def test_http_health_and_error_routes(self) -> None:
    server = ArBridgeServer(host="127.0.0.1", ws_port=0, discovery_port=0, enable_discovery=False)
    server.started = True
    server.on_video_frame("wide", pack_video_frame("wide", b"idr", 1, 1000, True), True)
    await server.start()
    try:
      status, hdrs, body = await self._http_get(server.ws_port, "/health")
      self.assertEqual(status, 200)
      self.assertEqual(hdrs.get("content-type"), "application/json")
      data = json.loads(body.decode("utf-8"))
      self.assertTrue(data["ok"])
      self.assertEqual(data["proto"], PROTO_VERSION)
      self.assertTrue(data["started"])
      self.assertEqual(data["clients"], 0)
      self.assertEqual(data["cameras"]["wide"], {"frames": 1, "hasKeyframe": True})
      self.assertEqual(data["cameras"]["narrow"], {"frames": 0, "hasKeyframe": False})
      self.assertEqual(data["cameras"]["qcam"], {"frames": 0, "hasKeyframe": False})

      st404, _, _ = await self._http_get(server.ws_port, "/does-not-exist")
      self.assertEqual(st404, 404)

      st400, _, _ = await self._http_get(server.ws_port, "/ar")
      self.assertEqual(st400, 400)
    finally:
      await server.stop()

  async def test_ws_gop_burst_camera_switch_ping_and_close(self) -> None:
    server = ArBridgeServer(host="127.0.0.1", ws_port=0, discovery_port=0, enable_discovery=False)
    server.started = True

    # Populate GOP caches for wide and narrow (1 IDR + 3 P-frames each)
    for cam, base_id in (("wide", 100), ("narrow", 200)):
      for i in range(4):
        is_kf = (i == 0)
        pkt = pack_video_frame(cam, f"{cam}-frame-{i}".encode(), base_id + i, (base_id + i) * 1_000_000, is_kf)
        server.on_video_frame(cam, pkt, is_kf)

    await server.start()
    try:
      reader, writer = await self._open_ws(server.ws_port, "/ar?cam=wide")
      try:
        # Must immediately receive cached wide GOP starting with IDR keyframe
        burst_frames = []
        for _ in range(4):
          frm = await asyncio.wait_for(read_ws_frame(reader), timeout=2.0)
          self.assertIsNotNone(frm)
          assert frm is not None
          self.assertEqual(frm[1], WS_OP_BINARY)
          hdr, payload = unpack_video_frame(frm[2])
          burst_frames.append((hdr, payload))

        self.assertTrue(burst_frames[0][0].is_keyframe)
        self.assertEqual([h.frame_id for h, _ in burst_frames], [100, 101, 102, 103])
        self.assertEqual([h.cam_id for h, _ in burst_frames], [0, 0, 0, 0])

        # JSON ping -> pong
        writer.write(_encode_client_ws_frame(WS_OP_TEXT, json.dumps({"cmd": "ping", "t": 123456}).encode()))
        await writer.drain()
        pong_frm = await asyncio.wait_for(read_ws_frame(reader), timeout=2.0)
        assert pong_frm is not None
        self.assertEqual(pong_frm[1], WS_OP_TEXT)
        self.assertEqual(json.loads(pong_frm[2].decode()), {"type": "pong", "t": 123456})

        # Fragmented JSON ping -> reassembled cleanly and replies pong
        frag_msg = json.dumps({"cmd": "ping", "t": 777}).encode()
        writer.write(_encode_client_ws_frame(WS_OP_TEXT, frag_msg[:8], fin=False))
        writer.write(_encode_client_ws_frame(WS_OP_CONTINUATION, frag_msg[8:], fin=True))
        await writer.drain()
        pong_frag = await asyncio.wait_for(read_ws_frame(reader), timeout=2.0)
        assert pong_frag is not None
        self.assertEqual(json.loads(pong_frag[2].decode()), {"type": "pong", "t": 777})

        # Invalid set_camera returns error without breaking session
        writer.write(_encode_client_ws_frame(WS_OP_TEXT, json.dumps({"cmd": "set_camera", "cam": "bogus"}).encode()))
        await writer.drain()
        err_frm = await asyncio.wait_for(read_ws_frame(reader), timeout=2.0)
        assert err_frm is not None
        self.assertEqual(json.loads(err_frm[2].decode()), {"type": "error", "error": "invalid_camera", "cam": "bogus"})

        # WebSocket protocol Ping (0x09) -> Pong (0x0A)
        writer.write(_encode_client_ws_frame(WS_OP_PING, b"keepalive"))
        await writer.drain()
        ws_pong = await asyncio.wait_for(read_ws_frame(reader), timeout=2.0)
        self.assertEqual(ws_pong, (True, WS_OP_PONG, b"keepalive"))

        # Switch camera -> camera_switched JSON + immediate narrow GOP burst
        writer.write(_encode_client_ws_frame(WS_OP_TEXT, json.dumps({"cmd": "set_camera", "cam": "narrow"}).encode()))
        await writer.drain()

        switched_frm = await asyncio.wait_for(read_ws_frame(reader), timeout=2.0)
        assert switched_frm is not None
        self.assertEqual(switched_frm[1], WS_OP_TEXT)
        self.assertEqual(json.loads(switched_frm[2].decode()), {"type": "camera_switched", "cam": "narrow"})

        narrow_burst = []
        for _ in range(4):
          frm = await asyncio.wait_for(read_ws_frame(reader), timeout=2.0)
          assert frm is not None
          self.assertEqual(frm[1], WS_OP_BINARY)
          hdr, payload = unpack_video_frame(frm[2])
          narrow_burst.append((hdr, payload))
        self.assertTrue(narrow_burst[0][0].is_keyframe)
        self.assertEqual([h.frame_id for h, _ in narrow_burst], [200, 201, 202, 203])
        self.assertEqual([h.cam_id for h, _ in narrow_burst], [1, 1, 1, 1])

        # Live video filtering: wide frame must NOT reach this narrow client; narrow frame MUST
        server.on_video_frame("wide", pack_video_frame("wide", b"w-skip", 104, 104_000_000, False), False)
        server.on_video_frame("narrow", pack_video_frame("narrow", b"n-live", 204, 204_000_000, False), False)
        live_frm = await asyncio.wait_for(read_ws_frame(reader), timeout=2.0)
        assert live_frm is not None
        hdr, payload = unpack_video_frame(live_frm[2])
        self.assertEqual(hdr.cam_id, 1)
        self.assertEqual(hdr.frame_id, 204)
        self.assertEqual(payload, b"n-live")

        # Clean Close handshake
        writer.write(_encode_client_ws_frame(WS_OP_CLOSE, struct.pack("!H", 1000)))
        await writer.drain()
        close_frm = await asyncio.wait_for(read_ws_frame(reader), timeout=2.0)
        assert close_frm is not None
        self.assertEqual(close_frm[1], WS_OP_CLOSE)
      finally:
        writer.close()

      # Wait briefly for server cleanup and confirm clients==0
      for _ in range(20):
        if server.client_count() == 0:
          break
        await asyncio.sleep(0.02)
      self.assertEqual(server.client_count(), 0)
    finally:
      await server.stop()

  async def test_multi_client_camera_specific_telemetry(self) -> None:
    server = ArBridgeServer(host="127.0.0.1", ws_port=0, discovery_port=0, enable_discovery=False)
    await server.start()
    try:
      r_wide, w_wide = await self._open_ws(server.ws_port, "/ar?cam=wide")
      r_narrow, w_narrow = await self._open_ws(server.ws_port, "/ar?cam=narrow")
      try:
        sm = _make_full_mock_sm()
        base = extract_telemetry_base(sm, hba_status=(False, False, "STALK_INACTIVE"))
        server.on_telemetry_base(base, sensor="os04c10")

        f_wide = await asyncio.wait_for(read_ws_frame(r_wide), timeout=2.0)
        f_narrow = await asyncio.wait_for(read_ws_frame(r_narrow), timeout=2.0)
        assert f_wide is not None and f_narrow is not None

        t_wide = json.loads(f_wide[2].decode())
        t_narrow = json.loads(f_narrow[2].decode())
        self.assertEqual(t_wide["cam"], "wide")
        self.assertTrue(t_wide["isFisheye"])
        self.assertAlmostEqual(t_wide["focalPx"], 425.25, places=2)
        self.assertEqual(t_narrow["cam"], "narrow")
        self.assertFalse(t_narrow["isFisheye"])
        self.assertAlmostEqual(t_narrow["focalPx"], 1141.5, places=2)
        self.assertNotEqual(t_wide["calibTransform"], t_narrow["calibTransform"])
      finally:
        w_wide.close()
        w_narrow.close()
    finally:
      await server.stop()

  async def test_slow_client_backpressure_never_stalls_server(self) -> None:
    server = ArBridgeServer(host="127.0.0.1", ws_port=0, discovery_port=0, enable_discovery=False, write_timeout_s=0.5)
    await server.start()
    try:
      # Connect healthy client + stall-simulated client
      r_fast, w_fast = await self._open_ws(server.ws_port, "/ar?cam=wide")
      r_slow, w_slow = await self._open_ws(server.ws_port, "/ar?cam=wide")
      try:
        # Pause slow client's writer by saturating queue synchronously before event loop yields
        slow_clients = [c for c in server.clients if not c.closed]
        self.assertEqual(len(slow_clients), 2)
        for c in slow_clients:
          self.assertEqual(c.queue.maxsize, CLIENT_QUEUE_MAXSIZE)

        # Push 1 IDR + 30 P-frames back-to-back without yielding
        big_payload = b"X" * 4096
        server.on_video_frame("wide", pack_video_frame("wide", big_payload, 1, 1_000_000, True), True)
        for i in range(2, 32):
          server.on_video_frame("wide", pack_video_frame("wide", big_payload, i, i * 1_000_000, False), False)

        # Queue size MUST stay strictly <= maxsize=4 and excess frames dropped cleanly
        for c in slow_clients:
          self.assertLessEqual(c.queue.qsize(), CLIENT_QUEUE_MAXSIZE)
          self.assertGreater(c.dropped_frames, 0)

        # Next IDR keyframe resets fast client cleanly and is delivered immediately
        server.on_video_frame("wide", pack_video_frame("wide", b"fresh-idr", 99, 99_000_000, True), True)
        got_fresh = False
        for _ in range(10):
          frm = await asyncio.wait_for(read_ws_frame(r_fast), timeout=2.0)
          assert frm is not None
          hdr, payload = unpack_video_frame(frm[2])
          if hdr.frame_id == 99 and payload == b"fresh-idr" and hdr.is_keyframe:
            got_fresh = True
            break
        self.assertTrue(got_fresh)
      finally:
        w_fast.close()
        w_slow.close()
    finally:
      await server.stop()

  async def test_udp_discovery_probe_and_periodic_beacon(self) -> None:
    # Bind a dedicated receiver socket on localhost to verify periodic beacon emission
    beacon_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    beacon_rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    beacon_rx.bind(("127.0.0.1", 0))
    beacon_rx.settimeout(2.0)
    rx_port = beacon_rx.getsockname()[1]

    server = ArBridgeServer(
      host="127.0.0.1",
      ws_port=0,
      discovery_port=0,
      dongle_id="c4test1234",
      device_type="mici",
      car_fingerprint="HYUNDAI_PALISADE",
      beacon_interval_s=0.15,
      beacon_host="127.0.0.1",
      beacon_port=rx_port,
      enable_discovery=True,
    )
    server.started = True
    await server.start()
    probe_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe_sock.settimeout(2.0)
    try:
      # 1. Immediate reply to OPENRADAR_AR_DISCOVER probe
      probe_sock.sendto(DISCOVERY_PROBE_TOKEN, ("127.0.0.1", server.discovery_port))
      loop = asyncio.get_running_loop()
      reply_data, _ = await asyncio.wait_for(loop.run_in_executor(None, probe_sock.recvfrom, 4096), timeout=2.0)
      reply = json.loads(reply_data.decode("utf-8"))
      self.assertEqual(reply["proto"], PROTO_VERSION)
      self.assertEqual(reply["dongleId"], "c4test1234")
      self.assertEqual(reply["deviceType"], "mici")
      self.assertEqual(reply["carFingerprint"], "HYUNDAI_PALISADE")
      self.assertEqual(reply["wsPort"], server.ws_port)
      self.assertEqual(reply["cameras"], ["wide", "narrow", "qcam"])
      self.assertTrue(reply["started"])

      # 2. Periodic beacon arrives without sending a probe
      beacon_data, _ = await asyncio.wait_for(loop.run_in_executor(None, beacon_rx.recvfrom, 4096), timeout=2.0)
      beacon = json.loads(beacon_data.decode("utf-8"))
      self.assertEqual(beacon["proto"], PROTO_VERSION)
      self.assertEqual(beacon["wsPort"], server.ws_port)
      self.assertEqual(beacon["dongleId"], "c4test1234")
    finally:
      probe_sock.close()
      beacon_rx.close()
      await server.stop()


class TestDaemonPumpAndProcessConfig(unittest.TestCase):
  def test_ar_stream_daemon_step_and_offroad_transition(self) -> None:
    sm = _make_full_mock_sm(started=True)
    server = ArBridgeServer(host="127.0.0.1", ws_port=0, discovery_port=0, enable_discovery=False)

    wide_queue: list[Any] = [
      SimpleNamespace(
        wideRoadEncodeData=SimpleNamespace(
          idx=SimpleNamespace(frameId=10, timestampEof=10_000_000, flags=V4L2_BUF_FLAG_KEYFRAME, type="fullHEVC"),
          header=b"\x00\x00\x00\x01\x40",
          data=b"\x00\x00\x00\x01\x26",
          width=1344,
          height=760,
        )
      ),
      SimpleNamespace(
        wideRoadEncodeData=SimpleNamespace(
          idx=SimpleNamespace(frameId=11, timestampEof=11_000_000, flags=0, type="fullHEVC"),
          header=b"",
          data=b"\x00\x00\x00\x01\x02",
          width=1344,
          height=760,
        )
      ),
    ]
    narrow_queue: list[Any] = []
    qcam_queue: list[Any] = []

    def _mock_drain(q: list[Any]) -> list[Any]:
      items = list(q)
      q.clear()
      return items

    daemon = ArStreamDaemon(
      sm=sm,
      video_socks={"wide": wide_queue, "narrow": narrow_queue, "qcam": qcam_queue},
      server=server,
      drain_sock_fn=_mock_drain,
      hba_reader=lambda _now: (True, False, "LOW_SPEED"),
      radar_ext_reader=lambda _now: {101: (12, 3, 3, 0, -0.84)},
      adas_ext_reader=lambda _now: {
        "availMask": 0b1011,
        "bsm": {"available": True, "stat": 2, "indLeft": 1, "indRight": 0, "rctaStat": 1, "rctaLeft": 0, "rctaRight": 0,
                "rcwStat": 0, "rcwWarning": 0, "soundWarnStat": 1, "cornerWarnMask": 0, "cluSoundWarn": False},
        "parking": {"available": True, "option": 2, "systemOn": 0, "distanceMode": 0,
                    "fl": 0, "fc": 0, "fr": 0, "rl": 0, "rc": 0, "rr": 0,
                    "frontSound": 0, "rearSound": 0, "checkSound": 0, "avmActive": False, "avmView": 1},
        "mfc": {"available": True, "fcwSysState": 0, "fcwWarning": 0, "fcwBasReq": False, "fusionState": 0,
                "ldwsLeftWarning": 0, "ldwsRightWarning": 0, "sysWarning": 0, "hbaSysState": 1, "hbaLamp": False,
                "fcaStatus": 0, "fcaWarn": 0, "fcaCmdAct": False, "fcaStopReq": False, "fcaTtcMs": 2550,
                "fcaRelVelMps": 0.0, "dawStatus": 0, "tsrStatus": 0, "tsrSpeedKph": 0, "objects": []},
      },
    )

    # Onroad tick: ingests video into GopCache and extracts modelV2-synced telemetry
    started = daemon.step(now=10.0, now_ns=10_000_000_000)
    self.assertTrue(started)
    self.assertTrue(server.started)
    self.assertEqual(server.car_fingerprint, "HYUNDAI_PALISADE_2022")
    self.assertEqual(server.gop_caches["wide"].stats(), {"frames": 2, "hasKeyframe": True})
    self.assertEqual(len(server.gop_caches["wide"].get_gop()), 2)
    self.assertIsNotNone(server._last_telemetry_base)
    assert server._last_telemetry_base is not None
    self.assertEqual(server._last_telemetry_base["hbaReason"], "LOW_SPEED")
    self.assertEqual(server._last_telemetry_base["gear"], "drive")
    self.assertEqual(server._last_telemetry_base["bsm"]["indLeft"], 1)
    self.assertEqual(server.health_payload()["adas"], {"bsm": True, "parking": True, "mfc": True})

    # Onroad -> offroad transition clears stale GOP caches
    sm.data["deviceState"] = SimpleNamespace(started=False, deviceType="mici")
    sm.updated["modelV2"] = False
    started2 = daemon.step(now=10.1, now_ns=10_100_000_000)
    self.assertFalse(started2)
    self.assertFalse(server.started)
    self.assertFalse(server.gop_caches["wide"].has_keyframe)
    self.assertEqual(server.gop_caches["wide"].get_gop(), [])
    self.assertFalse(server._last_telemetry_base["started"])

    # Offroad 2 Hz heartbeat updates after 0.5 s
    sm.data["carState"] = SimpleNamespace(vEgo=0.0, steeringAngleDeg=5.5, leftBlinker=False, rightBlinker=False)
    daemon.step(now=10.7, now_ns=10_700_000_000)
    self.assertAlmostEqual(server._last_telemetry_base["steerDeg"], 5.5, places=2)

  def test_all_subscribed_services_exist_in_cereal_services(self) -> None:
    try:
      from openpilot.cereal.services import SERVICE_LIST
      service_names = set(SERVICE_LIST.keys())
    except ModuleNotFoundError:
      # Fallback for bare Windows dev Python without pycapnp: parse _services dict keys directly via AST
      repo_root = Path(__file__).resolve().parents[4]
      svc_path = repo_root / "openpilot" / "cereal" / "services.py"
      tree = ast.parse(svc_path.read_text(encoding="utf-8"), filename=str(svc_path))
      service_names = set()
      for node in ast.walk(tree):
        val = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_services":
          val = node.value
        elif isinstance(node, ast.Assign):
          for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "_services":
              val = node.value
        if isinstance(val, ast.Dict):
          for k in val.keys:
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
              service_names.add(k.value)
      self.assertTrue(service_names, "Failed to parse _services from openpilot/cereal/services.py")

    for svc in TELEMETRY_SERVICES:
      self.assertIn(svc, service_names, f"Telemetry service {svc!r} missing from openpilot/cereal/services.py")
    for cam, svc in VIDEO_SERVICES.items():
      self.assertIn(svc, service_names, f"Video service {svc!r} for {cam!r} missing from openpilot/cereal/services.py")
      self.assertIn(cam, CAMERAS)

  def test_process_config_registers_ar_streamd(self) -> None:
    repo_root = Path(__file__).resolve().parents[4]
    cfg_path = repo_root / "openpilot" / "system" / "manager" / "process_config.py"
    tree = ast.parse(cfg_path.read_text(encoding="utf-8"), filename=str(cfg_path))

    found = False
    for node in ast.walk(tree):
      if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "PythonProcess":
        if len(node.args) >= 3:
          a0, a1, a2 = node.args[0], node.args[1], node.args[2]
          if (
            isinstance(a0, ast.Constant) and a0.value == "ar_streamd"
            and isinstance(a1, ast.Constant) and a1.value == "openpilot.sunnypilot.ar_bridge.ar_streamd"
            and isinstance(a2, ast.Name) and a2.id == "always_run"
          ):
            found = True
            break
    self.assertTrue(found, "ar_streamd PythonProcess registration not found in process_config.py")


if __name__ == "__main__":
  unittest.main()
