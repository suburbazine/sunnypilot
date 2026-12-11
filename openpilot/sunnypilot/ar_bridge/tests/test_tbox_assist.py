"""Unit and async WebSocket integration tests for OpenRadar T-Box NPU Vision & Tactical Bridge.

Uses Python stdlib unittest exclusively (zero pytest dependency) so the suite runs
identically on Windows development hosts and Comma Four hardware.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
import tempfile
import time
import unittest

from openpilot.sunnypilot.ar_bridge.tbox_advisor import (
  ADVISORY_DECEL_RATE_MPS2,
  ADVISORY_RELEASE_RATE_MPS2,
  MPH_TO_MPS,
  TboxLongitudinalAdvisor,
  check_tbox_green_light_trigger,
  resolve_tbox_speed_limit_supplement,
)
from openpilot.sunnypilot.ar_bridge.tbox_assist_ipc import (
  MAX_HEADWAY_ADD_S,
  MAX_SAFE_SPEED_CAP_MPS,
  MIN_SAFE_SPEED_CAP_MPS,
  STALE_TIMEOUT_S,
  TRAFFIC_LIGHT_GREEN,
  TRAFFIC_LIGHT_RED,
  _MAGIC,
  _STRUCT_FMT,
  _VERSION,
  clear_tbox_assist,
  parse_tbox_assist_message,
  read_tbox_assist,
  write_tbox_assist,
)
from openpilot.sunnypilot.ar_bridge.ws_server import (
  WS_OP_TEXT,
  ArBridgeServer,
  read_ws_frame,
)


def _sample_tbox_json(**overrides) -> dict:
  payload = {
    "cmd": "tbox_assist",
    "tsMs": 1797025000000,
    "seq": 42,
    "tactical": {
      "postedSpeedLimitMps": 31.29,
      "enforcementThreat": True,
      "enforcementKind": "POLICE",
      "enforcementDistM": 850.0,
      "enforcementSeverity": "HIGH",
      "radarActive": False,
      "radarCritical": False,
      "trafficJamAhead": False,
      "trafficSlowAhead": True,
      "trafficDistM": 1200.0,
      "heavyRain": False,
      "recommendedSpeedCapMps": 31.29,
      "recommendedHeadwayAddSec": 0.25,
      "advisoryReason": "POLICE_AHEAD",
    },
    "vision": {
      "fps": 5.0,
      "delegate": "NNAPI_NPU",
      "inferenceMs": 18,
      "trafficLight": "GREEN",
      "trafficLightConf": 0.88,
      "greenLightGoEvent": True,
      "stopSign": False,
      "stopSignConf": 0.0,
      "emergencyVehicle": False,
      "emergencyConf": 0.0,
      "workZone": True,
      "workZoneConf": 0.82,
      "roadHazard": False,
      "hazardLabel": "",
      "hazardConf": 0.0,
      "signSpeedLimitMph": 55,
      "signWorkZone": True,
      "signConf": 0.90,
      "boxes": [],
      "updatedAtMs": 1797025000000,
    },
  }
  for k, v in overrides.items():
    if k in payload and isinstance(payload[k], dict) and isinstance(v, dict):
      payload[k].update(v)
    else:
      payload[k] = v
  return payload


def _encode_client_masked_text(payload: bytes, mask: bytes = b"\x12\x34\x56\x78") -> bytes:
  n = len(payload)
  b0 = 0x80 | WS_OP_TEXT
  if n < 126:
    hdr = bytes((b0, 0x80 | n))
  elif n <= 0xFFFF:
    hdr = struct.pack("!BBH", b0, 0x80 | 126, n)
  else:
    hdr = struct.pack("!BBQ", b0, 0x80 | 127, n)
  masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
  return hdr + mask + masked


class TestTboxAssistIpc(unittest.TestCase):
  def test_roundtrip_and_staleness_expiry(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "tbox_assist")
      msg = parse_tbox_assist_message(_sample_tbox_json(), mono_time=1000.0)
      self.assertIsNotNone(msg)
      assert msg is not None
      write_tbox_assist(msg, path=path)

      # Fresh at +1.9 s
      got = read_tbox_assist(path=path, now=1001.9)
      self.assertIsNotNone(got)
      assert got is not None
      self.assertEqual(got.seq, 42)
      self.assertEqual(got.advisory_reason, "POLICE_AHEAD")
      self.assertAlmostEqual(got.recommended_speed_cap_mps, 31.29, places=2)
      self.assertAlmostEqual(got.recommended_headway_add_s, 0.25, places=3)
      self.assertEqual(got.traffic_light, TRAFFIC_LIGHT_GREEN)
      self.assertTrue(got.green_light_go_event)
      self.assertTrue(got.sign_work_zone)
      self.assertEqual(got.sign_speed_limit_mph, 55)
      self.assertTrue(got.work_zone)
      self.assertTrue(got.enforcement_threat)
      self.assertTrue(got.traffic_slow_ahead)

      # Stale at +2.01 s -> auto-expires to None
      self.assertIsNone(read_tbox_assist(path=path, now=1000.0 + STALE_TIMEOUT_S + 0.01))
      # Negative clock skew > 1.0 s -> rejected
      self.assertIsNone(read_tbox_assist(path=path, now=998.5))

      clear_tbox_assist(path)
      self.assertIsNone(read_tbox_assist(path=path, now=1000.5))

  def test_hard_speed_floor_and_headway_clamping_both_write_and_read(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "tbox_assist")

      # Write-side clamping: 0.5 m/s must floor at 15 mph (6.7056 m/s), headway 3.0s -> 0.50s
      low_cap = parse_tbox_assist_message(
        _sample_tbox_json(tactical={"recommendedSpeedCapMps": 0.5, "recommendedHeadwayAddSec": 3.0}),
        mono_time=500.0,
      )
      assert low_cap is not None
      self.assertAlmostEqual(low_cap.recommended_speed_cap_mps, MIN_SAFE_SPEED_CAP_MPS, places=4)
      self.assertAlmostEqual(low_cap.recommended_headway_add_s, MAX_HEADWAY_ADD_S, places=4)

      # Non-positive / NaN speed cap -> 0.0 (no cap), >45 -> 45.0
      no_cap = parse_tbox_assist_message(
        _sample_tbox_json(tactical={"recommendedSpeedCapMps": -10.0, "postedSpeedLimitMps": float("nan")}),
        mono_time=500.0,
      )
      assert no_cap is not None
      self.assertEqual(no_cap.recommended_speed_cap_mps, 0.0)
      self.assertEqual(no_cap.posted_speed_limit_mps, 0.0)

      hi_cap = parse_tbox_assist_message(
        _sample_tbox_json(tactical={"recommendedSpeedCapMps": 99.0}),
        mono_time=500.0,
      )
      assert hi_cap is not None
      self.assertEqual(hi_cap.recommended_speed_cap_mps, MAX_SAFE_SPEED_CAP_MPS)

      # Read-side defense-in-depth: even if raw SHM bytes contain 1.0 m/s and 2.5 s headway, reader clamps!
      raw_bad = struct.pack(
        _STRUCT_FMT,
        _MAGIC, _VERSION, 500.0, 9, 1, 0, 0, 53,
        1.0, 1.0, 2.5, 1.5, -0.5, 0.0, 0.0, -10.0, 999999.0,
      )
      with open(path, "wb") as f:
        f.write(raw_bad)
      got = read_tbox_assist(path=path, now=500.2)
      assert got is not None
      self.assertAlmostEqual(got.recommended_speed_cap_mps, MIN_SAFE_SPEED_CAP_MPS, places=4)
      self.assertAlmostEqual(got.recommended_headway_add_s, MAX_HEADWAY_ADD_S, places=4)
      self.assertEqual(got.sign_speed_limit_mph, 0)  # 53 is not multiple of 5
      self.assertEqual(got.traffic_light_conf, 1.0)
      self.assertEqual(got.sign_conf, 0.0)

      # Bad magic / truncated payload rejected
      with open(path, "wb") as f:
        f.write(b"BAD!" + raw_bad[4:])
      self.assertIsNone(read_tbox_assist(path=path, now=500.2))
      with open(path, "wb") as f:
        f.write(b"short")
      self.assertIsNone(read_tbox_assist(path=path, now=500.2))


class TestTboxAdvisors(unittest.TestCase):
  def test_speed_limit_work_zone_override_and_fallback(self):
    # Verified 55 mph work zone overrides 70 mph map limit
    wz_msg = parse_tbox_assist_message(
      _sample_tbox_json(vision={"signSpeedLimitMph": 55, "signWorkZone": True, "signConf": 0.85}),
      mono_time=10.0,
    )
    lim, used = resolve_tbox_speed_limit_supplement(70.0 * MPH_TO_MPS, assist=wz_msg)
    self.assertTrue(used)
    self.assertAlmostEqual(lim, 55.0 * MPH_TO_MPS, places=3)

    # Verified 55 mph work zone must NOT raise a lower 45 mph map limit
    lim_low, used_low = resolve_tbox_speed_limit_supplement(45.0 * MPH_TO_MPS, assist=wz_msg)
    self.assertFalse(used_low)
    self.assertAlmostEqual(lim_low, 45.0 * MPH_TO_MPS, places=3)

    # Low-confidence work zone sign ignored
    low_conf = parse_tbox_assist_message(
      _sample_tbox_json(vision={"signSpeedLimitMph": 45, "signWorkZone": True, "signConf": 0.60}),
      mono_time=10.0,
    )
    lim_ign, used_ign = resolve_tbox_speed_limit_supplement(70.0 * MPH_TO_MPS, assist=low_conf)
    self.assertFalse(used_ign)
    self.assertAlmostEqual(lim_ign, 70.0 * MPH_TO_MPS, places=3)

    # Missing limit (0.0) falls back to T-Box postedSpeedLimitMps
    psl_msg = parse_tbox_assist_message(
      _sample_tbox_json(
        tactical={"postedSpeedLimitMps": 29.06},
        vision={"signSpeedLimitMph": 0, "signWorkZone": False, "signConf": 0.0},
      ),
      mono_time=10.0,
    )
    lim_fb, used_fb = resolve_tbox_speed_limit_supplement(0.0, assist=psl_msg)
    self.assertTrue(used_fb)
    self.assertAlmostEqual(lim_fb, 29.06, places=2)

    # Absent / stale assist -> untouched pass-through
    lim_none, used_none = resolve_tbox_speed_limit_supplement(30.0, assist=None)
    self.assertFalse(used_none)
    self.assertEqual(lim_none, 30.0)

  def test_green_light_trigger_gating(self):
    go_msg = parse_tbox_assist_message(
      _sample_tbox_json(vision={"trafficLight": "GREEN", "trafficLightConf": 0.72, "greenLightGoEvent": True}),
      mono_time=10.0,
    )
    self.assertTrue(check_tbox_green_light_trigger(True, assist=go_msg))
    self.assertFalse(check_tbox_green_light_trigger(False, assist=go_msg))
    self.assertFalse(check_tbox_green_light_trigger(True, assist=None))

    low_conf = parse_tbox_assist_message(
      _sample_tbox_json(vision={"trafficLight": "GREEN", "trafficLightConf": 0.45, "greenLightGoEvent": True}),
      mono_time=10.0,
    )
    self.assertFalse(check_tbox_green_light_trigger(True, assist=low_conf))

    red_msg = parse_tbox_assist_message(
      _sample_tbox_json(vision={"trafficLight": "RED", "trafficLightConf": 0.95, "greenLightGoEvent": True}),
      mono_time=10.0,
    )
    self.assertFalse(check_tbox_green_light_trigger(True, assist=red_msg))

  def test_longitudinal_advisor_smooth_ramp_override_and_headway(self):
    dt = 0.05
    adv = TboxLongitudinalAdvisor(dt=dt)
    v_cruise = 33.5  # ~75 mph
    cap_mps = 29.0   # ~65 mph

    threat = parse_tbox_assist_message(
      _sample_tbox_json(tactical={
        "recommendedSpeedCapMps": cap_mps,
        "recommendedHeadwayAddSec": 0.40,
        "advisoryReason": "POLICE_AHEAD",
      }),
      mono_time=10.0,
    )

    # Tick 1: smooth ramp down from v_ego=33.5 at -0.85 m/s^2 (step = -0.0425 m/s), NO step drop!
    v1, a1, hw1 = adv.update(True, False, 33.5, 0.0, v_cruise, assist=threat)
    self.assertAlmostEqual(v1, 33.5 + ADVISORY_DECEL_RATE_MPS2 * dt, places=4)
    self.assertEqual(a1, 0.0)
    self.assertGreater(hw1, 0.0)
    self.assertLessEqual(hw1, MAX_HEADWAY_ADD_S)
    self.assertTrue(adv.is_active)

    # Step down until reaching cap_mps
    prev_v = v1
    for _ in range(150):
      v_cur, _, hw_cur = adv.update(True, False, prev_v, 0.0, v_cruise, assist=threat)
      self.assertGreaterEqual(v_cur - prev_v, ADVISORY_DECEL_RATE_MPS2 * dt - 1e-6)
      prev_v = v_cur
    self.assertAlmostEqual(prev_v, cap_mps, places=3)
    self.assertAlmostEqual(hw_cur, 0.40, places=3)

    # Advisory clears (None / stale): smoothly ramps BACK UP at +0.65 m/s^2 instead of snapping
    v_rel, _, hw_rel = adv.update(True, False, prev_v, 0.0, v_cruise, assist=None)
    self.assertAlmostEqual(v_rel, cap_mps + ADVISORY_RELEASE_RATE_MPS2 * dt, places=4)
    self.assertLess(hw_rel, hw_cur)

    # Driver presses gas (long_override=True): IMMEDIATE yield & reset
    v_ov, a_ov, hw_ov = adv.update(True, True, prev_v, 0.2, v_cruise, assist=threat)
    self.assertEqual(v_ov, v_cruise)
    self.assertEqual(a_ov, 0.2)
    self.assertEqual(hw_ov, 0.0)
    self.assertFalse(adv.is_active)

    # Never raises an already lower SCC/SLA target
    v_curve = 20.0
    v_out, _, _ = adv.update(True, False, 20.0, 0.0, v_curve, assist=threat)
    self.assertEqual(v_out, v_curve)


class TestTboxAssistWebSocketIntegration(unittest.IsolatedAsyncioTestCase):
  async def test_ws_tbox_assist_ack_shm_and_health(self):
    with tempfile.TemporaryDirectory() as tmp:
      shm_path = os.path.join(tmp, "openradar_tbox_assist")
      server = ArBridgeServer(
        host="127.0.0.1",
        ws_port=0,
        enable_discovery=False,
        tbox_assist_path=shm_path,
      )
      await server.start()
      try:
        # 1. Connect RFC-6455 WebSocket client to /ar?cam=wide
        reader, writer = await asyncio.open_connection("127.0.0.1", server.ws_port)
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
          f"GET /ar?cam=wide HTTP/1.1\r\n"
          f"Host: 127.0.0.1:{server.ws_port}\r\n"
          f"Upgrade: websocket\r\n"
          f"Connection: Upgrade\r\n"
          f"Sec-WebSocket-Key: {ws_key}\r\n"
          f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        writer.write(req)
        await writer.drain()
        resp = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
        self.assertIn(b"101 Switching Protocols", resp)

        # 2. Send tbox_assist JSON frame (masked client frame per RFC-6455)
        tx_bytes = json.dumps(_sample_tbox_json(seq=77)).encode("utf-8")
        writer.write(_encode_client_masked_text(tx_bytes))
        await writer.drain()

        # 3. Receive tbox_assist_ack JSON reply
        frame = await asyncio.wait_for(read_ws_frame(reader), timeout=2.0)
        self.assertIsNotNone(frame)
        assert frame is not None
        fin, opcode, payload = frame
        self.assertTrue(fin)
        self.assertEqual(opcode, WS_OP_TEXT)
        ack = json.loads(payload.decode("utf-8"))
        self.assertEqual(ack, {
          "type": "tbox_assist_ack",
          "seq": 77,
          "advisoryReason": "POLICE_AHEAD",
          "speedCapMps": 31.29,
        })

        # 4. Verify atomic SHM file populated and fresh
        shm_msg = read_tbox_assist(path=shm_path)
        self.assertIsNotNone(shm_msg)
        assert shm_msg is not None
        self.assertEqual(shm_msg.seq, 77)
        self.assertEqual(shm_msg.advisory_reason, "POLICE_AHEAD")
        self.assertEqual(shm_msg.sign_speed_limit_mph, 55)

        # 5. Query HTTP /health and confirm tboxAssist section is live
        h_reader, h_writer = await asyncio.open_connection("127.0.0.1", server.ws_port)
        h_writer.write(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        await h_writer.drain()
        raw_http = await asyncio.wait_for(h_reader.read(), timeout=2.0)
        h_writer.close()
        body = raw_http.split(b"\r\n\r\n", 1)[1]
        health = json.loads(body.decode("utf-8"))
        self.assertTrue(health["ok"])
        self.assertEqual(health["tboxAssist"]["seq"], 77)
        self.assertEqual(health["tboxAssist"]["reason"], "POLICE_AHEAD")
        self.assertEqual(health["tboxAssist"]["trafficLight"], "GREEN")
        self.assertTrue(health["tboxAssist"]["workZone"])
        self.assertFalse(health["tboxAssist"]["stale"])

        writer.close()
      finally:
        await server.stop()

      # Server stop clears SHM file cleanly
      self.assertFalse(os.path.exists(shm_path))


if __name__ == "__main__":
  unittest.main()
