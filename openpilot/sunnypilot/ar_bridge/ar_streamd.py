#!/usr/bin/env python3
"""Comma Four Silver-core AR streaming daemon (ar_streamd).

Runs always_run pinned to LITTLE/Silver cores (0-3) with nice +10 so it never
contends with driving cores (4-7). Piggybacks directly on encoderd's existing
hardware-encoded HEVC/H.264 streams (zero extra encoder load, zero extra pip deps)
and streams binary video + 20 Hz calibrated AR telemetry over pure-stdlib
RFC-6455 WebSocket (port 8091) + UDP auto-discovery (port 8092).
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import time
from collections.abc import Callable
from typing import Any

from openpilot.sunnypilot.ar_bridge.protocol import (
  CAMERAS,
  DEFAULT_DISCOVERY_PORT,
  DEFAULT_WS_PORT,
  build_video_packet_from_encode_data,
  extract_telemetry_base,
  read_hba_status,
  read_hyundai_adas_ext,
  read_mando_radar_ext,
)
from openpilot.sunnypilot.ar_bridge.ws_server import ArBridgeServer

# Verified against openpilot/cereal/services.py
TELEMETRY_SERVICES: tuple[str, ...] = (
  "modelV2",
  "extrinsicsCalibration",
  "radarState",
  "radarTracks",
  "carState",
  "controlsState",
  "selfdriveState",
  "selfdriveStateSP",
  "deviceState",
  "gpsLocationExternal",
  "gpsLocation",
  "gpsLocationSP",
  "narrowRoadCameraState",
  "carParams",
  "accelerometer",
)

VIDEO_SERVICES: dict[str, str] = {name: spec.service for name, spec in CAMERAS.items()}

ONROAD_POLL_INTERVAL_S = 0.010   # 10 ms (~5 ms avg pickup latency for 20 Hz streams)
OFFROAD_POLL_INTERVAL_S = 0.050  # 50 ms (~0% CPU idle when parked)
HEARTBEAT_INTERVAL_S = 0.50      # 2 Hz telemetry heartbeat when offroad / modelV2 idle
META_REFRESH_INTERVAL_S = 5.0    # Re-check DongleId / CarParamsPersistent if initially empty


def _decode_param_str(val: Any) -> str:
  if val is None:
    return ""
  if isinstance(val, (bytes, bytearray)):
    return val.decode("utf-8", errors="ignore").strip()
  return str(val).strip()


def _extract_encode_data(msg: Any, service_name: str) -> Any:
  if msg is None:
    return None
  if hasattr(msg, service_name):
    return getattr(msg, service_name)
  if hasattr(msg, "idx") and hasattr(msg, "data"):
    return msg
  return None


class ArStreamDaemon:
  """Pump cereal SubMaster + conflate=False EncodeData sockets into ArBridgeServer."""

  def __init__(
    self,
    *,
    sm: Any,
    video_socks: dict[str, Any],
    server: ArBridgeServer,
    drain_sock_fn: Callable[[Any], list[Any]],
    hba_reader: Callable[[float | None], tuple[bool, bool, str]] = read_hba_status,
    radar_ext_reader: Callable[[float | None], dict[int, Any] | None] = read_mando_radar_ext,
    adas_ext_reader: Callable[[float | None], dict[str, Any] | None] = read_hyundai_adas_ext,
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
  ) -> None:
    self.sm = sm
    self.video_socks = video_socks
    self.server = server
    self._drain_sock = drain_sock_fn
    self._hba_reader = hba_reader
    self._radar_ext_reader = radar_ext_reader
    self._adas_ext_reader = adas_ext_reader
    self.heartbeat_interval_s = heartbeat_interval_s

    self._prev_started = False
    self._last_telemetry_t = 0.0

  def step(self, *, now: float | None = None, now_ns: int | None = None) -> bool:
    """Perform one non-blocking poll/dispatch tick. Returns current `started` state."""
    t = time.monotonic() if now is None else now
    t_ns = time.monotonic_ns() if now_ns is None else now_ns

    self.sm.update(0)

    # 1. Track deviceState (started + deviceType)
    dev_state = self.sm.data.get("deviceState")
    started = bool(getattr(dev_state, "started", False)) if dev_state is not None else False
    if dev_state is not None:
      dev_type = getattr(dev_state, "deviceType", None)
      if dev_type is not None:
        dev_str = str(dev_type)
        if dev_str and dev_str != "unknown":
          self.server.device_type = dev_str

    started_changed = started != self._prev_started
    if self._prev_started and not started:
      # Clear stale driving GOPs when transitioning onroad -> offroad
      self.server.clear_gop_caches()
    self._prev_started = started
    self.server.started = started

    # 2. Track carFingerprint and sensor type
    car_params = self.sm.data.get("carParams")
    if car_params is not None:
      fp = str(getattr(car_params, "carFingerprint", "") or "")
      if fp:
        self.server.car_fingerprint = fp

    cam_state = self.sm.data.get("narrowRoadCameraState")
    if cam_state is not None:
      sen = getattr(cam_state, "sensor", None)
      if sen is not None:
        sen_str = str(sen)
        if sen_str and sen_str != "unknown":
          self.server.sensor = sen_str

    # 3. Drain all hardware-encoded camera streams in exact decode order (conflate=False)
    for cam, sock in self.video_socks.items():
      if sock is None:
        continue
      svc_name = VIDEO_SERVICES[cam]
      msgs = self._drain_sock(sock)
      for msg in msgs:
        enc = _extract_encode_data(msg, svc_name)
        built = build_video_packet_from_encode_data(cam, enc)
        if built is not None:
          packet, is_keyframe = built
          self.server.on_video_frame(cam, packet, is_keyframe)

    # 4. Emit 20 Hz telemetry synced to modelV2 when clients are connected,
    #    or 2 Hz heartbeat when offroad / idle so instant connect always has fresh telemetry
    updated_map = getattr(self.sm, "updated", {}) or {}
    model_updated = bool(updated_map.get("modelV2", False))
    heartbeat_due = (t - self._last_telemetry_t) >= self.heartbeat_interval_s
    has_clients = self.server.client_count() > 0

    if (has_clients and model_updated) or heartbeat_due or started_changed:
      hba_status = self._hba_reader(t)
      radar_ext = self._radar_ext_reader(t)
      adas_ext = self._adas_ext_reader(t)
      base = extract_telemetry_base(
        self.sm,
        now_ns=t_ns,
        hba_status=hba_status,
        radar_ext=radar_ext if radar_ext is not None else {},
        adas_ext=adas_ext,
        device_type=self.server.device_type,
      )
      self.server.on_telemetry_base(base, sensor=self.server.sensor)
      self._last_telemetry_t = t

    return started


def _read_car_fingerprint_from_params(params: Any) -> str:
  try:
    from opendbc.car.structs import car
    cp_bytes = params.get("CarParamsPersistent") or params.get("CarParams")
    if cp_bytes:
      with car.CarParams.from_bytes(cp_bytes) as cp:
        return str(cp.carFingerprint or "")
  except Exception:
    pass
  return ""


async def _run_daemon_async(
  daemon: ArStreamDaemon,
  *,
  params: Any = None,
  onroad_poll_s: float = ONROAD_POLL_INTERVAL_S,
  offroad_poll_s: float = OFFROAD_POLL_INTERVAL_S,
) -> None:
  stop_event = asyncio.Event()
  loop = asyncio.get_running_loop()

  for sig in (signal.SIGINT, signal.SIGTERM):
    with contextlib.suppress(NotImplementedError, RuntimeError):
      loop.add_signal_handler(sig, stop_event.set)

  await daemon.server.start()
  last_meta_t = 0.0

  try:
    while not stop_event.is_set():
      now = time.monotonic()
      if params is not None and (now - last_meta_t) >= META_REFRESH_INTERVAL_S:
        last_meta_t = now
        if not daemon.server.dongle_id:
          with contextlib.suppress(Exception):
            daemon.server.dongle_id = _decode_param_str(params.get("DongleId"))
        if not daemon.server.car_fingerprint:
          fp = _read_car_fingerprint_from_params(params)
          if fp:
            daemon.server.car_fingerprint = fp

      started = daemon.step(now=now)
      delay = onroad_poll_s if started else offroad_poll_s
      try:
        await asyncio.wait_for(stop_event.wait(), timeout=delay)
      except asyncio.TimeoutError:
        pass
  finally:
    await daemon.server.stop()


def main() -> None:
  import openpilot.cereal.messaging as messaging
  from openpilot.common.hardware import COMMA_HARDWARE, HARDWARE
  from openpilot.common.params import Params
  from openpilot.common.realtime import set_core_affinity
  from openpilot.common.swaglog import cloudlog

  if COMMA_HARDWARE:
    try:
      set_core_affinity([0, 1, 2, 3])
    except Exception:
      cloudlog.exception("ar_streamd: failed to set core affinity")
    try:
      os.nice(10)
    except OSError:
      pass

  params = Params()
  dongle_id = ""
  with contextlib.suppress(Exception):
    dongle_id = _decode_param_str(params.get("DongleId"))

  device_type = "mici"
  with contextlib.suppress(Exception):
    dt = str(HARDWARE.get_device_type() or "")
    if dt and dt != "unknown":
      device_type = dt

  car_fingerprint = _read_car_fingerprint_from_params(params)

  ws_port = int(os.getenv("AR_BRIDGE_WS_PORT", str(DEFAULT_WS_PORT)))
  discovery_port = int(os.getenv("AR_BRIDGE_DISCOVERY_PORT", str(DEFAULT_DISCOVERY_PORT)))

  sm = messaging.SubMaster(
    list(TELEMETRY_SERVICES),
    ignore_alive=list(TELEMETRY_SERVICES),
    ignore_avg_freq=list(TELEMETRY_SERVICES),
    ignore_valid=list(TELEMETRY_SERVICES),
  )
  video_socks = {
    cam: messaging.sub_sock(svc, conflate=False)
    for cam, svc in VIDEO_SERVICES.items()
  }

  server = ArBridgeServer(
    host="0.0.0.0",
    ws_port=ws_port,
    discovery_port=discovery_port,
    dongle_id=dongle_id,
    device_type=device_type,
    car_fingerprint=car_fingerprint,
  )

  daemon = ArStreamDaemon(
    sm=sm,
    video_socks=video_socks,
    server=server,
    drain_sock_fn=lambda sock: messaging.drain_sock(sock, wait_for_one=False),
  )

  cloudlog.warning(
    f"ar_streamd: started on ws=:{ws_port} udp=:{discovery_port} "
    f"device={device_type} dongle={dongle_id or 'unset'}"
  )

  try:
    asyncio.run(_run_daemon_async(daemon, params=params))
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
