"""Pure-stdlib asyncio HTTP + RFC-6455 WebSocket + UDP auto-discovery server for Comma AR Link v1.

Zero third-party dependencies (stdlib only: asyncio, base64, hashlib, json, socket, struct).
Designed to run on Comma Four Silver/LITTLE cores (0-3) with bounded per-client queues
so slow or disconnected Wi-Fi clients never stall the daemon or leak memory.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import socket
import struct
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

from openpilot.sunnypilot.ar_bridge.protocol import (
  CAMERAS,
  CAMERA_NAMES,
  DEFAULT_CAMERA,
  DEFAULT_DISCOVERY_PORT,
  DEFAULT_WS_PORT,
  DISCOVERY_PROBE_TOKEN,
  PROTO_VERSION,
  GopCache,
  build_discovery_beacon,
  finalize_telemetry_for_camera,
)
from openpilot.sunnypilot.ar_bridge.tbox_assist_ipc import (
  STALE_TIMEOUT_S,
  TBOX_ASSIST_PATH,
  TboxAssistMsg,
  clear_tbox_assist,
  parse_tbox_assist_message,
  write_tbox_assist,
)

logger = logging.getLogger("ar_bridge")

# RFC-6455 constants
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WS_OP_CONTINUATION = 0x0
WS_OP_TEXT = 0x1
WS_OP_BINARY = 0x2
WS_OP_CLOSE = 0x8
WS_OP_PING = 0x9
WS_OP_PONG = 0xA

MAX_HTTP_HEADER_BYTES = 16384
MAX_WS_INCOMING_BYTES = 256 * 1024
CLIENT_QUEUE_MAXSIZE = 4
CLIENT_CONTROL_QUEUE_MAXSIZE = 16
DEFAULT_WRITE_TIMEOUT_S = 3.0
DEFAULT_HANDSHAKE_TIMEOUT_S = 5.0
DEFAULT_BEACON_INTERVAL_S = 2.0


def compute_ws_accept(sec_websocket_key: str) -> str:
  """Compute RFC-6455 Sec-WebSocket-Accept header value."""
  digest = hashlib.sha1((sec_websocket_key.strip() + WS_GUID).encode("ascii")).digest()
  return base64.b64encode(digest).decode("ascii")


def encode_ws_frame(opcode: int, payload: bytes | bytearray | memoryview, *, fin: bool = True) -> bytes:
  """Encode a server-to-client RFC-6455 frame (unmasked per RFC-6455 Section 5.1)."""
  data = bytes(payload) if not isinstance(payload, bytes) else payload
  n = len(data)
  b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
  if n < 126:
    header = bytes((b0, n))
  elif n <= 0xFFFF:
    header = struct.pack("!BBH", b0, 126, n)
  else:
    header = struct.pack("!BBQ", b0, 127, n)
  return header + data


def encode_ws_close(code: int = 1000, reason: str = "") -> bytes:
  """Encode an RFC-6455 Close control frame."""
  payload = struct.pack("!H", code & 0xFFFF) + reason.encode("utf-8")[:123]
  return encode_ws_frame(WS_OP_CLOSE, payload)


def _unmask_bytes(data: bytes, mask: bytes) -> bytes:
  if not data:
    return b""
  m0, m1, m2, m3 = mask[0], mask[1], mask[2], mask[3]
  out = bytearray(data)
  out[0::4] = bytes(b ^ m0 for b in out[0::4])
  out[1::4] = bytes(b ^ m1 for b in out[1::4])
  out[2::4] = bytes(b ^ m2 for b in out[2::4])
  out[3::4] = bytes(b ^ m3 for b in out[3::4])
  return bytes(out)


async def read_ws_frame(
  reader: asyncio.StreamReader,
  max_payload: int = MAX_WS_INCOMING_BYTES,
) -> tuple[bool, int, bytes] | None:
  """Read a single RFC-6455 frame from StreamReader. Returns (fin, opcode, payload) or None on EOF."""
  try:
    hdr = await reader.readexactly(2)
  except (asyncio.IncompleteReadError, ConnectionError, OSError):
    return None

  b0, b1 = hdr[0], hdr[1]
  fin = bool(b0 & 0x80)
  opcode = b0 & 0x0F
  masked = bool(b1 & 0x80)
  length = b1 & 0x7F

  try:
    if length == 126:
      ext = await reader.readexactly(2)
      length = struct.unpack("!H", ext)[0]
    elif length == 127:
      ext = await reader.readexactly(8)
      length = struct.unpack("!Q", ext)[0]

    if length > max_payload:
      raise ValueError(f"WebSocket payload {length} exceeds limit {max_payload}")

    mask = await reader.readexactly(4) if masked else b""
    payload = await reader.readexactly(length) if length > 0 else b""
  except (asyncio.IncompleteReadError, ConnectionError, OSError):
    return None

  if masked and payload:
    payload = _unmask_bytes(payload, mask)

  return fin, opcode, payload


def _json_dumps_bytes(obj: Any) -> bytes:
  return json.dumps(obj, separators=(",", ":")).encode("utf-8")


class ArWsClient:
  """Single connected WebSocket client with bounded queues and single-writer task."""

  def __init__(
    self,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    cam: str,
    *,
    queue_maxsize: int = CLIENT_QUEUE_MAXSIZE,
    write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S,
  ) -> None:
    self.reader = reader
    self.writer = writer
    self.cam = cam
    self.write_timeout_s = write_timeout_s
    self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=queue_maxsize)
    self.control_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=CLIENT_CONTROL_QUEUE_MAXSIZE)
    self._pending_gop: list[bytes] = []
    self._latest_telemetry: bytes | None = None
    self._wake_event = asyncio.Event()
    self.needs_keyframe = True
    self.dropped_frames = 0
    self.closed = False

  def _wake(self) -> None:
    self._wake_event.set()

  @staticmethod
  def _drain_queue(q: asyncio.Queue[bytes]) -> int:
    dropped = 0
    while True:
      try:
        q.get_nowait()
        dropped += 1
      except asyncio.QueueEmpty:
        return dropped

  def enqueue_control(self, ws_frame: bytes) -> None:
    if self.closed:
      return
    if self.control_queue.full():
      try:
        self.control_queue.get_nowait()
      except asyncio.QueueEmpty:
        pass
    try:
      self.control_queue.put_nowait(ws_frame)
    except asyncio.QueueFull:
      pass
    self._wake()

  def schedule_gop_burst(
    self,
    gop_packets: list[bytes],
    *,
    prefix_control_frames: list[bytes] | None = None,
    trailing_telemetry_frame: bytes | None = None,
  ) -> None:
    """Clear stale live frames and immediately burst a cached GOP starting from its IDR keyframe."""
    if self.closed:
      return
    self._drain_queue(self.queue)
    self._pending_gop = [encode_ws_frame(WS_OP_BINARY, pkt) for pkt in gop_packets]
    self.needs_keyframe = len(self._pending_gop) == 0

    if prefix_control_frames:
      for frame in prefix_control_frames:
        self.enqueue_control(frame)

    if trailing_telemetry_frame is not None:
      self._latest_telemetry = trailing_telemetry_frame

    self._wake()

  def enqueue_live_video(self, ws_frame: bytes, is_keyframe: bool) -> None:
    """Enqueue a live video frame with bounded maxsize=4 backpressure protection."""
    if self.closed:
      return

    if is_keyframe:
      # If an old GOP burst hasn't finished yet, fast-forward straight to the newer IDR
      if len(self._pending_gop) > 1:
        self.dropped_frames += len(self._pending_gop)
        self._pending_gop = [ws_frame]
        self._drain_queue(self.queue)
        self.needs_keyframe = False
        self._wake()
        return

      if self.queue.full():
        self.dropped_frames += self._drain_queue(self.queue)
      try:
        self.queue.put_nowait(ws_frame)
        self.needs_keyframe = False
      except asyncio.QueueFull:
        self.dropped_frames += 1
      self._wake()
      return

    # P-frame handling: drop if waiting for IDR or queue is full
    if self.needs_keyframe:
      self.dropped_frames += 1
      return

    if self.queue.full():
      # Drop stale queued frames and wait for the next clean IDR keyframe
      self.dropped_frames += self._drain_queue(self.queue) + 1
      self.needs_keyframe = True
      return

    try:
      self.queue.put_nowait(ws_frame)
    except asyncio.QueueFull:
      self.dropped_frames += 1
      self.needs_keyframe = True
      return
    self._wake()

  def enqueue_telemetry(self, ws_frame: bytes) -> None:
    """Store latest telemetry JSON frame (latest-wins so slow clients never queue stale telemetry)."""
    if self.closed:
      return
    self._latest_telemetry = ws_frame
    self._wake()

  def _next_outbound_frame(self) -> bytes | None:
    try:
      return self.control_queue.get_nowait()
    except asyncio.QueueEmpty:
      pass

    if self._pending_gop:
      return self._pending_gop.pop(0)

    if self._latest_telemetry is not None:
      frame = self._latest_telemetry
      self._latest_telemetry = None
      return frame

    try:
      return self.queue.get_nowait()
    except asyncio.QueueEmpty:
      return None

  async def writer_loop(self) -> None:
    try:
      while not self.closed:
        frame = self._next_outbound_frame()
        if frame is None:
          self._wake_event.clear()
          if (
            self.closed
            or not self.control_queue.empty()
            or self._pending_gop
            or self._latest_telemetry is not None
            or not self.queue.empty()
          ):
            continue
          await self._wake_event.wait()
          continue

        self.writer.write(frame)
        await asyncio.wait_for(self.writer.drain(), timeout=self.write_timeout_s)
    except (asyncio.CancelledError, asyncio.TimeoutError, ConnectionError, OSError):
      pass
    finally:
      self.close()

  def close(self) -> None:
    if self.closed:
      return
    self.closed = True
    self._pending_gop.clear()
    self._latest_telemetry = None
    self._drain_queue(self.queue)
    self._drain_queue(self.control_queue)
    self._wake()
    with contextlib.suppress(Exception):
      self.writer.close()


class _DiscoveryProtocol(asyncio.DatagramProtocol):
  def __init__(self, server: ArBridgeServer) -> None:
    self._server = server
    self.transport: asyncio.DatagramTransport | None = None

  def connection_made(self, transport: asyncio.BaseTransport) -> None:
    self.transport = transport  # type: ignore[assignment]

  def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
    if DISCOVERY_PROBE_TOKEN in data and self.transport is not None:
      with contextlib.suppress(OSError):
        self.transport.sendto(self._server.beacon_bytes(), addr)

  def error_received(self, exc: Exception) -> None:
    logger.debug("UDP discovery socket error: %s", exc)


class ArBridgeServer:
  """HTTP (/health) + RFC-6455 WebSocket (/ar) + UDP auto-discovery server."""

  def __init__(
    self,
    *,
    host: str = "0.0.0.0",
    ws_port: int = DEFAULT_WS_PORT,
    discovery_port: int = DEFAULT_DISCOVERY_PORT,
    dongle_id: str = "",
    device_type: str = "mici",
    car_fingerprint: str = "",
    beacon_interval_s: float = DEFAULT_BEACON_INTERVAL_S,
    beacon_host: str = "255.255.255.255",
    beacon_port: int | None = None,
    enable_discovery: bool = True,
    write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S,
    tbox_assist_path: str = TBOX_ASSIST_PATH,
  ) -> None:
    self.host = host
    self.ws_port = ws_port
    self.discovery_port = discovery_port
    self.dongle_id = dongle_id
    self.device_type = device_type
    self.car_fingerprint = car_fingerprint
    self.sensor = "os04c10"
    self.started = False
    self.beacon_interval_s = beacon_interval_s
    self.beacon_host = beacon_host
    self._beacon_port_override = beacon_port
    self.enable_discovery = enable_discovery
    self.write_timeout_s = write_timeout_s
    self.tbox_assist_path = tbox_assist_path

    self.gop_caches: dict[str, GopCache] = {cam: GopCache() for cam in CAMERA_NAMES}
    self._clients: set[ArWsClient] = set()
    self._client_tasks: set[asyncio.Task[Any]] = set()
    self._last_telemetry_base: dict[str, Any] | None = None
    self._last_tbox_assist: TboxAssistMsg | None = None

    self._tcp_server: asyncio.AbstractServer | None = None
    self._udp_transport: asyncio.DatagramTransport | None = None
    self._beacon_task: asyncio.Task[Any] | None = None

  @property
  def clients(self) -> set[ArWsClient]:
    return self._clients

  def client_count(self) -> int:
    return len(self._clients)

  def active_cameras(self) -> set[str]:
    return {c.cam for c in self._clients if not c.closed}

  def clear_gop_caches(self) -> None:
    for cache in self.gop_caches.values():
      cache.clear()

  def health_payload(self) -> dict[str, Any]:
    tbox_health: dict[str, Any] | None = None
    last = self._last_tbox_assist
    if last is not None:
      age_ms = max(0, int(round((time.monotonic() - last.mono_time) * 1000.0)))
      tbox_health = {
        "seq": last.seq,
        "ageMs": age_ms,
        "stale": age_ms > int(STALE_TIMEOUT_S * 1000),
        "reason": last.advisory_reason,
        "speedCapMps": round(last.recommended_speed_cap_mps, 3),
        "headwayAddSec": round(last.recommended_headway_add_s, 3),
        "trafficLight": last.traffic_light_name,
        "emergencyVehicle": last.emergency_vehicle,
        "workZone": last.work_zone,
        "signSpeedLimitMph": last.sign_speed_limit_mph,
        "signWorkZone": last.sign_work_zone,
      }
    base = self._last_telemetry_base
    radar_health = {
      "available": bool(base.get("radarAvailable", False)),
      "trackCount": len(base.get("radarTracks", ())),
      "errors": list(base.get("radarErrors", ())),
    } if base is not None else {
      "available": False,
      "trackCount": 0,
      "errors": [],
    }
    adas_health = {
      "bsm": bool((base.get("bsm") or {}).get("available", False)),
      "parking": bool((base.get("parking") or {}).get("available", False)),
      "mfc": bool((base.get("mfc") or {}).get("available", False)),
    } if base is not None else {
      "bsm": False,
      "parking": False,
      "mfc": False,
    }
    return {
      "ok": True,
      "proto": PROTO_VERSION,
      "started": bool(self.started),
      "clients": len(self._clients),
      "cameras": {cam: self.gop_caches[cam].stats() for cam in CAMERA_NAMES},
      "radar": radar_health,
      "adas": adas_health,
      "tboxAssist": tbox_health,
    }

  def beacon_bytes(self) -> bytes:
    payload = build_discovery_beacon(
      dongle_id=self.dongle_id,
      device_type=self.device_type,
      car_fingerprint=self.car_fingerprint,
      ws_port=self.ws_port,
      started=self.started,
    )
    return _json_dumps_bytes(payload)

  def on_video_frame(self, cam: str, packet: bytes, is_keyframe: bool) -> None:
    """Ingest an encoded CARV binary packet into GopCache and fan out to subscribed clients."""
    cache = self.gop_caches.get(cam)
    if cache is None:
      return
    cache.push(packet, is_keyframe)

    if not self._clients:
      return

    targets = [c for c in self._clients if not c.closed and c.cam == cam]
    if not targets:
      return

    ws_frame = encode_ws_frame(WS_OP_BINARY, packet)
    for client in targets:
      client.enqueue_live_video(ws_frame, is_keyframe)

  def on_telemetry_base(self, base: dict[str, Any], *, sensor: str | None = None) -> None:
    """Cache base telemetry and broadcast camera-calibrated JSON to connected clients."""
    if sensor:
      self.sensor = sensor
    self._last_telemetry_base = base
    if not self._clients:
      return

    by_cam: dict[str, list[ArWsClient]] = {}
    for client in self._clients:
      if not client.closed:
        by_cam.setdefault(client.cam, []).append(client)

    for cam, clients in by_cam.items():
      telem = finalize_telemetry_for_camera(
        base,
        cam,
        device_type=self.device_type,
        sensor=self.sensor,
      )
      ws_frame = encode_ws_frame(WS_OP_TEXT, _json_dumps_bytes(telem))
      for client in clients:
        client.enqueue_telemetry(ws_frame)

  def _build_latest_telemetry_ws_frame(self, cam: str) -> bytes | None:
    if self._last_telemetry_base is None:
      return None
    telem = finalize_telemetry_for_camera(
      self._last_telemetry_base,
      cam,
      device_type=self.device_type,
      sensor=self.sensor,
    )
    return encode_ws_frame(WS_OP_TEXT, _json_dumps_bytes(telem))

  async def start(self) -> None:
    loop = asyncio.get_running_loop()

    self._tcp_server = await asyncio.start_server(
      self._handle_connection,
      host=self.host,
      port=self.ws_port,
      reuse_address=True,
    )
    if self._tcp_server.sockets:
      self.ws_port = int(self._tcp_server.sockets[0].getsockname()[1])

    if self.enable_discovery:
      udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
      udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
      if hasattr(socket, "SO_REUSEPORT"):
        with contextlib.suppress(OSError):
          udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
      udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
      udp_sock.setblocking(False)
      udp_sock.bind((self.host, self.discovery_port))
      self.discovery_port = int(udp_sock.getsockname()[1])

      transport, _ = await loop.create_datagram_endpoint(
        lambda: _DiscoveryProtocol(self),
        sock=udp_sock,
      )
      self._udp_transport = transport  # type: ignore[assignment]
      self._beacon_task = asyncio.create_task(self._beacon_loop())

  async def stop(self) -> None:
    if self._beacon_task is not None:
      self._beacon_task.cancel()
      with contextlib.suppress(asyncio.CancelledError):
        await self._beacon_task
      self._beacon_task = None

    if self._udp_transport is not None:
      self._udp_transport.close()
      self._udp_transport = None

    for client in list(self._clients):
      client.close()

    if self._client_tasks:
      for task in list(self._client_tasks):
        task.cancel()
      await asyncio.gather(*self._client_tasks, return_exceptions=True)
      self._client_tasks.clear()

    if self._tcp_server is not None:
      self._tcp_server.close()
      await self._tcp_server.wait_closed()
      self._tcp_server = None

    clear_tbox_assist(self.tbox_assist_path)
    self._last_tbox_assist = None

  async def _beacon_loop(self) -> None:
    target_port = self._beacon_port_override if self._beacon_port_override is not None else self.discovery_port
    target = (self.beacon_host, target_port)
    while True:
      if self._udp_transport is not None:
        with contextlib.suppress(OSError):
          self._udp_transport.sendto(self.beacon_bytes(), target)
      await asyncio.sleep(self.beacon_interval_s)

  async def _send_http_response(
    self,
    writer: asyncio.StreamWriter,
    status: str,
    body: bytes,
    content_type: str = "text/plain; charset=utf-8",
  ) -> None:
    resp = (
      f"HTTP/1.1 {status}\r\n"
      f"Content-Type: {content_type}\r\n"
      f"Content-Length: {len(body)}\r\n"
      f"Access-Control-Allow-Origin: *\r\n"
      f"Connection: close\r\n"
      f"\r\n"
    ).encode("ascii") + body
    writer.write(resp)
    with contextlib.suppress(Exception):
      await asyncio.wait_for(writer.drain(), timeout=self.write_timeout_s)

  async def _handle_connection(
    self,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
  ) -> None:
    task = asyncio.current_task()
    if task is not None:
      self._client_tasks.add(task)

    try:
      try:
        raw_req = await asyncio.wait_for(
          reader.readuntil(b"\r\n\r\n"),
          timeout=DEFAULT_HANDSHAKE_TIMEOUT_S,
        )
      except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError, OSError):
        return

      if len(raw_req) > MAX_HTTP_HEADER_BYTES:
        await self._send_http_response(writer, "431 Request Header Fields Too Large", b"Headers too large")
        return

      lines = raw_req.decode("latin-1", errors="replace").split("\r\n")
      if not lines:
        return
      req_parts = lines[0].split()
      if len(req_parts) < 2:
        await self._send_http_response(writer, "400 Bad Request", b"Bad Request")
        return

      method, raw_target = req_parts[0].upper(), req_parts[1]
      parsed = urlsplit(raw_target)
      path = parsed.path
      query = parse_qs(parsed.query)

      headers: dict[str, str] = {}
      for line in lines[1:]:
        if not line:
          break
        if ":" in line:
          k, v = line.split(":", 1)
          headers[k.strip().lower()] = v.strip()

      if path == "/health":
        if method != "GET":
          await self._send_http_response(writer, "405 Method Not Allowed", b"Method Not Allowed")
          return
        body = _json_dumps_bytes(self.health_payload())
        await self._send_http_response(writer, "200 OK", body, content_type="application/json")
        return

      if path == "/ar":
        if method != "GET":
          await self._send_http_response(writer, "405 Method Not Allowed", b"Method Not Allowed")
          return

        upgrade = headers.get("upgrade", "").lower()
        ws_key = headers.get("sec-websocket-key", "").strip()
        if "websocket" not in upgrade or not ws_key:
          await self._send_http_response(writer, "400 Bad Request", b"WebSocket Upgrade Required")
          return

        cam_vals = query.get("cam")
        cam = cam_vals[0] if (cam_vals and cam_vals[0] in CAMERAS) else DEFAULT_CAMERA

        accept = compute_ws_accept(ws_key)
        handshake = (
          "HTTP/1.1 101 Switching Protocols\r\n"
          "Upgrade: websocket\r\n"
          "Connection: Upgrade\r\n"
          f"Sec-WebSocket-Accept: {accept}\r\n"
          "\r\n"
        ).encode("ascii")
        writer.write(handshake)
        await asyncio.wait_for(writer.drain(), timeout=self.write_timeout_s)

        sock = writer.get_extra_info("socket")
        if sock is not None:
          with contextlib.suppress(OSError):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
          with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)

        await self._serve_ws_client(reader, writer, cam)
        return

      await self._send_http_response(writer, "404 Not Found", b"Not Found")
    except (asyncio.CancelledError, ConnectionError, OSError):
      pass
    finally:
      with contextlib.suppress(Exception):
        writer.close()
      if task is not None:
        self._client_tasks.discard(task)

  async def _serve_ws_client(
    self,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    cam: str,
  ) -> None:
    client = ArWsClient(reader, writer, cam, write_timeout_s=self.write_timeout_s)
    self._clients.add(client)

    # Immediately burst cached GOP so Android MediaCodec renders in <50 ms
    gop = self.gop_caches[cam].get_gop()
    latest_telem = self._build_latest_telemetry_ws_frame(cam)
    client.schedule_gop_burst(gop, trailing_telemetry_frame=latest_telem)

    writer_task = asyncio.create_task(client.writer_loop())
    frag_opcode: int | None = None
    frag_chunks: list[bytes] = []
    frag_size = 0

    try:
      while not client.closed:
        try:
          frame = await read_ws_frame(reader)
        except ValueError:
          client.enqueue_control(encode_ws_close(1009, "Message too big"))
          break

        if frame is None:
          break

        fin, opcode, payload = frame

        # Control frames (RFC-6455 Section 5.5) may be interleaved anywhere
        if opcode == WS_OP_PING:
          client.enqueue_control(encode_ws_frame(WS_OP_PONG, payload[:125]))
          continue
        if opcode == WS_OP_PONG:
          continue
        if opcode == WS_OP_CLOSE:
          client.enqueue_control(encode_ws_close(1000, ""))
          await asyncio.sleep(0.01)
          break

        # Data frames (support fragmented messages cleanly)
        if opcode in (WS_OP_TEXT, WS_OP_BINARY):
          if fin:
            msg_opcode = opcode
            msg_payload = payload
          else:
            frag_opcode = opcode
            frag_chunks = [payload]
            frag_size = len(payload)
            continue
        elif opcode == WS_OP_CONTINUATION:
          if frag_opcode is None:
            continue
          frag_size += len(payload)
          if frag_size > MAX_WS_INCOMING_BYTES:
            client.enqueue_control(encode_ws_close(1009, "Message too big"))
            await asyncio.sleep(0.01)
            break
          frag_chunks.append(payload)
          if not fin:
            continue
          msg_opcode = frag_opcode
          msg_payload = b"".join(frag_chunks)
          frag_opcode = None
          frag_chunks.clear()
          frag_size = 0
        else:
          continue

        if msg_opcode == WS_OP_TEXT:
          self._handle_client_text(client, msg_payload)
    except (asyncio.CancelledError, ConnectionError, OSError):
      pass
    finally:
      client.close()
      self._clients.discard(client)
      writer_task.cancel()
      with contextlib.suppress(asyncio.CancelledError, Exception):
        await writer_task

  def _handle_client_text(self, client: ArWsClient, payload: bytes) -> None:
    try:
      msg = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
      return
    if not isinstance(msg, dict):
      return

    cmd = msg.get("cmd")
    if cmd == "ping":
      reply = {"type": "pong", "t": msg.get("t")}
      client.enqueue_control(encode_ws_frame(WS_OP_TEXT, _json_dumps_bytes(reply)))
      return

    if cmd == "tbox_assist":
      parsed = parse_tbox_assist_message(msg)
      if parsed is None:
        return
      self._last_tbox_assist = parsed
      write_tbox_assist(parsed, path=self.tbox_assist_path)
      ack = {
        "type": "tbox_assist_ack",
        "seq": parsed.seq,
        "advisoryReason": parsed.advisory_reason,
        "speedCapMps": round(parsed.recommended_speed_cap_mps, 3),
      }
      client.enqueue_control(encode_ws_frame(WS_OP_TEXT, _json_dumps_bytes(ack)))
      return

    if cmd == "set_camera":
      new_cam = msg.get("cam")
      if not isinstance(new_cam, str) or new_cam not in CAMERAS:
        err = {"type": "error", "error": "invalid_camera", "cam": new_cam}
        client.enqueue_control(encode_ws_frame(WS_OP_TEXT, _json_dumps_bytes(err)))
        return

      client.cam = new_cam
      switched = encode_ws_frame(
        WS_OP_TEXT,
        _json_dumps_bytes({"type": "camera_switched", "cam": new_cam}),
      )
      gop = self.gop_caches[new_cam].get_gop()
      latest_telem = self._build_latest_telemetry_ws_frame(new_cam)
      client.schedule_gop_burst(
        gop,
        prefix_control_frames=[switched],
        trailing_telemetry_frame=latest_telem,
      )
