"""
Non-blocking Unix datagram IPC helpers for Mando ECS & Hyundai cluster chimes:
  - TX CAN frames -> `card.py`:
      * Mando ECS RAM frames (`0x670..0x674`, bus 0, 8 bytes)
      * Hyundai `LFAHDA_MFC` `HDA_Chime` frames (`0x485`, bus 0, 4 bytes, strictly `00/80 00 00 00`)
  - Voice commands from `ecs_voiced` -> `mando_ecsd`
  - Spoken confirmation clip requests from `mando_ecsd` / `ecs_voiced` -> `soundd.py`
"""
from __future__ import annotations

import json
import os
import select
import socket
import struct

from openpilot.sunnypilot.mando_ecs.protocol import CAN_CAL_TX_ALL_IDS

ECS_TX_SOCK_PATH = "/tmp/mando_ecs_tx.sock"
ECS_CMD_SOCK_PATH = "/tmp/mando_ecs_cmd.sock"
ECS_SOUND_SOCK_PATH = "/tmp/mando_ecs_sound.sock"
ECS_UI_SOCK_PATH = "/tmp/mando_ecs_ui.sock"

CAN_HDA_CHIME_TX_ID = 0x485
HDA_CHIME_FRAME_OFF = b"\x00\x00\x00\x00"
HDA_CHIME_FRAME_ON = b"\x80\x00\x00\x00"
HDA_CHIME_ALLOWED_PAYLOADS = frozenset((HDA_CHIME_FRAME_OFF, HDA_CHIME_FRAME_ON))

_FRAME_STRUCT = struct.Struct("<HB8s")        # uint16 addr, uint8 bus, 8-byte data (Mando ECS 0x670..0x674)
_CHIME_FRAME_STRUCT = struct.Struct("<HB4s")  # uint16 addr, uint8 bus, 4-byte data (LFAHDA_MFC 0x485)
_FRAME_SIZE = _FRAME_STRUCT.size
_CHIME_FRAME_SIZE = _CHIME_FRAME_STRUCT.size
_FRAME_UNPACK = _FRAME_STRUCT.unpack
_CHIME_FRAME_UNPACK = _CHIME_FRAME_STRUCT.unpack
_FRAME_PACK = _FRAME_STRUCT.pack
_CHIME_FRAME_PACK = _CHIME_FRAME_STRUCT.pack

_HAS_AF_UNIX = hasattr(socket, "AF_UNIX")
_HAS_POLL = hasattr(select, "poll")
_TX_SOCK: socket.socket | None = None
_TX_SOCK_PID: int = -1


def _make_dgram_server(path: str) -> socket.socket | None:
  if not _HAS_AF_UNIX:
    return None
  try:
    if os.path.exists(path):
      os.unlink(path)
  except OSError:
    pass
  sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
  sock.setblocking(False)
  sock.bind(path)
  return sock


def _make_poller(sock: socket.socket | None):
  if sock is None or not _HAS_POLL:
    return None
  poller = select.poll()
  poller.register(sock.fileno(), select.POLLIN)
  return poller.poll


def _get_tx_sock() -> socket.socket | None:
  global _TX_SOCK, _TX_SOCK_PID
  if not _HAS_AF_UNIX:
    return None
  pid = os.getpid()
  sock = _TX_SOCK
  if sock is None or _TX_SOCK_PID != pid:
    if sock is not None:
      try:
        sock.close()
      except OSError:
        pass
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.setblocking(False)
    _TX_SOCK = sock
    _TX_SOCK_PID = pid
  return sock


def _send_dgram(path: str, payload: bytes) -> bool:
  sock = _get_tx_sock()
  if sock is None:
    return False
  try:
    sock.sendto(payload, path)
    return True
  except OSError:
    return False


class EcsCanTxReceiver:
  """Owned by `card.py`; drains validated Mando ECS (`0x670..0x674`, 8B) and/or HDA_Chime (`0x485`, 4B) frames."""

  def __init__(
    self,
    path: str = ECS_TX_SOCK_PATH,
    *,
    allow_ecs_ram: bool = True,
    allow_hda_chime: bool = False,
  ):
    self.path = path
    self.allow_ecs_ram = bool(allow_ecs_ram)
    self.allow_hda_chime = bool(allow_hda_chime)
    self._sock = _make_dgram_server(path)
    self._poll = _make_poller(self._sock)
    self._recv = self._sock.recv if self._sock is not None else None

  def _decode_frame(self, raw: bytes) -> tuple[int, bytes, int] | None:
    n = len(raw)
    if self.allow_ecs_ram and n == _FRAME_SIZE:
      addr, bus, data = _FRAME_UNPACK(raw)
      if bus == 0 and addr in CAN_CAL_TX_ALL_IDS and len(data) == 8:
        return (addr, data, bus)
    elif self.allow_hda_chime and n == _CHIME_FRAME_SIZE:
      addr, bus, data = _CHIME_FRAME_UNPACK(raw)
      if bus == 0 and addr == CAN_HDA_CHIME_TX_ID and data in HDA_CHIME_ALLOWED_PAYLOADS:
        return (addr, data, bus)
    return None

  def drain(self, max_frames: int = 8) -> list[tuple[int, bytes, int]]:
    sock = self._sock
    if sock is None:
      return []
    poll = getattr(self, "_poll", None)
    if poll is not None and not poll(0):
      return []
    recv = getattr(self, "_recv", None) or sock.recv
    out: list[tuple[int, bytes, int]] = []
    decode = self._decode_frame
    for _ in range(max_frames):
      try:
        raw = recv(64)
      except (BlockingIOError, OSError):
        break
      frame = decode(raw)
      if frame is not None:
        out.append(frame)
    return out

  def drain_into(self, target: list[tuple[int, bytes, int]], max_frames: int = 8) -> int:
    sock = self._sock
    if sock is None:
      return 0
    poll = getattr(self, "_poll", None)
    if poll is not None and not poll(0):
      return 0
    recv = getattr(self, "_recv", None) or sock.recv
    decode = self._decode_frame
    added = 0
    for _ in range(max_frames):
      try:
        raw = recv(64)
      except (BlockingIOError, OSError):
        break
      frame = decode(raw)
      if frame is not None:
        target.append(frame)
        added += 1
    return added

  def close(self) -> None:
    self._poll = None
    self._recv = None
    if self._sock is not None:
      try:
        self._sock.close()
      except OSError:
        pass
      self._sock = None


def send_ecs_can_frame(addr: int, data: bytes, bus: int = 0, path: str = ECS_TX_SOCK_PATH) -> bool:
  if bus != 0 or addr not in CAN_CAL_TX_ALL_IDS or len(data) != 8:
    return False
  return _send_dgram(path, _FRAME_PACK(addr, bus, data))


def send_hda_chime_frame(active: bool, path: str = ECS_TX_SOCK_PATH) -> bool:
  data = HDA_CHIME_FRAME_ON if active else HDA_CHIME_FRAME_OFF
  return _send_dgram(path, _CHIME_FRAME_PACK(CAN_HDA_CHIME_TX_ID, 0, data))


class EcsJsonReceiver:
  def __init__(self, path: str):
    self.path = path
    self._sock = _make_dgram_server(path)
    self._poll = _make_poller(self._sock)
    self._recv = self._sock.recv if self._sock is not None else None

  def drain(self, max_msgs: int = 16) -> list[dict]:
    sock = self._sock
    if sock is None:
      return []
    poll = getattr(self, "_poll", None)
    if poll is not None and not poll(0):
      return []
    recv = getattr(self, "_recv", None) or sock.recv
    out: list[dict] = []
    for _ in range(max_msgs):
      try:
        raw = recv(4096)
      except (BlockingIOError, OSError):
        break
      try:
        obj = json.loads(raw.decode("utf-8"))
        if isinstance(obj, dict):
          out.append(obj)
      except Exception:
        continue
    return out

  def close(self) -> None:
    self._poll = None
    self._recv = None
    if self._sock is not None:
      try:
        self._sock.close()
      except OSError:
        pass
      self._sock = None


def send_ecs_command(payload: dict, path: str = ECS_CMD_SOCK_PATH) -> bool:
  return _send_dgram(path, json.dumps(payload).encode("utf-8"))


def send_ecs_sound_clip(clip_name: str, path: str = ECS_SOUND_SOCK_PATH) -> bool:
  if not clip_name:
    return False
  return _send_dgram(path, json.dumps({"clip": clip_name}).encode("utf-8"))


def send_ecs_ui_toast(
  title: str,
  subtitle: str = "",
  state: str = "confirmed",
  duration_s: float = 3.5,
  path: str = ECS_UI_SOCK_PATH,
) -> bool:
  if not title:
    return False
  payload = {
    "title": title,
    "subtitle": subtitle,
    "state": state,
    "duration_s": float(duration_s),
  }
  return _send_dgram(path, json.dumps(payload).encode("utf-8"))
