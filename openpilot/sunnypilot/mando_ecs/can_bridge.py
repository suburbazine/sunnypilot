"""
Non-blocking Unix datagram IPC helpers for Mando ECS:
  - TX CAN frames from `mando_ecsd` -> `card.py` (strictly validated 0x670..0x674, bus 0, 8 bytes)
  - Voice commands from `ecs_voiced` -> `mando_ecsd`
  - Spoken confirmation clip requests from `mando_ecsd` / `ecs_voiced` -> `soundd.py`
"""
from __future__ import annotations

import json
import os
import socket
import struct

from openpilot.sunnypilot.mando_ecs.protocol import CAN_CAL_TX_ALL_IDS

ECS_TX_SOCK_PATH = "/tmp/mando_ecs_tx.sock"
ECS_CMD_SOCK_PATH = "/tmp/mando_ecs_cmd.sock"
ECS_SOUND_SOCK_PATH = "/tmp/mando_ecs_sound.sock"
ECS_UI_SOCK_PATH = "/tmp/mando_ecs_ui.sock"

_FRAME_STRUCT = struct.Struct("<HB8s")  # uint16 addr, uint8 bus, 8-byte data


def _make_dgram_server(path: str) -> socket.socket | None:
  if not hasattr(socket, "AF_UNIX"):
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


def _send_dgram(path: str, payload: bytes) -> bool:
  if not hasattr(socket, "AF_UNIX") or not os.path.exists(path):
    return False
  sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
  try:
    sock.setblocking(False)
    sock.sendto(payload, path)
    return True
  except OSError:
    return False
  finally:
    sock.close()


class EcsCanTxReceiver:
  """Owned by `card.py`; drains up to `max_frames` validated 0x670..0x674 frames per 10ms tick."""

  def __init__(self, path: str = ECS_TX_SOCK_PATH):
    self.path = path
    self._sock = _make_dgram_server(path)

  def drain(self, max_frames: int = 5) -> list[tuple[int, bytes, int]]:
    if self._sock is None:
      return []
    out: list[tuple[int, bytes, int]] = []
    for _ in range(max_frames):
      try:
        raw = self._sock.recv(64)
      except BlockingIOError:
        break
      except OSError:
        break
      if len(raw) != _FRAME_STRUCT.size:
        continue
      addr, bus, data = _FRAME_STRUCT.unpack(raw)
      if bus == 0 and addr in CAN_CAL_TX_ALL_IDS and len(data) == 8:
        out.append((addr, data, bus))
    return out

  def close(self) -> None:
    if self._sock is not None:
      try:
        self._sock.close()
      except OSError:
        pass
      self._sock = None


def send_ecs_can_frame(addr: int, data: bytes, bus: int = 0, path: str = ECS_TX_SOCK_PATH) -> bool:
  if bus != 0 or addr not in CAN_CAL_TX_ALL_IDS or len(data) != 8:
    return False
  return _send_dgram(path, _FRAME_STRUCT.pack(addr, bus, data))


class EcsJsonReceiver:
  def __init__(self, path: str):
    self.path = path
    self._sock = _make_dgram_server(path)

  def drain(self, max_msgs: int = 16) -> list[dict]:
    if self._sock is None:
      return []
    out: list[dict] = []
    for _ in range(max_msgs):
      try:
        raw = self._sock.recv(4096)
      except BlockingIOError:
        break
      except OSError:
        break
      try:
        obj = json.loads(raw.decode("utf-8"))
        if isinstance(obj, dict):
          out.append(obj)
      except Exception:
        continue
    return out

  def close(self) -> None:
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
