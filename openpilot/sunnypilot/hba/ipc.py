"""Lock-free atomic /dev/shm IPC between carstate/carcontroller and hbad.

Uses compact fixed-size structs written via temp-file + os.replace() in /dev/shm
so reads take <15 us with zero capnp schema changes and automatic staleness fail-safe.
"""
from __future__ import annotations

import os
import struct
import time
from dataclasses import dataclass

HBA_CAR_STATE_PATH = "/dev/shm/hba_car_state"
HBA_CMD_PATH = "/dev/shm/hba_cmd"

# Magic + version to reject torn/incompatible files
_CAR_MAGIC = b"HBAC"
_CMD_MAGIC = b"HBAO"
_VERSION = 1

# <4s B d B B B B B B (20 bytes)
_CAR_FMT = "<4sBdBBBBBB"
# <4s B d B B B f (20 bytes)
_CMD_FMT = "<4sBdBBBf"

CMD_PASSTHROUGH = 0
CMD_LOW_BEAM = 1
CMD_HIGH_BEAM = 2

STALE_TIMEOUT_S = 0.6


@dataclass(frozen=True)
class HbaCarStateMsg:
  mono_time: float
  hba_control_mode: bool
  headlamp_low: bool
  headlamp_high: bool
  headlamp_high_sw: bool
  stock_hba_state: int
  stock_hba_lamp: int


@dataclass(frozen=True)
class HbaCmdMsg:
  mono_time: float
  desired_state: int  # 0=passthrough, 1=force low, 2=force high
  mode: int  # 0=off, 1=veto_only, 2=supplement
  reason_code: int
  confidence: float


def _atomic_write(path: str, payload: bytes) -> None:
  tmp = f"{path}.{os.getpid()}.tmp"
  try:
    with open(tmp, "wb") as f:
      f.write(payload)
    os.replace(tmp, path)
  except OSError:
    try:
      os.unlink(tmp)
    except OSError:
      pass


def write_hba_car_state(
  hba_control_mode: bool,
  headlamp_low: bool,
  headlamp_high: bool,
  headlamp_high_sw: bool,
  stock_hba_state: int,
  stock_hba_lamp: int,
  path: str = HBA_CAR_STATE_PATH,
  mono_time: float | None = None,
) -> None:
  t = time.monotonic() if mono_time is None else mono_time
  payload = struct.pack(
    _CAR_FMT,
    _CAR_MAGIC,
    _VERSION,
    float(t),
    1 if hba_control_mode else 0,
    1 if headlamp_low else 0,
    1 if headlamp_high else 0,
    1 if headlamp_high_sw else 0,
    int(stock_hba_state) & 0xFF,
    int(stock_hba_lamp) & 0xFF,
  )
  _atomic_write(path, payload)


def read_hba_car_state(
  path: str = HBA_CAR_STATE_PATH,
  now: float | None = None,
  max_age_s: float = STALE_TIMEOUT_S,
) -> HbaCarStateMsg | None:
  try:
    with open(path, "rb") as f:
      raw = f.read(struct.calcsize(_CAR_FMT))
    if len(raw) != struct.calcsize(_CAR_FMT):
      return None
    magic, ver, t, mode, low, high, sw, stock_state, stock_lamp = struct.unpack(_CAR_FMT, raw)
    if magic != _CAR_MAGIC or ver != _VERSION:
      return None
    cur = time.monotonic() if now is None else now
    if cur - t > max_age_s or t - cur > 1.0:
      return None
    return HbaCarStateMsg(
      mono_time=t,
      hba_control_mode=bool(mode),
      headlamp_low=bool(low),
      headlamp_high=bool(high),
      headlamp_high_sw=bool(sw),
      stock_hba_state=stock_state,
      stock_hba_lamp=stock_lamp,
    )
  except OSError:
    return None


def write_hba_cmd(
  desired_state: int,
  mode: int,
  reason_code: int = 0,
  confidence: float = 1.0,
  path: str = HBA_CMD_PATH,
  mono_time: float | None = None,
) -> None:
  t = time.monotonic() if mono_time is None else mono_time
  payload = struct.pack(
    _CMD_FMT,
    _CMD_MAGIC,
    _VERSION,
    float(t),
    int(desired_state) & 0xFF,
    int(mode) & 0xFF,
    int(reason_code) & 0xFF,
    float(confidence),
  )
  _atomic_write(path, payload)


def read_hba_cmd(
  path: str = HBA_CMD_PATH,
  now: float | None = None,
  max_age_s: float = STALE_TIMEOUT_S,
) -> HbaCmdMsg | None:
  try:
    with open(path, "rb") as f:
      raw = f.read(struct.calcsize(_CMD_FMT))
    if len(raw) != struct.calcsize(_CMD_FMT):
      return None
    magic, ver, t, desired, mode, reason, conf = struct.unpack(_CMD_FMT, raw)
    if magic != _CMD_MAGIC or ver != _VERSION:
      return None
    cur = time.monotonic() if now is None else now
    if cur - t > max_age_s or t - cur > 1.0:
      return None
    return HbaCmdMsg(
      mono_time=t,
      desired_state=desired,
      mode=mode,
      reason_code=reason,
      confidence=conf,
    )
  except OSError:
    return None
