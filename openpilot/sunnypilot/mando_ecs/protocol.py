"""
Pure-Python Mando SDC ECS Direct C-CAN protocol, verified Supplier-ID RAM map registry,
4-mode closed-loop telemetry auto-tuner (faithful port of Module Master Ecs10Tuner),
live Smart-Tuner stiffness/balance trims, voice command parser, and Module Master
bus contention monitor.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from enum import StrEnum
import math
import re
from typing import Sequence

import numpy as np

# Direct C-CAN Factory ECS ECU RAM Protocol (Bus 0 on Comma C4, 500 kbps)
CAN_DAMPER_STATUS_ID = 0x167
CAN_CAL_TX_CMD_ID = 0x670
CAN_CAL_TX_DATA_IDS = (0x671, 0x672, 0x673, 0x674)
CAN_CAL_TX_ALL_IDS = frozenset((CAN_CAL_TX_CMD_ID, *CAN_CAL_TX_DATA_IDS))
CAN_CAL_RX_ACK_ID = 0x675
CAN_CAL_RX_DATA_IDS = (0x676, 0x677, 0x678, 0x679)

CAN_HANDSHAKE_PING = bytes([0x11] * 8)
CAN_HANDSHAKE_UNLOCK = bytes([0xFF] * 8)
CAN_HANDSHAKE_WRITE_EN = bytes([0x22] * 8)

DEFAULT_RIDE_SPEEDS_KMH = (3, 5, 40, 60, 100, 120, 160, 200)
DEFAULT_HANDLING_SPEEDS_KMH = (40, 80, 100, 120, 160)


@dataclass(frozen=True)
class CanRamTableSpec:
  key: str
  name: str
  table_id: int
  base_addr: int
  length: int
  is_speed_axis: bool = False


@dataclass(frozen=True)
class EcsAddressMap:
  supplier_id: str
  description: str
  tables: tuple[CanRamTableSpec, ...]
  expected_ride_speeds: tuple[int, ...] = DEFAULT_RIDE_SPEEDS_KMH
  expected_handling_speeds: tuple[int, ...] = DEFAULT_HANDLING_SPEEDS_KMH

  @property
  def ride_speed_spec(self) -> CanRamTableSpec:
    return next(t for t in self.tables if t.key == "R_S")

  @property
  def handling_speed_spec(self) -> CanRamTableSpec:
    return next(t for t in self.tables if t.key == "H_S")

  @property
  def total_bytes(self) -> int:
    return sum(t.length for t in self.tables)


# Verified HKG Mando ECS RAM maps (ascending 16-bit RAM address order).
# Never blind-write unknown ECUs: probe reads R_S + H_S first and requires an exact match.
CK_18425_TABLES: tuple[CanRamTableSpec, ...] = (
  CanRamTableSpec("H_S", "Handling Speed Axis (km/h)", 0x03, 0x31E0, 5, True),
  CanRamTableSpec("R_S", "Ride Speed Axis (km/h)", 0x00, 0x33D0, 8, True),
  CanRamTableSpec("H_R_Roll", "Handling Rear Roll (5R+5C)", 0x08, 0x5460, 10),
  CanRamTableSpec("H_R_Dive", "Handling Rear Dive (5R+5C)", 0x09, 0x546C, 10),
  CanRamTableSpec("H_R_Squat", "Handling Rear Squat (5R+5C)", 0x0A, 0x5478, 10),
  CanRamTableSpec("H_R_Yaw", "Handling Rear Yaw (5R+5C)", 0x0B, 0x5484, 10),
  CanRamTableSpec("H_F_Roll", "Handling Front Roll (5R+5C)", 0x04, 0x5490, 10),
  CanRamTableSpec("H_F_Dive", "Handling Front Dive (5R+5C)", 0x05, 0x549C, 10),
  CanRamTableSpec("H_F_Squat", "Handling Front Squat (5R+5C)", 0x06, 0x54A8, 10),
  CanRamTableSpec("H_F_Yaw", "Handling Front Yaw (5R+5C)", 0x07, 0x54B4, 10),
  CanRamTableSpec("R_R", "Ride Rear (8R+8C)", 0x02, 0x5758, 16),
  CanRamTableSpec("R_F", "Ride Front (8R+8C)", 0x01, 0x5768, 16),
)

ECS_ADDRESS_MAPS: dict[str, EcsAddressMap] = {
  "CK 18425": EcsAddressMap(
    supplier_id="CK 18425",
    description="Kia Stinger 3.3T AWD (95610-J5100)",
    tables=CK_18425_TABLES,
  ),
}


class AutoTuneTargetMode(StrEnum):
  MAX_COMFORT = "comfort_anti_harsh"
  ADAPTIVE_GT = "adaptive_gt"
  CANYON = "canyon_neutral"
  TRACK = "track_platform"
  STOCK = "stock"

  @property
  def sound_clip(self) -> str:
    return {
      AutoTuneTargetMode.MAX_COMFORT: "max_comfort",
      AutoTuneTargetMode.ADAPTIVE_GT: "adaptive_gt",
      AutoTuneTargetMode.CANYON: "canyon",
      AutoTuneTargetMode.TRACK: "track",
      AutoTuneTargetMode.STOCK: "stock",
    }[self]

  @property
  def label(self) -> str:
    return {
      AutoTuneTargetMode.MAX_COMFORT: "Max Comfort",
      AutoTuneTargetMode.ADAPTIVE_GT: "Adaptive GT",
      AutoTuneTargetMode.CANYON: "Canyon",
      AutoTuneTargetMode.TRACK: "Track",
      AutoTuneTargetMode.STOCK: "Stock",
    }[self]

  @classmethod
  def from_id(cls, raw: str | None, default: AutoTuneTargetMode = MAX_COMFORT) -> AutoTuneTargetMode:
    if not raw:
      return default
    norm = raw.strip().lower()
    for m in cls:
      if m.value == norm or m.name.lower() == norm:
        return m
    return default


def clamp_int(v: int, lo: int, hi: int) -> int:
  return lo if v < lo else hi if v > hi else v


def pct_to_raw_byte(pct: int) -> int:
  """Exact Mando ECS10 formula: (int)(pct * 1.27) clamped to 0..127."""
  return clamp_int(int(clamp_int(pct, 0, 100) * 1.27), 0, 127)


def raw_byte_to_pct(raw: int) -> int:
  return clamp_int(int(((raw & 0xFF) / 1.27) + 0.5), 0, 100)


@dataclass(frozen=True)
class EcsCalibration:
  id: str
  name: str
  ride_speed_kmh: tuple[int, ...] = DEFAULT_RIDE_SPEEDS_KMH
  ride_front_rebound_pct: tuple[int, ...] = (24,) * 8
  ride_front_comp_pct: tuple[int, ...] = (24,) * 8
  ride_rear_rebound_pct: tuple[int, ...] = (24,) * 8
  ride_rear_comp_pct: tuple[int, ...] = (24,) * 8
  handling_speed_kmh: tuple[int, ...] = DEFAULT_HANDLING_SPEEDS_KMH
  handling_front_rebound_pct: tuple[int, ...] = (24,) * 5
  handling_front_comp_pct: tuple[int, ...] = (24,) * 5
  handling_rear_rebound_pct: tuple[int, ...] = (24,) * 5
  handling_rear_comp_pct: tuple[int, ...] = (24,) * 5
  roll_bias_pct: int = 0
  dive_bias_pct: int = 0
  squat_bias_pct: int = 0
  yaw_bias_pct: int = 0

  @property
  def overall_stiffness_pct(self) -> int:
    vals = [
      sum(self.ride_front_rebound_pct) / len(self.ride_front_rebound_pct),
      sum(self.ride_front_comp_pct) / len(self.ride_front_comp_pct),
      sum(self.ride_rear_rebound_pct) / len(self.ride_rear_rebound_pct),
      sum(self.ride_rear_comp_pct) / len(self.ride_rear_comp_pct),
      sum(self.handling_front_rebound_pct) / len(self.handling_front_rebound_pct),
      sum(self.handling_front_comp_pct) / len(self.handling_front_comp_pct),
      sum(self.handling_rear_rebound_pct) / len(self.handling_rear_rebound_pct),
      sum(self.handling_rear_comp_pct) / len(self.handling_rear_comp_pct),
    ]
    return int(round(sum(vals) / len(vals)))


@dataclass(frozen=True)
class UserTrimOffsets:
  """Live driver stiffness & balance offsets (Smart-Tuner voice trims)."""
  overall_pct: int = 0
  front_pct: int = 0
  rear_pct: int = 0
  rebound_pct: int = 0
  comp_pct: int = 0
  roll_bias_pct: int = 0
  dive_bias_pct: int = 0
  squat_bias_pct: int = 0
  yaw_bias_pct: int = 0

  def is_zero(self) -> bool:
    return (
      self.overall_pct == 0 and self.front_pct == 0 and self.rear_pct == 0
      and self.rebound_pct == 0 and self.comp_pct == 0
      and self.roll_bias_pct == 0 and self.dive_bias_pct == 0
      and self.squat_bias_pct == 0 and self.yaw_bias_pct == 0
    )

  def apply_to(self, cal: EcsCalibration) -> EcsCalibration:
    if self.is_zero():
      return cal
    def shift(vals: tuple[int, ...], delta: int) -> tuple[int, ...]:
      return tuple(clamp_int(v + delta, 0, 100) for v in vals)
    return replace(
      cal,
      ride_front_rebound_pct=shift(cal.ride_front_rebound_pct, self.overall_pct + self.front_pct + self.rebound_pct),
      ride_front_comp_pct=shift(cal.ride_front_comp_pct, self.overall_pct + self.front_pct + self.comp_pct),
      ride_rear_rebound_pct=shift(cal.ride_rear_rebound_pct, self.overall_pct + self.rear_pct + self.rebound_pct),
      ride_rear_comp_pct=shift(cal.ride_rear_comp_pct, self.overall_pct + self.rear_pct + self.comp_pct),
      handling_front_rebound_pct=shift(cal.handling_front_rebound_pct, self.overall_pct + self.front_pct + self.rebound_pct),
      handling_front_comp_pct=shift(cal.handling_front_comp_pct, self.overall_pct + self.front_pct + self.comp_pct),
      handling_rear_rebound_pct=shift(cal.handling_rear_rebound_pct, self.overall_pct + self.rear_pct + self.rebound_pct),
      handling_rear_comp_pct=shift(cal.handling_rear_comp_pct, self.overall_pct + self.rear_pct + self.comp_pct),
      roll_bias_pct=clamp_int(cal.roll_bias_pct + self.roll_bias_pct, -20, 25),
      dive_bias_pct=clamp_int(cal.dive_bias_pct + self.dive_bias_pct, -20, 25),
      squat_bias_pct=clamp_int(cal.squat_bias_pct + self.squat_bias_pct, -20, 25),
      yaw_bias_pct=clamp_int(cal.yaw_bias_pct + self.yaw_bias_pct, -20, 25),
    )

  def add(
    self,
    overall: int = 0,
    front: int = 0,
    rear: int = 0,
    rebound: int = 0,
    comp: int = 0,
    roll_bias: int = 0,
    dive_bias: int = 0,
    squat_bias: int = 0,
    yaw_bias: int = 0,
  ) -> UserTrimOffsets:
    return UserTrimOffsets(
      overall_pct=clamp_int(self.overall_pct + overall, -30, 30),
      front_pct=clamp_int(self.front_pct + front, -25, 25),
      rear_pct=clamp_int(self.rear_pct + rear, -25, 25),
      rebound_pct=clamp_int(self.rebound_pct + rebound, -25, 25),
      comp_pct=clamp_int(self.comp_pct + comp, -25, 25),
      roll_bias_pct=clamp_int(self.roll_bias_pct + roll_bias, -20, 25),
      dive_bias_pct=clamp_int(self.dive_bias_pct + dive_bias, -20, 25),
      squat_bias_pct=clamp_int(self.squat_bias_pct + squat_bias, -20, 25),
      yaw_bias_pct=clamp_int(self.yaw_bias_pct + yaw_bias, -20, 25),
    )

  def to_dict(self) -> dict[str, int]:
    return {
      "overall_pct": self.overall_pct,
      "front_pct": self.front_pct,
      "rear_pct": self.rear_pct,
      "rebound_pct": self.rebound_pct,
      "comp_pct": self.comp_pct,
      "roll_bias_pct": self.roll_bias_pct,
      "dive_bias_pct": self.dive_bias_pct,
      "squat_bias_pct": self.squat_bias_pct,
      "yaw_bias_pct": self.yaw_bias_pct,
    }

  @classmethod
  def from_dict(cls, d: dict | None) -> UserTrimOffsets:
    if not isinstance(d, dict):
      return cls()
    return cls(
      overall_pct=clamp_int(int(d.get("overall_pct", 0)), -30, 30),
      front_pct=clamp_int(int(d.get("front_pct", 0)), -25, 25),
      rear_pct=clamp_int(int(d.get("rear_pct", 0)), -25, 25),
      rebound_pct=clamp_int(int(d.get("rebound_pct", 0)), -25, 25),
      comp_pct=clamp_int(int(d.get("comp_pct", 0)), -25, 25),
      roll_bias_pct=clamp_int(int(d.get("roll_bias_pct", 0)), -20, 25),
      dive_bias_pct=clamp_int(int(d.get("dive_bias_pct", 0)), -20, 25),
      squat_bias_pct=clamp_int(int(d.get("squat_bias_pct", 0)), -20, 25),
      yaw_bias_pct=clamp_int(int(d.get("yaw_bias_pct", 0)), -20, 25),
    )


# Exact Module Master baselines from Ecs10Tuner.kt
AUTOTUNE_COMFORT_BASELINE = EcsCalibration(
  id="autotune-comfort-baseline",
  name="Max Comfort Baseline (Near-Zero Comp / 10% Reb)",
  ride_front_rebound_pct=(10, 10, 10, 10, 11, 11, 12, 13),
  ride_front_comp_pct=(1, 1, 2, 2, 3, 3, 4, 5),
  ride_rear_rebound_pct=(10, 10, 10, 10, 11, 11, 12, 13),
  ride_rear_comp_pct=(1, 1, 2, 2, 3, 3, 4, 5),
  handling_front_rebound_pct=(10, 11, 12, 14, 16),
  handling_front_comp_pct=(3, 4, 5, 6, 8),
  handling_rear_rebound_pct=(10, 11, 12, 14, 16),
  handling_rear_comp_pct=(3, 4, 5, 6, 8),
)

AUTOTUNE_ADAPTIVE_GT_BASELINE = EcsCalibration(
  id="stage-3",
  name="Adaptive GT Baseline (Stage 3 GT Plush)",
  ride_front_rebound_pct=(22, 22, 26, 30, 34, 36, 40, 42),
  ride_front_comp_pct=(18, 18, 22, 26, 28, 30, 34, 36),
  ride_rear_rebound_pct=(22, 22, 26, 30, 36, 38, 42, 44),
  ride_rear_comp_pct=(18, 18, 22, 26, 28, 30, 34, 36),
  handling_front_rebound_pct=(28, 30, 32, 35, 38),
  handling_front_comp_pct=(26, 28, 30, 32, 35),
  handling_rear_rebound_pct=(28, 30, 34, 36, 40),
  handling_rear_comp_pct=(26, 28, 30, 32, 35),
)

AUTOTUNE_CANYON_BASELINE = EcsCalibration(
  id="autotune-canyon-baseline",
  name="Canyon Baseline (Supple Straight / Anti-Roll)",
  ride_front_rebound_pct=(24, 24, 28, 32, 36, 40, 44, 48),
  ride_front_comp_pct=(16, 16, 20, 24, 28, 32, 34, 38),
  ride_rear_rebound_pct=(24, 24, 30, 34, 38, 42, 46, 50),
  ride_rear_comp_pct=(16, 16, 20, 24, 28, 32, 36, 40),
  handling_front_rebound_pct=(62, 66, 70, 74, 78),
  handling_front_comp_pct=(56, 60, 64, 68, 72),
  handling_rear_rebound_pct=(64, 68, 72, 76, 80),
  handling_rear_comp_pct=(56, 60, 64, 68, 72),
  roll_bias_pct=12,
  dive_bias_pct=6,
  squat_bias_pct=4,
  yaw_bias_pct=5,
)

AUTOTUNE_TRACK_BASELINE = EcsCalibration(
  id="autotune-track-baseline",
  name="Track Baseline (Max Stiffness / Split Comp-Reb)",
  ride_front_rebound_pct=(88, 90, 92, 95, 97, 98, 99, 100),
  ride_front_comp_pct=(68, 70, 72, 75, 78, 80, 82, 84),
  ride_rear_rebound_pct=(90, 92, 94, 96, 98, 99, 100, 100),
  ride_rear_comp_pct=(70, 72, 74, 76, 78, 80, 82, 84),
  handling_front_rebound_pct=(94, 96, 98, 100, 100),
  handling_front_comp_pct=(76, 78, 80, 82, 84),
  handling_rear_rebound_pct=(95, 97, 99, 100, 100),
  handling_rear_comp_pct=(76, 78, 80, 82, 84),
  roll_bias_pct=12,
  dive_bias_pct=10,
  squat_bias_pct=8,
  yaw_bias_pct=6,
)

OEM_COMFORT_FALLBACK = EcsCalibration(
  id="oem-comfort",
  name="OEM Comfort (Factory 24%)",
)


def baseline_for_mode(mode: AutoTuneTargetMode, trims: UserTrimOffsets | None = None) -> EcsCalibration:
  base = {
    AutoTuneTargetMode.MAX_COMFORT: AUTOTUNE_COMFORT_BASELINE,
    AutoTuneTargetMode.ADAPTIVE_GT: AUTOTUNE_ADAPTIVE_GT_BASELINE,
    AutoTuneTargetMode.CANYON: AUTOTUNE_CANYON_BASELINE,
    AutoTuneTargetMode.TRACK: AUTOTUNE_TRACK_BASELINE,
    AutoTuneTargetMode.STOCK: OEM_COMFORT_FALLBACK,
  }[mode]
  if mode == AutoTuneTargetMode.STOCK or trims is None:
    return base
  return trims.apply_to(base)


def compile_12_table_bytes(cal: EcsCalibration) -> dict[int, bytes]:
  """Compiles the 12 logical table payloads matching Ecs10Tuner.compile12MemoryTables."""
  out: dict[int, bytes] = {}
  out[0x00] = bytes(clamp_int(v, 0, 255) for v in cal.ride_speed_kmh[:8])
  out[0x01] = bytes(pct_to_raw_byte(v) for v in cal.ride_front_rebound_pct[:8]) + \
              bytes(pct_to_raw_byte(v) for v in cal.ride_front_comp_pct[:8])
  out[0x02] = bytes(pct_to_raw_byte(v) for v in cal.ride_rear_rebound_pct[:8]) + \
              bytes(pct_to_raw_byte(v) for v in cal.ride_rear_comp_pct[:8])
  out[0x03] = bytes(clamp_int(v, 0, 255) for v in cal.handling_speed_kmh[:5])

  front_biases = (cal.roll_bias_pct, cal.dive_bias_pct, int(cal.squat_bias_pct / 2), cal.yaw_bias_pct)
  for sub, bias in enumerate(front_biases):
    reb = bytes(pct_to_raw_byte(clamp_int(v + bias, 0, 100)) for v in cal.handling_front_rebound_pct[:5])
    cmp = bytes(pct_to_raw_byte(clamp_int(v + bias, 0, 100)) for v in cal.handling_front_comp_pct[:5])
    out[0x04 + sub] = reb + cmp

  rear_biases = (cal.roll_bias_pct, int(cal.dive_bias_pct / 2), cal.squat_bias_pct, cal.yaw_bias_pct)
  for sub, bias in enumerate(rear_biases):
    reb = bytes(pct_to_raw_byte(clamp_int(v + bias, 0, 100)) for v in cal.handling_rear_rebound_pct[:5])
    cmp = bytes(pct_to_raw_byte(clamp_int(v + bias, 0, 100)) for v in cal.handling_rear_comp_pct[:5])
    out[0x08 + sub] = reb + cmp

  return out


def compile_direct_can_ram_entries(
  cal: EcsCalibration,
  addr_map: EcsAddressMap = ECS_ADDRESS_MAPS["CK 18425"],
) -> list[tuple[int, int]]:
  """Returns all 125 (addr16, byte_val) pairs in strictly ascending RAM address order."""
  tables = compile_12_table_bytes(cal)
  entries: list[tuple[int, int]] = []
  for spec in addr_map.tables:
    payload = tables[spec.table_id]
    for i in range(spec.length):
      entries.append((spec.base_addr + i, payload[i]))
  return entries


def build_can_write_burst(entries: Sequence[tuple[int, int]], next_byte_after_chunk: int = 0x00) -> list[tuple[int, bytes]]:
  """Builds 0x671..0x674 data frames + 0x670 trigger frame for 1..8 RAM entries."""
  if not (1 <= len(entries) <= 8):
    raise ValueError(f"Direct CAN write burst requires 1..8 entries (got {len(entries)})")
  frames: list[tuple[int, bytes]] = []
  num_data_frames = (len(entries) + 1) // 2
  for f in range(num_data_frames):
    buf = bytearray([0x55] * 8)
    for slot in range(2):
      idx = f * 2 + slot
      if idx >= len(entries):
        break
      addr, v0 = entries[idx]
      v1 = entries[idx + 1][1] if (idx + 1) < len(entries) else next_byte_after_chunk
      off = slot * 4
      buf[off] = addr & 0xFF
      buf[off + 1] = (addr >> 8) & 0xFF
      buf[off + 2] = v0 & 0xFF
      buf[off + 3] = v1 & 0xFF
    frames.append((CAN_CAL_TX_DATA_IDS[f], bytes(buf)))
  cmd = bytearray([0x55] * 8)
  cmd[0] = 0x11
  cmd[1] = 0x20 + len(entries) - 1
  frames.append((CAN_CAL_TX_CMD_ID, bytes(cmd)))
  return frames


def build_can_read_burst(addrs: Sequence[int]) -> list[tuple[int, bytes]]:
  """Builds 0x671..0x674 address frames + 0x670 trigger frame for 1..16 RAM addresses."""
  if not (1 <= len(addrs) <= 16):
    raise ValueError(f"Direct CAN read burst requires 1..16 addresses (got {len(addrs)})")
  frames: list[tuple[int, bytes]] = []
  num_data_frames = (len(addrs) + 3) // 4
  for f in range(num_data_frames):
    buf = bytearray([0x55] * 8)
    for slot in range(4):
      idx = f * 4 + slot
      if idx >= len(addrs):
        break
      addr = addrs[idx]
      buf[slot * 2] = addr & 0xFF
      buf[slot * 2 + 1] = (addr >> 8) & 0xFF
    frames.append((CAN_CAL_TX_DATA_IDS[f], bytes(buf)))
  cmd = bytearray([0x55] * 8)
  cmd[0] = 0x11
  cmd[1] = 0x10 + len(addrs) - 1
  frames.append((CAN_CAL_TX_CMD_ID, bytes(cmd)))
  return frames


def decode_can_read_reply(addrs: Sequence[int], reply_frames: dict[int, bytes]) -> dict[int, int]:
  """Extracts {addr: byte_val} from 0x676..0x679 reply frames."""
  out: dict[int, int] = {}
  for i, addr in enumerate(addrs):
    fid = CAN_CAL_RX_DATA_IDS[i // 4]
    data = reply_frames.get(fid)
    if data is None:
      continue
    off = (i % 4) * 2
    if off < len(data):
      out[addr] = data[off]
  return out


def verify_speed_axes_match(ram_bytes: dict[int, int], addr_map: EcsAddressMap) -> bool:
  """Read-only hardware fingerprint safety check before any RAM write."""
  rs = addr_map.ride_speed_spec
  hs = addr_map.handling_speed_spec
  got_rs = tuple(ram_bytes.get(rs.base_addr + i, -1) for i in range(rs.length))
  got_hs = tuple(ram_bytes.get(hs.base_addr + i, -1) for i in range(hs.length))
  return got_rs == addr_map.expected_ride_speeds and got_hs == addr_map.expected_handling_speeds


def max_table_delta_pct(a: EcsCalibration, b: EcsCalibration) -> int:
  deltas = [
    abs(a.roll_bias_pct - b.roll_bias_pct),
    abs(a.dive_bias_pct - b.dive_bias_pct),
    abs(a.squat_bias_pct - b.squat_bias_pct),
    abs(a.yaw_bias_pct - b.yaw_bias_pct),
  ]
  for l1, l2 in (
    (a.ride_front_rebound_pct, b.ride_front_rebound_pct),
    (a.ride_front_comp_pct, b.ride_front_comp_pct),
    (a.ride_rear_rebound_pct, b.ride_rear_rebound_pct),
    (a.ride_rear_comp_pct, b.ride_rear_comp_pct),
    (a.handling_front_rebound_pct, b.handling_front_rebound_pct),
    (a.handling_front_comp_pct, b.handling_front_comp_pct),
    (a.handling_rear_rebound_pct, b.handling_rear_rebound_pct),
    (a.handling_rear_comp_pct, b.handling_rear_comp_pct),
  ):
    for x, y in zip(l1, l2, strict=False):
      deltas.append(abs(x - y))
  return max(deltas) if deltas else 0


# ------------------------------------------------------------------ Closed-Loop Telemetry Auto-Tuner

@dataclass
class TelemetrySample:
  speed_kmh: float = 0.0
  accel_lat_g: float = 0.0
  accel_long_g: float = 0.0
  vertical_heave_g: float = 0.0
  yaw_rate_deg_s: float = 0.0
  pitch_rate_deg_s: float = 0.0
  roll_rate_deg_s: float = 0.0
  steer_angle_deg: float = 0.0
  steer_rate_deg_s: float = 0.0
  brake_psi: float = 0.0
  pedal_pct: float = 0.0
  rear_slip_pct: float = 0.0
  wheel_ripple_kmh: float = 0.0
  tcs_or_esp_active: bool = False


@dataclass
class AutoTuneState:
  target_mode: AutoTuneTargetMode = AutoTuneTargetMode.MAX_COMFORT
  sample_count: int = 0
  adjust_count: int = 0
  heave_bounce_g: float = 0.0
  road_harshness_g: float = 0.0
  last_action_summary: str = "Idle"


def nearest_speed_index(speed_kmh: float, breakpoints: Sequence[int]) -> int:
  if not breakpoints:
    return 0
  return min(range(len(breakpoints)), key=lambda i: abs(speed_kmh - breakpoints[i]))


def compute_expected_yaw_rate_deg_s(speed_kmh: float, steer_angle_deg: float) -> float:
  v_ms = max(0.0, speed_kmh) / 3.6
  if v_ms < 1.5:
    return 0.0
  road_wheel_deg = steer_angle_deg / 13.2
  wheelbase_m = 2.906
  k_us = 0.0015
  return (v_ms / (wheelbase_m * (1.0 + k_us * v_ms * v_ms))) * road_wheel_deg


def step_telemetry_auto_tune(
  state: AutoTuneState,
  current_cal: EcsCalibration,
  latest: TelemetrySample,
  window: Sequence[TelemetrySample],
  trims: UserTrimOffsets | None = None,
) -> tuple[AutoTuneState, EcsCalibration, bool]:
  """Faithful Python port of Ecs10Tuner.stepTelemetryAutoTune with optional live user trims."""
  mode = state.target_mode
  if mode == AutoTuneTargetMode.STOCK:
    return replace(state, sample_count=state.sample_count + 1, last_action_summary="Stock mode active"), current_cal, False

  samples = list(window) if window else [latest]
  spd = max(0.0, min(260.0, latest.speed_kmh))
  ride_idx = nearest_speed_index(spd, current_cal.ride_speed_kmh)
  hand_idx = nearest_speed_index(spd, current_cal.handling_speed_kmh)
  baseline = baseline_for_mode(mode, trims)
  is_parked = spd < 5.0

  abs_vert_mean = sum(abs(s.vertical_heave_g) for s in samples) / len(samples)
  pitch_osc = sum(abs(s.pitch_rate_deg_s) for s in samples) / len(samples)
  if len(samples) >= 2:
    vert_diffs = sum(abs(samples[i].vertical_heave_g - samples[i - 1].vertical_heave_g) for i in range(1, len(samples))) / (len(samples) - 1)
  else:
    vert_diffs = abs(latest.vertical_heave_g) * 0.5
  wheel_ripple = max(sum(s.wheel_ripple_kmh for s in samples) / len(samples), latest.wheel_ripple_kmh)

  heave_bounce_g = 0.0 if is_parked else max(0.0, min(1.5, (abs_vert_mean * 0.75) + (pitch_osc / 65.0)))
  harshness_gain = 1.05 if wheel_ripple <= 0.01 else 0.85
  road_harshness_g = 0.0 if is_parked else max(0.0, min(1.5, (vert_diffs * harshness_gain) + (wheel_ripple * 0.11)))

  has_steer = abs(latest.steer_angle_deg) >= 1.0
  if has_steer:
    exp_yaw = compute_expected_yaw_rate_deg_s(spd, latest.steer_angle_deg)
  elif spd >= 10.0:
    v_ms = max(1.5, spd / 3.6)
    exp_yaw = ((latest.accel_lat_g * 9.80665) / v_ms) * (180.0 / math.pi)
  else:
    exp_yaw = 0.0

  abs_exp_yaw = abs(exp_yaw)
  abs_act_yaw = abs(latest.yaw_rate_deg_s)
  abs_lat_g = 0.0 if is_parked else abs(latest.accel_lat_g)
  if not is_parked and abs_lat_g >= 0.22 and spd >= 20.0 and abs_exp_yaw >= 2.0 and (has_steer or abs_act_yaw >= 1.0):
    understeer_deg_s = abs_exp_yaw - abs_act_yaw
  else:
    understeer_deg_s = 0.0

  is_oversteering = (not is_parked) and (
    (understeer_deg_s <= -2.5 and abs_lat_g >= 0.25) or
    (abs_lat_g >= 0.28 and (latest.rear_slip_pct >= 4.5 or latest.tcs_or_esp_active))
  )
  is_understeering = (not is_parked) and (not is_oversteering) and (understeer_deg_s >= 2.5 and abs_lat_g >= 0.28)

  if (not is_parked) and (latest.accel_long_g < -0.22 or latest.brake_psi > 120.0):
    if latest.brake_psi > 1.0:
      dive_idx = max(0.0, min(1.5, max(0.0, -latest.accel_long_g) * 0.7 + (latest.brake_psi / 900.0) * 0.3 + abs(latest.pitch_rate_deg_s) / 40.0))
    else:
      dive_idx = max(0.0, min(1.5, max(0.0, -latest.accel_long_g) * 0.95 + abs(latest.pitch_rate_deg_s) / 35.0))
  else:
    dive_idx = 0.0

  if (not is_parked) and latest.accel_long_g > 0.22 and (latest.pedal_pct > 50.0 or latest.pedal_pct <= 0.1):
    if latest.pedal_pct > 0.1:
      squat_idx = max(0.0, min(1.5, latest.accel_long_g * 0.7 + (latest.pedal_pct / 100.0) * 0.3 + max(0.0, latest.rear_slip_pct) / 20.0))
    else:
      squat_idx = max(0.0, min(1.5, latest.accel_long_g * 0.95 + abs(latest.pitch_rate_deg_s) / 35.0))
  else:
    squat_idx = 0.0

  rf_reb = list(current_cal.ride_front_rebound_pct)
  rf_comp = list(current_cal.ride_front_comp_pct)
  rr_reb = list(current_cal.ride_rear_rebound_pct)
  rr_comp = list(current_cal.ride_rear_comp_pct)
  hf_reb = list(current_cal.handling_front_rebound_pct)
  hf_comp = list(current_cal.handling_front_comp_pct)
  hr_reb = list(current_cal.handling_rear_rebound_pct)
  hr_comp = list(current_cal.handling_rear_comp_pct)
  roll_bias = current_cal.roll_bias_pct
  dive_bias = current_cal.dive_bias_pct
  squat_bias = current_cal.squat_bias_pct
  yaw_bias = current_cal.yaw_bias_pct

  trim_shift = trims.overall_pct if trims is not None else 0
  min_comp = clamp_int({
    AutoTuneTargetMode.MAX_COMFORT: 0,
    AutoTuneTargetMode.ADAPTIVE_GT: 4,
    AutoTuneTargetMode.CANYON: 12,
    AutoTuneTargetMode.TRACK: 44,
  }[mode] + min(0, trim_shift), 0, 90)
  max_ride_comp = clamp_int({
    AutoTuneTargetMode.MAX_COMFORT: 40,
    AutoTuneTargetMode.ADAPTIVE_GT: 70,
    AutoTuneTargetMode.CANYON: 80,
    AutoTuneTargetMode.TRACK: 90,
  }[mode] + max(0, trim_shift), 20, 100)
  max_reb = clamp_int({
    AutoTuneTargetMode.MAX_COMFORT: 62,
    AutoTuneTargetMode.ADAPTIVE_GT: 82,
    AutoTuneTargetMode.CANYON: 90,
    AutoTuneTargetMode.TRACK: 100,
  }[mode] + max(0, trim_shift), 30, 100)
  max_hand = clamp_int({
    AutoTuneTargetMode.MAX_COMFORT: 58,
    AutoTuneTargetMode.ADAPTIVE_GT: 88,
    AutoTuneTargetMode.CANYON: 95,
    AutoTuneTargetMode.TRACK: 100,
  }[mode] + max(0, trim_shift), 30, 100)

  abs_roll_rate = 0.0 if is_parked else abs(latest.roll_rate_deg_s)
  abs_steer_rate = 0.0 if is_parked else abs(latest.steer_rate_deg_s)
  driving_intensity = 0.0 if is_parked else max(0.0, min(1.0, max(
    abs_lat_g / 0.72, abs(latest.accel_long_g) / 0.62, abs_roll_rate / 20.0, abs_steer_rate / 110.0,
  )))
  aggression_scale = (
    0.65 + 1.55 * driving_intensity if mode == AutoTuneTargetMode.CANYON
    else 1.0 + 0.55 * driving_intensity if mode == AutoTuneTargetMode.ADAPTIVE_GT
    else 1.0
  )

  def scaled_step(base: int, min_abs: int = 1) -> int:
    if base == 0:
      return 0
    raw = int(round(base * aggression_scale))
    return max(min_abs, raw) if base > 0 else min(-min_abs, raw)

  spread_radius = 2 if mode in (AutoTuneTargetMode.ADAPTIVE_GT, AutoTuneTargetMode.MAX_COMFORT) else 1

  def nudge_band(arr: list[int], center_idx: int, delta: int, min_pct: int = min_comp, max_pct: int = max_hand, radius: int = spread_radius) -> None:
    if delta == 0:
      return
    for i in range(len(arr)):
      dist = abs(i - center_idx)
      if dist == 0:
        step = delta
      elif dist == 1 and radius >= 1:
        step = int((delta * 2) / 3) if abs(delta) >= 2 else delta
      elif dist == 2 and radius >= 2 and abs(delta) >= 3:
        step = int(delta / 3)
      else:
        step = 0
      if step != 0:
        arr[i] = clamp_int(arr[i] + step, min_pct, max_pct)

  def relax_list(arr: list[int], target: Sequence[int], max_step: int) -> bool:
    moved = False
    for i in range(len(arr)):
      diff = target[i] - arr[i]
      if diff != 0:
        arr[i] = clamp_int(arr[i] + clamp_int(diff, -max_step, max_step), 0, 100)
        moved = True
    return moved

  def relax_asym(arr: list[int], target: Sequence[int], up_step: int, down_step: int) -> bool:
    moved = False
    for i in range(len(arr)):
      diff = target[i] - arr[i]
      if diff != 0:
        step = min(diff, up_step) if diff > 0 else max(diff, -down_step)
        if step != 0:
          arr[i] = clamp_int(arr[i] + step, 0, 100)
          moved = True
    return moved

  def relax_int(cur: int, tgt: int, max_step: int) -> int:
    diff = tgt - cur
    return cur if diff == 0 else cur + clamp_int(diff, -max_step, max_step)

  def enforce_track_split() -> None:
    for i in range(len(rf_reb)):
      rf_reb[i] = max(rf_reb[i], min(100, rf_comp[i] + 14))
      rr_reb[i] = max(rr_reb[i], min(100, rr_comp[i] + 14))
    for i in range(len(hf_reb)):
      hf_reb[i] = max(hf_reb[i], min(100, hf_comp[i] + 14))
      hr_reb[i] = max(hr_reb[i], min(100, hr_comp[i] + 14))

  actions: list[str] = []

  if is_parked:
    if max_table_delta_pct(current_cal, baseline) > 0:
      relax_list(rf_reb, baseline.ride_front_rebound_pct, 12)
      relax_list(rf_comp, baseline.ride_front_comp_pct, 12)
      relax_list(rr_reb, baseline.ride_rear_rebound_pct, 12)
      relax_list(rr_comp, baseline.ride_rear_comp_pct, 12)
      relax_list(hf_reb, baseline.handling_front_rebound_pct, 12)
      relax_list(hf_comp, baseline.handling_front_comp_pct, 12)
      relax_list(hr_reb, baseline.handling_rear_rebound_pct, 12)
      relax_list(hr_comp, baseline.handling_rear_comp_pct, 12)
      roll_bias = relax_int(roll_bias, baseline.roll_bias_pct, 4)
      dive_bias = relax_int(dive_bias, baseline.dive_bias_pct, 4)
      squat_bias = relax_int(squat_bias, baseline.squat_bias_pct, 4)
      yaw_bias = relax_int(yaw_bias, baseline.yaw_bias_pct, 4)
      actions.append(f"Parked baseline settle -> {mode.label}")
  else:
    harsh_thresh = {
      AutoTuneTargetMode.MAX_COMFORT: 0.12,
      AutoTuneTargetMode.ADAPTIVE_GT: 0.15,
      AutoTuneTargetMode.CANYON: 0.21,
      AutoTuneTargetMode.TRACK: 0.20,
    }[mode]
    if road_harshness_g >= harsh_thresh and dive_idx < 0.35 and squat_idx < 0.35:
      comp_step = {
        AutoTuneTargetMode.MAX_COMFORT: -8 if road_harshness_g >= 0.28 else -5,
        AutoTuneTargetMode.ADAPTIVE_GT: -8 if road_harshness_g >= 0.32 else -5,
        AutoTuneTargetMode.CANYON: -5 if road_harshness_g >= 0.34 else -3,
        AutoTuneTargetMode.TRACK: -3 if road_harshness_g >= 0.38 else -2,
      }[mode]
      nudge_band(rf_comp, ride_idx, comp_step, min_pct=min_comp, max_pct=max_ride_comp)
      nudge_band(rr_comp, ride_idx, comp_step, min_pct=min_comp, max_pct=max_ride_comp)
      if mode == AutoTuneTargetMode.ADAPTIVE_GT and road_harshness_g >= 0.26:
        nudge_band(hf_comp, hand_idx, -3, min_pct=min_comp, max_pct=max_hand)
        nudge_band(hr_comp, hand_idx, -3, min_pct=min_comp, max_pct=max_hand)
      if mode == AutoTuneTargetMode.TRACK:
        enforce_track_split()
      actions.append(f"Harshness {road_harshness_g:.2f}g -> Ride Comp {comp_step:+d}%")

    heave_thresh = 0.11 if mode == AutoTuneTargetMode.MAX_COMFORT else 0.14 if mode == AutoTuneTargetMode.ADAPTIVE_GT else 0.17
    if heave_bounce_g >= heave_thresh or (mode == AutoTuneTargetMode.MAX_COMFORT and pitch_osc >= 4.2):
      if mode == AutoTuneTargetMode.MAX_COMFORT:
        reb_step = 15 if heave_bounce_g >= 0.26 else 11 if heave_bounce_g >= 0.17 else 7
        comp_sup = 6 if heave_bounce_g >= 0.26 else 4 if heave_bounce_g >= 0.17 else 2
        nudge_band(rf_reb, ride_idx, reb_step, min_pct=min_comp, max_pct=max_reb, radius=2)
        nudge_band(rr_reb, ride_idx, reb_step + 1, min_pct=min_comp, max_pct=max_reb, radius=2)
        if road_harshness_g < 0.22:
          nudge_band(rf_comp, ride_idx, comp_sup, min_pct=min_comp, max_pct=max_ride_comp, radius=1)
          nudge_band(rr_comp, ride_idx, comp_sup, min_pct=min_comp, max_pct=max_ride_comp, radius=1)
        nudge_band(hf_reb, hand_idx, reb_step // 2, min_pct=min_comp, max_pct=max_hand, radius=1)
        nudge_band(hr_reb, hand_idx, reb_step // 2, min_pct=min_comp, max_pct=max_hand, radius=1)
        actions.append(f"Oscillation arrest {heave_bounce_g:.2f}g -> Reb +{reb_step}%")
      elif mode == AutoTuneTargetMode.ADAPTIVE_GT:
        reb_step = 8 if heave_bounce_g >= 0.28 else 6 if heave_bounce_g >= 0.20 else 4
        nudge_band(rf_reb, ride_idx, reb_step, min_pct=min_comp, max_pct=max_reb, radius=2)
        nudge_band(rr_reb, ride_idx, reb_step + 1, min_pct=min_comp, max_pct=max_reb, radius=2)
        actions.append(f"Heave {heave_bounce_g:.2f}g -> Reb +{reb_step}%")
      elif road_harshness_g < 0.34:
        reb_step = scaled_step(5 if heave_bounce_g >= 0.28 else 3)
        nudge_band(rf_reb, ride_idx, reb_step, min_pct=min_comp, max_pct=max_reb)
        nudge_band(rr_reb, ride_idx, reb_step + 1, min_pct=min_comp, max_pct=max_reb)
        actions.append(f"Heave {heave_bounce_g:.2f}g -> Reb +{reb_step}%")

    if mode == AutoTuneTargetMode.TRACK and (abs_lat_g >= 0.24 or abs_roll_rate >= 12.0 or abs_steer_rate >= 45.0 or dive_idx >= 0.24 or squat_idx >= 0.24):
      snapped = False
      snapped = relax_asym(rf_reb, baseline.ride_front_rebound_pct, 10, 0) or snapped
      snapped = relax_asym(rr_reb, baseline.ride_rear_rebound_pct, 10, 0) or snapped
      if road_harshness_g < 0.22:
        snapped = relax_asym(rf_comp, baseline.ride_front_comp_pct, 9, 0) or snapped
        snapped = relax_asym(rr_comp, baseline.ride_rear_comp_pct, 9, 0) or snapped
      snapped = relax_asym(hf_reb, baseline.handling_front_rebound_pct, 10, 0) or snapped
      snapped = relax_asym(hr_reb, baseline.handling_rear_rebound_pct, 10, 0) or snapped
      snapped = relax_asym(hf_comp, baseline.handling_front_comp_pct, 8, 0) or snapped
      snapped = relax_asym(hr_comp, baseline.handling_rear_comp_pct, 8, 0) or snapped
      enforce_track_split()
      if snapped:
        actions.append("Track high-load snap")

    if is_oversteering:
      hr_soft = -3 if mode == AutoTuneTargetMode.TRACK else scaled_step(-5)
      nudge_band(hr_comp, hand_idx, hr_soft, min_pct=min_comp, max_pct=max_hand)
      nudge_band(hr_reb, hand_idx, -2 if mode == AutoTuneTargetMode.TRACK else scaled_step(-4), min_pct=min_comp, max_pct=max_hand)
      nudge_band(rr_comp, ride_idx, -3, min_pct=min_comp, max_pct=max_ride_comp)
      nudge_band(hf_comp, hand_idx, scaled_step(3), min_pct=min_comp, max_pct=max_hand)
      yaw_bias = clamp_int(yaw_bias - scaled_step(2), -20, 25)
      if mode == AutoTuneTargetMode.TRACK:
        enforce_track_split()
      actions.append("Oversteer arrest")
    else:
      corner_trigger = {
        AutoTuneTargetMode.CANYON: abs_lat_g >= 0.18 or abs_roll_rate >= 7.5 or abs_steer_rate >= 38.0,
        AutoTuneTargetMode.ADAPTIVE_GT: abs_lat_g >= 0.24 or abs_roll_rate >= 10.0 or abs_steer_rate >= 42.0,
        AutoTuneTargetMode.TRACK: abs_lat_g >= 0.26 or abs_roll_rate >= 12.0 or abs_steer_rate >= 45.0,
        AutoTuneTargetMode.MAX_COMFORT: abs_lat_g >= 0.42 or abs_roll_rate >= 18.0,
      }[mode]
      if corner_trigger and (not is_understeering or mode == AutoTuneTargetMode.CANYON):
        if mode == AutoTuneTargetMode.CANYON:
          hand_step = scaled_step(5, min_abs=3)
          ride_step = scaled_step(3, min_abs=2)
          roll_step = scaled_step(2, min_abs=1)
          nudge_band(hf_reb, hand_idx, hand_step, min_pct=min_comp, max_pct=max_hand)
          nudge_band(hf_comp, hand_idx, 0 if is_understeering else hand_step, min_pct=min_comp, max_pct=max_hand)
          nudge_band(hr_reb, hand_idx, hand_step, min_pct=min_comp, max_pct=max_hand)
          nudge_band(hr_comp, hand_idx, hand_step, min_pct=min_comp, max_pct=max_hand)
          nudge_band(rf_reb, ride_idx, ride_step, min_pct=min_comp, max_pct=max_reb)
          nudge_band(rr_reb, ride_idx, ride_step, min_pct=min_comp, max_pct=max_reb)
          if not is_understeering:
            nudge_band(rf_comp, ride_idx, ride_step - 1, min_pct=min_comp, max_pct=max_ride_comp)
          nudge_band(rr_comp, ride_idx, ride_step - 1, min_pct=min_comp, max_pct=max_ride_comp)
          roll_bias = clamp_int(roll_bias + roll_step, -20, 25)
          actions.append(f"Canyon anti-roll +{hand_step}%")
        elif mode == AutoTuneTargetMode.ADAPTIVE_GT:
          hand_step = scaled_step(4, min_abs=3)
          ride_step = scaled_step(2, min_abs=1)
          for arr in (hf_reb, hf_comp, hr_reb, hr_comp):
            nudge_band(arr, hand_idx, hand_step, min_pct=min_comp, max_pct=max_hand)
          nudge_band(rf_reb, ride_idx, ride_step, min_pct=min_comp, max_pct=max_reb)
          nudge_band(rr_reb, ride_idx, ride_step, min_pct=min_comp, max_pct=max_reb)
          roll_bias = clamp_int(roll_bias + 2, -20, 25)
          actions.append(f"Adaptive GT corner +{hand_step}%")
        elif mode == AutoTuneTargetMode.TRACK:
          nudge_band(hf_reb, hand_idx, 3, min_pct=min_comp, max_pct=max_hand)
          nudge_band(hr_reb, hand_idx, 3, min_pct=min_comp, max_pct=max_hand)
          nudge_band(hf_comp, hand_idx, 2, min_pct=min_comp, max_pct=max_ride_comp)
          nudge_band(hr_comp, hand_idx, 2, min_pct=min_comp, max_pct=max_ride_comp)
          roll_bias = clamp_int(max(roll_bias, baseline.roll_bias_pct) + 2, -20, 25)
          enforce_track_split()
          actions.append("Track corner lock")
        else:
          nudge_band(hf_reb, hand_idx, 3, min_pct=min_comp, max_pct=max_hand)
          nudge_band(hr_reb, hand_idx, 3, min_pct=min_comp, max_pct=max_hand)
          roll_bias = clamp_int(roll_bias + 1, -20, 25)
          actions.append("Comfort corner support")

      if is_understeering:
        hr_delta = scaled_step(4)
        hf_delta = scaled_step(-3)
        nudge_band(hr_reb, hand_idx, hr_delta, min_pct=min_comp, max_pct=max_hand)
        nudge_band(hr_comp, hand_idx, hr_delta, min_pct=min_comp, max_pct=max_hand)
        nudge_band(hf_comp, hand_idx, hf_delta, min_pct=min_comp, max_pct=max_hand)
        if mode != AutoTuneTargetMode.TRACK:
          nudge_band(rf_comp, ride_idx, scaled_step(-2), min_pct=min_comp, max_pct=max_ride_comp)
        else:
          enforce_track_split()
        yaw_bias = clamp_int(yaw_bias + scaled_step(2), -20, 25)
        roll_bias = clamp_int(roll_bias + scaled_step(1), -20, 25)
        actions.append("Understeer trim")

    dive_thresh = 0.28 if mode in (AutoTuneTargetMode.CANYON, AutoTuneTargetMode.TRACK) else 0.36
    if dive_idx >= dive_thresh:
      f_step = scaled_step(4)
      r_step = scaled_step(4)
      nudge_band(hf_comp, hand_idx, f_step, min_pct=min_comp, max_pct=max_hand)
      nudge_band(rf_comp, ride_idx, scaled_step(3), min_pct=min_comp, max_pct=max_ride_comp)
      nudge_band(hr_reb, hand_idx, r_step, min_pct=min_comp, max_pct=max_hand)
      dive_bias = clamp_int(dive_bias + scaled_step(2), -20, 25)
      if mode == AutoTuneTargetMode.TRACK:
        relax_asym(rf_reb, baseline.ride_front_rebound_pct, 9, 0)
        relax_asym(rr_reb, baseline.ride_rear_rebound_pct, 9, 0)
        enforce_track_split()
      actions.append("Brake dive trim")

    squat_thresh = 0.28 if mode in (AutoTuneTargetMode.CANYON, AutoTuneTargetMode.TRACK) else 0.38
    if squat_idx >= squat_thresh and (not is_oversteering) and abs_lat_g < 0.30:
      r_step = scaled_step(5)
      nudge_band(rr_comp, ride_idx, r_step, min_pct=min_comp, max_pct=max_ride_comp)
      nudge_band(hr_comp, hand_idx, r_step, min_pct=min_comp, max_pct=max_hand)
      if mode != AutoTuneTargetMode.TRACK:
        nudge_band(rf_reb, ride_idx, -2, min_pct=min_comp, max_pct=max_reb)
      else:
        relax_asym(rr_reb, baseline.ride_rear_rebound_pct, 9, 0)
        enforce_track_split()
      squat_bias = clamp_int(squat_bias + scaled_step(2), -20, 25)
      actions.append("Launch squat trim")

    if (not actions) and abs_lat_g < 0.16 and dive_idx < 0.18 and squat_idx < 0.18:
      if mode == AutoTuneTargetMode.MAX_COMFORT:
        if max_table_delta_pct(current_cal, baseline) > 0:
          moved = any([
            relax_list(rf_reb, baseline.ride_front_rebound_pct, 7),
            relax_list(rf_comp, baseline.ride_front_comp_pct, 7),
            relax_list(rr_reb, baseline.ride_rear_rebound_pct, 7),
            relax_list(rr_comp, baseline.ride_rear_comp_pct, 7),
            relax_list(hf_reb, baseline.handling_front_rebound_pct, 7),
            relax_list(hf_comp, baseline.handling_front_comp_pct, 7),
            relax_list(hr_reb, baseline.handling_rear_rebound_pct, 7),
            relax_list(hr_comp, baseline.handling_rear_comp_pct, 7),
          ])
          nb = (relax_int(roll_bias, baseline.roll_bias_pct, 2), relax_int(dive_bias, baseline.dive_bias_pct, 2),
                relax_int(squat_bias, baseline.squat_bias_pct, 2), relax_int(yaw_bias, baseline.yaw_bias_pct, 2))
          if nb != (roll_bias, dive_bias, squat_bias, yaw_bias):
            moved = True
          roll_bias, dive_bias, squat_bias, yaw_bias = nb
          if moved:
            actions.append("Fast plush recovery")
      elif mode == AutoTuneTargetMode.CANYON:
        if max_table_delta_pct(current_cal, baseline) > 0:
          moved = any([
            relax_list(rf_reb, baseline.ride_front_rebound_pct, 4),
            relax_list(rf_comp, baseline.ride_front_comp_pct, 4),
            relax_list(rr_reb, baseline.ride_rear_rebound_pct, 4),
            relax_list(rr_comp, baseline.ride_rear_comp_pct, 4),
            relax_list(hf_reb, baseline.handling_front_rebound_pct, 2),
            relax_list(hf_comp, baseline.handling_front_comp_pct, 2),
            relax_list(hr_reb, baseline.handling_rear_rebound_pct, 2),
            relax_list(hr_comp, baseline.handling_rear_comp_pct, 2),
          ])
          nb = (relax_int(roll_bias, baseline.roll_bias_pct, 1), relax_int(dive_bias, baseline.dive_bias_pct, 1),
                relax_int(squat_bias, baseline.squat_bias_pct, 1), relax_int(yaw_bias, baseline.yaw_bias_pct, 1))
          if nb != (roll_bias, dive_bias, squat_bias, yaw_bias):
            moved = True
          roll_bias, dive_bias, squat_bias, yaw_bias = nb
          if moved:
            actions.append("Canyon straight relax")
      elif mode == AutoTuneTargetMode.TRACK:
        if spd >= 105.0:
          moved = any([
            relax_asym(rf_reb, baseline.ride_front_rebound_pct, 9, 1),
            relax_asym(rr_reb, baseline.ride_rear_rebound_pct, 9, 1),
            relax_asym(rf_comp, baseline.ride_front_comp_pct, 8, 1),
            relax_asym(rr_comp, baseline.ride_rear_comp_pct, 8, 1),
            relax_asym(hf_reb, baseline.handling_front_rebound_pct, 9, 1),
            relax_asym(hr_reb, baseline.handling_rear_rebound_pct, 9, 1),
            relax_asym(hf_comp, baseline.handling_front_comp_pct, 8, 1),
            relax_asym(hr_comp, baseline.handling_rear_comp_pct, 8, 1),
          ])
          enforce_track_split()
          if moved:
            actions.append("Track high-speed snap")
        else:
          cool_reb = [max(74, v - 12) for v in baseline.ride_front_rebound_pct]
          cool_comp = [max(52, v - 16) for v in baseline.ride_front_comp_pct]
          moved = any([
            relax_asym(rf_reb, cool_reb, 8, 1),
            relax_asym(rr_reb, cool_reb, 8, 1),
            relax_asym(rf_comp, cool_comp, 7, 2),
            relax_asym(rr_comp, cool_comp, 7, 2),
          ])
          enforce_track_split()
          if moved:
            actions.append("Track cool-down relief")
      else:  # ADAPTIVE_GT
        if max_table_delta_pct(current_cal, baseline) > 0:
          step = 6 if current_cal.overall_stiffness_pct > max_hand else 3
          moved = any([
            relax_list(rf_reb, baseline.ride_front_rebound_pct, step),
            relax_list(rf_comp, baseline.ride_front_comp_pct, step),
            relax_list(rr_reb, baseline.ride_rear_rebound_pct, step),
            relax_list(rr_comp, baseline.ride_rear_comp_pct, step),
            relax_list(hf_reb, baseline.handling_front_rebound_pct, step),
            relax_list(hf_comp, baseline.handling_front_comp_pct, step),
            relax_list(hr_reb, baseline.handling_rear_rebound_pct, step),
            relax_list(hr_comp, baseline.handling_rear_comp_pct, step),
          ])
          nb = (relax_int(roll_bias, baseline.roll_bias_pct, 1), relax_int(dive_bias, baseline.dive_bias_pct, 1),
                relax_int(squat_bias, baseline.squat_bias_pct, 1), relax_int(yaw_bias, baseline.yaw_bias_pct, 1))
          if nb != (roll_bias, dive_bias, squat_bias, yaw_bias):
            moved = True
          roll_bias, dive_bias, squat_bias, yaw_bias = nb
          if moved:
            actions.append("Adaptive GT cruise settle")

  new_cal = EcsCalibration(
    id="telemetry-closed-loop",
    name=f"Live {mode.label}",
    ride_speed_kmh=current_cal.ride_speed_kmh,
    ride_front_rebound_pct=tuple(rf_reb),
    ride_front_comp_pct=tuple(rf_comp),
    ride_rear_rebound_pct=tuple(rr_reb),
    ride_rear_comp_pct=tuple(rr_comp),
    handling_speed_kmh=current_cal.handling_speed_kmh,
    handling_front_rebound_pct=tuple(hf_reb),
    handling_front_comp_pct=tuple(hf_comp),
    handling_rear_rebound_pct=tuple(hr_reb),
    handling_rear_comp_pct=tuple(hr_comp),
    roll_bias_pct=roll_bias,
    dive_bias_pct=dive_bias,
    squat_bias_pct=squat_bias,
    yaw_bias_pct=yaw_bias,
  )
  changed = bool(actions) and (
    new_cal.ride_front_rebound_pct != current_cal.ride_front_rebound_pct
    or new_cal.ride_front_comp_pct != current_cal.ride_front_comp_pct
    or new_cal.ride_rear_rebound_pct != current_cal.ride_rear_rebound_pct
    or new_cal.ride_rear_comp_pct != current_cal.ride_rear_comp_pct
    or new_cal.handling_front_rebound_pct != current_cal.handling_front_rebound_pct
    or new_cal.handling_front_comp_pct != current_cal.handling_front_comp_pct
    or new_cal.handling_rear_rebound_pct != current_cal.handling_rear_rebound_pct
    or new_cal.handling_rear_comp_pct != current_cal.handling_rear_comp_pct
    or new_cal.roll_bias_pct != current_cal.roll_bias_pct
    or new_cal.dive_bias_pct != current_cal.dive_bias_pct
    or new_cal.squat_bias_pct != current_cal.squat_bias_pct
    or new_cal.yaw_bias_pct != current_cal.yaw_bias_pct
  )
  new_state = AutoTuneState(
    target_mode=mode,
    sample_count=state.sample_count + 1,
    adjust_count=state.adjust_count + (1 if changed else 0),
    heave_bounce_g=heave_bounce_g,
    road_harshness_g=road_harshness_g,
    last_action_summary=" | ".join(actions) if changed else f"Hold {mode.label} ({current_cal.overall_stiffness_pct}%)",
  )
  return new_state, (new_cal if changed else current_cal), changed


# ------------------------------------------------------------------ Module Master Bus Contention Monitor

@dataclass
class ContentionMonitor:
  """
  Detects external ECS tuning traffic (e.g., Module Master or physical Mando ECS10 module)
  on C-CAN Bus 0, yields immediately to avoid bus/RAM collisions, and auto-restarts once
  the bus has been free of external 0x670..0x674 traffic for `quiet_restart_s`.

  On Comma Panda, our own TX echoes appear on `src == 128` (bus + 128), while frames
  transmitted by external modules on C-CAN arrive on `src == 0`.
  """
  quiet_restart_s: float = 15.0
  contended: bool = False
  last_external_tx_t: float = -1e9
  external_frame_count: int = 0

  def observe_can_frame(self, src: int, addr: int, now_s: float, own_tx_in_flight: bool = False) -> bool:
    """
    Feed every received CAN frame. Returns True if contention just began or was refreshed.
    """
    is_external_cmd = (src == 0 and addr in CAN_CAL_TX_ALL_IDS)
    is_unsolicited_ack = (src == 0 and addr == CAN_CAL_RX_ACK_ID and not own_tx_in_flight)
    if is_external_cmd or is_unsolicited_ack:
      self.last_external_tx_t = now_s
      self.external_frame_count += 1
      self.contended = True
      return True
    return False

  def update(self, now_s: float) -> bool:
    """
    Checks whether quiet duration has elapsed after contention.
    Returns True on the exact transition from contended -> clear (auto-restart trigger).
    """
    if self.contended and (now_s - self.last_external_tx_t) >= self.quiet_restart_s:
      self.contended = False
      return True
    return False

  def quiet_remaining_s(self, now_s: float) -> float:
    if not self.contended:
      return 0.0
    return max(0.0, self.quiet_restart_s - (now_s - self.last_external_tx_t))


# ------------------------------------------------------------------ Offline Voice Command Parser

VOICE_WAKE_WORD = "suspension"

# Tight Vosk grammar vocabulary: keeps offline ARM64 recognition fast and false-trigger-free
VOICE_GRAMMAR_WORDS: tuple[str, ...] = (
  "suspension",
  "max", "comfort", "plush", "soft", "softer", "softest", "smooth", "smoother",
  "adaptive", "g", "t", "touring", "grand",
  "canyon", "sport", "spirited",
  "track", "race",
  "stock", "factory", "oem",
  "auto", "automatic", "hold", "lock", "pause", "stop", "resume",
  "stiff", "stiffer", "firm", "firmer", "hard", "harder", "tight", "tighter",
  "much", "way", "lot", "more", "less", "slightly", "little", "bit",
  "front", "rear", "back", "rebound", "compression", "bounce", "roll", "dive", "squat", "turn", "in",
  "harsh", "bumps", "reset", "default", "clear", "trim", "mode",
  "[unk]",
)


@dataclass(frozen=True)
class VoiceCommand:
  kind: str  # "mode" | "trim" | "reset_trim" | "auto_long" | "pause" | "resume" | "wake_only"
  mode: AutoTuneTargetMode | None = None
  trim_delta: dict[str, int] = field(default_factory=dict)
  sound_clip: str = ""
  summary: str = ""


def parse_voice_command(raw_text: str, require_wake: bool = True) -> VoiceCommand | None:
  """
  Parses spoken text like:
    - "suspension max comfort" / "suspension comfort"
    - "suspension adaptive gt" / "suspension gt"
    - "suspension canyon" / "suspension track" / "suspension stock"
    - "suspension auto" / "suspension pause" / "suspension resume"
    - "suspension stiffer" / "suspension much softer" / "suspension stiffer front"
    - "suspension softer compression" / "suspension stiffer rebound"
    - "suspension less roll" / "suspension less dive" / "suspension less squat" / "suspension less bounce"
    - "suspension reset"
  """
  cleaned = re.sub(r"[^a-z\s]", " ", raw_text.lower()).strip()
  cleaned = re.sub(r"\s+", " ", cleaned)
  if not cleaned:
    return None

  if require_wake:
    idx = cleaned.find(VOICE_WAKE_WORD)
    if idx < 0:
      return None
    body = cleaned[idx + len(VOICE_WAKE_WORD):].strip()
    if not body:
      return VoiceCommand(kind="wake_only", sound_clip="wake", summary="Listening for suspension command")
  else:
    body = cleaned.removeprefix(VOICE_WAKE_WORD).strip()
    if not body:
      return None

  tokens = set(body.split())

  # 1. Control commands
  if "reset" in tokens or ("clear" in tokens and "trim" in tokens) or "default" in tokens:
    return VoiceCommand(kind="reset_trim", sound_clip="trim_reset", summary="Reset stiffness trims")
  if "auto" in tokens or "automatic" in tokens:
    return VoiceCommand(kind="auto_long", sound_clip="auto_comfort", summary="Auto SP-Long Max Comfort enabled")
  if "pause" in tokens or ("stop" in tokens and "bounce" not in tokens):
    return VoiceCommand(kind="pause", sound_clip="paused", summary="ECS tuning paused")
  if "resume" in tokens:
    return VoiceCommand(kind="resume", sound_clip="resumed", summary="ECS tuning resumed")

  # 2. Stiffness / Smart-Tuner trim commands (checked BEFORE generic comfort/sport words if direction is explicit)
  stiffer_words = {"stiff", "stiffer", "firm", "firmer", "hard", "harder", "tight", "tighter"}
  softer_words = {"soft", "softer", "smooth", "smoother"}
  wants_stiffer = bool(tokens & stiffer_words) or ("more" in tokens and ("stiff" in tokens or "firm" in tokens or "rebound" in tokens or "compression" in tokens))
  wants_softer = bool(tokens & softer_words) or ("less" in tokens and ("stiff" in tokens or "firm" in tokens or "harsh" in tokens or "bumps" in tokens or "rebound" in tokens or "compression" in tokens))

  if "less" in tokens and "roll" in tokens:
    return VoiceCommand(kind="trim", trim_delta={"roll_bias": 6}, sound_clip="stiffer", summary="Anti-roll +6%")
  if "less" in tokens and "dive" in tokens:
    return VoiceCommand(kind="trim", trim_delta={"dive_bias": 6}, sound_clip="stiffer", summary="Anti-dive +6%")
  if "less" in tokens and "squat" in tokens:
    return VoiceCommand(kind="trim", trim_delta={"squat_bias": 6}, sound_clip="stiffer", summary="Anti-squat +6%")
  if ("less" in tokens or "stop" in tokens) and "bounce" in tokens:
    return VoiceCommand(kind="trim", trim_delta={"rebound": 8}, sound_clip="stiffer", summary="Rebound +8% (less bounce)")
  if "less" in tokens and ("harsh" in tokens or "bumps" in tokens):
    return VoiceCommand(kind="trim", trim_delta={"comp": -8}, sound_clip="softer", summary="Compression -8% (smoother bumps)")

  if wants_stiffer or wants_softer:
    sign = 1 if wants_stiffer else -1
    if tokens & {"much", "way", "lot"}:
      mag = 15
    elif tokens & {"slightly", "little", "bit"}:
      mag = 4
    else:
      mag = 8
    delta_val = sign * mag
    clip = "stiffer" if sign > 0 else "softer"

    if "front" in tokens:
      return VoiceCommand(kind="trim", trim_delta={"front": delta_val}, sound_clip=clip, summary=f"Front {delta_val:+d}%")
    if "rear" in tokens or "back" in tokens:
      return VoiceCommand(kind="trim", trim_delta={"rear": delta_val}, sound_clip=clip, summary=f"Rear {delta_val:+d}%")
    if "rebound" in tokens:
      return VoiceCommand(kind="trim", trim_delta={"rebound": delta_val}, sound_clip=clip, summary=f"Rebound {delta_val:+d}%")
    if "compression" in tokens:
      return VoiceCommand(kind="trim", trim_delta={"comp": delta_val}, sound_clip=clip, summary=f"Compression {delta_val:+d}%")
    return VoiceCommand(kind="trim", trim_delta={"overall": delta_val}, sound_clip=clip, summary=f"Overall stiffness {delta_val:+d}%")

  # 3. Mode selection commands
  if ("max" in tokens and "comfort" in tokens) or "comfort" in tokens or "plush" in tokens or "softest" in tokens:
    return VoiceCommand(kind="mode", mode=AutoTuneTargetMode.MAX_COMFORT, sound_clip="max_comfort", summary="Max Comfort mode")
  if "gt" in tokens or ("g" in tokens and "t" in tokens) or "adaptive" in tokens or "touring" in tokens or "grand" in tokens:
    return VoiceCommand(kind="mode", mode=AutoTuneTargetMode.ADAPTIVE_GT, sound_clip="adaptive_gt", summary="Adaptive GT mode")
  if "canyon" in tokens or "sport" in tokens or "spirited" in tokens:
    return VoiceCommand(kind="mode", mode=AutoTuneTargetMode.CANYON, sound_clip="canyon", summary="Canyon mode")
  if "track" in tokens or "race" in tokens:
    return VoiceCommand(kind="mode", mode=AutoTuneTargetMode.TRACK, sound_clip="track", summary="Track mode")
  if "stock" in tokens or "factory" in tokens or "oem" in tokens:
    return VoiceCommand(kind="mode", mode=AutoTuneTargetMode.STOCK, sound_clip="stock", summary="Stock suspension restored")

  return None


# ------------------------------------------------------------------ Voice-Band Energy Gate (300–3400 Hz VAD)

class VoiceBandGate:
  """
  Lightweight 300–3400 Hz voice-band energy gate with 500 ms pre-roll and 1.0 s hangover.
  Filters out sub-300 Hz engine/exhaust/tire rumble and >3400 Hz wind hiss, keeping Vosk
  idle during road noise so continuous CPU stays near ~1–2% of one core.
  """

  def __init__(
    self,
    sample_rate: int = 16000,
    band_low_hz: float = 300.0,
    band_high_hz: float = 3400.0,
    pre_roll_chunks: int = 10,
    hangover_s: float = 1.0,
    min_speech_rms: float = 180.0,
    trigger_ratio: float = 2.4,
    hold_ratio: float = 1.6,
  ):
    self.sample_rate = sample_rate
    self.band_low_hz = band_low_hz
    self.band_high_hz = band_high_hz
    self.hangover_s = hangover_s
    self.min_speech_rms = min_speech_rms
    self.trigger_ratio = trigger_ratio
    self.hold_ratio = hold_ratio

    self.pre_roll: deque[bytes] = deque(maxlen=pre_roll_chunks)
    self.noise_floor: float | None = None
    self.active = False
    self.active_since = 0.0
    self.last_voice_t = 0.0
    self._cached_n = 0
    self._cached_win: np.ndarray | None = None
    self._cached_mask: np.ndarray | None = None
    self._band_start = 0
    self._band_stop = 0
    self._cached_scale = 0.0

  def voice_band_rms(self, pcm16: bytes) -> float:
    samples = np.frombuffer(pcm16, dtype=np.int16)
    n = samples.size
    if n < 16:
      return 0.0
    if n != self._cached_n:
      self._cached_n = n
      self._cached_win = np.hanning(n).astype(np.float32)
      freqs = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)
      mask = (freqs >= self.band_low_hz) & (freqs <= self.band_high_hz)
      self._cached_mask = mask
      idxs = np.flatnonzero(mask)
      if idxs.size:
        self._band_start = int(idxs[0])
        self._band_stop = int(idxs[-1]) + 1
      else:
        self._band_start = 0
        self._band_stop = 0
      self._cached_scale = 2.0 / (n * n * 0.375)
    if self._band_start >= self._band_stop:
      return 0.0
    assert self._cached_win is not None
    spec = np.fft.rfft(samples * self._cached_win)
    band = spec[self._band_start:self._band_stop]
    # Parseval-normalized RMS amplitude in int16 units for the 300..3400 Hz band
    power = float(np.vdot(band, band).real) * self._cached_scale
    return math.sqrt(max(0.0, power))

  def process(self, pcm16: bytes, now_s: float, force_open: bool = False) -> tuple[list[bytes], bool]:
    """
    Feed one 16 kHz int16 PCM chunk.
    Returns `(chunks_for_vosk, should_finalize)`.
    """
    rms = self.voice_band_rms(pcm16)
    if self.noise_floor is None:
      self.noise_floor = max(40.0, rms)

    if force_open:
      out = list(self.pre_roll) + [pcm16] if not self.active else [pcm16]
      self.pre_roll.clear()
      self.active = True
      self.last_voice_t = now_s
      return out, False

    trig_thresh = max(self.min_speech_rms, self.noise_floor * self.trigger_ratio)
    hold_thresh = max(self.min_speech_rms * 0.75, self.noise_floor * self.hold_ratio)

    if not self.active:
      if rms >= trig_thresh:
        self.active = True
        self.active_since = now_s
        self.last_voice_t = now_s
        out = list(self.pre_roll) + [pcm16]
        self.pre_roll.clear()
        return out, False
      # Adapt ambient floor smoothly (faster down, slower up)
      alpha = 0.10 if rms < self.noise_floor else 0.015
      self.noise_floor = max(40.0, (1.0 - alpha) * self.noise_floor + alpha * rms)
      self.pre_roll.append(pcm16)
      return [], False

    # Currently active: keep running through speech + hangover
    if rms >= hold_thresh:
      self.last_voice_t = now_s
      # Slowly adapt floor if sustained > 4 s (e.g. steady cabin music/highway roar)
      if (now_s - self.active_since) > 4.0:
        self.noise_floor = max(40.0, 0.995 * self.noise_floor + 0.005 * rms)
      return [pcm16], False

    if (now_s - self.last_voice_t) < self.hangover_s:
      return [pcm16], False

    # Hangover elapsed: close gate and finalize Vosk utterance
    self.active = False
    self.pre_roll.clear()
    self.pre_roll.append(pcm16)
    return [], True
