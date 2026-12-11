"""Lock-free atomic /dev/shm IPC for OpenRadar T-Box NPU Vision & Tactical Assist.

Uses a compact 58-byte binary struct written via temp-file + os.replace() in /dev/shm
(same pattern as openpilot.sunnypilot.hba.ipc) so planner reads take <15 us with zero
Cap'n Proto ABI changes and automatic 2.0 s staleness fail-safe.

Safety invariants enforced at BOTH parse/write and read time:
- Client wall-clock tsMs is never trusted for freshness; Comma Four's own time.monotonic() is stamped.
- STALE_TIMEOUT_S = 2.0 s auto-expiry (returns None on expiry or clock skew).
- MIN_SAFE_SPEED_CAP_MPS = 6.7056 m/s (15 mph) hard floor on any positive speed cap.
- MAX_HEADWAY_ADD_S = 0.50 s hard ceiling on following headway boost.
"""
from __future__ import annotations

import math
import os
import struct
import time
from dataclasses import dataclass
from typing import Any

TBOX_ASSIST_PATH = "/dev/shm/openradar_tbox_assist"

_MAGIC = b"ORTB"
_VERSION = 1

# <4s B d I B B H B 9f  -> 4 + 1 + 8 + 4 + 1 + 1 + 2 + 1 + 36 = 58 bytes
_STRUCT_FMT = "<4sBdIBBHBfffffffff"
_STRUCT_SIZE = struct.calcsize(_STRUCT_FMT)

STALE_TIMEOUT_S = 2.0
MIN_SAFE_SPEED_CAP_MPS = 6.7056  # 15 mph hard floor: never command a stop
MAX_SAFE_SPEED_CAP_MPS = 45.0    # ~100.7 mph upper sanity ceiling
MAX_HEADWAY_ADD_S = 0.50
MIN_SIGN_MPH = 15
MAX_SIGN_MPH = 85
MAX_DIST_M = 20000.0

ADVISORY_REASONS: tuple[str, ...] = (
  "NONE",
  "POLICE_AHEAD",
  "CAMERA_AHEAD",
  "AIRCRAFT_AHEAD",
  "RADAR_CRITICAL",
  "EMERGENCY_VEHICLE",
  "WORK_ZONE",
  "TRAFFIC_JAM_AHEAD",
  "HEAVY_RAIN",
)
_REASON_TO_CODE: dict[str, int] = {name: idx for idx, name in enumerate(ADVISORY_REASONS)}

TRAFFIC_LIGHT_NONE = 0
TRAFFIC_LIGHT_RED = 1
TRAFFIC_LIGHT_YELLOW = 2
TRAFFIC_LIGHT_GREEN = 3
TRAFFIC_LIGHT_NAMES: tuple[str, ...] = ("NONE", "RED", "YELLOW", "GREEN")
_TRAFFIC_LIGHT_TO_CODE: dict[str, int] = {name: idx for idx, name in enumerate(TRAFFIC_LIGHT_NAMES)}

FLAG_GREEN_LIGHT_GO = 1 << 0
FLAG_SIGN_WORK_ZONE = 1 << 1
FLAG_ENFORCEMENT_THREAT = 1 << 2
FLAG_RADAR_ACTIVE = 1 << 3
FLAG_RADAR_CRITICAL = 1 << 4
FLAG_TRAFFIC_JAM = 1 << 5
FLAG_TRAFFIC_SLOW = 1 << 6
FLAG_HEAVY_RAIN = 1 << 7
FLAG_STOP_SIGN = 1 << 8
FLAG_EMERGENCY_VEHICLE = 1 << 9
FLAG_WORK_ZONE = 1 << 10
FLAG_ROAD_HAZARD = 1 << 11


def _safe_float(val: Any, default: float = 0.0) -> float:
  if isinstance(val, bool):
    return default
  try:
    f = float(val)
  except (TypeError, ValueError):
    return default
  return f if math.isfinite(f) else default


def _safe_int(val: Any, default: int = 0) -> int:
  if isinstance(val, bool):
    return default
  try:
    return int(val)
  except (TypeError, ValueError):
    return default


def clamp_speed_cap_mps(value: float) -> float:
  """Clamp positive advisory speed caps to [MIN_SAFE_SPEED_CAP_MPS, MAX_SAFE_SPEED_CAP_MPS].
  Non-positive or non-finite values return 0.0 (no cap).
  """
  f = _safe_float(value, 0.0)
  if f <= 0.0:
    return 0.0
  if f < MIN_SAFE_SPEED_CAP_MPS:
    return MIN_SAFE_SPEED_CAP_MPS
  if f > MAX_SAFE_SPEED_CAP_MPS:
    return MAX_SAFE_SPEED_CAP_MPS
  return f


def clamp_headway_add_s(value: float) -> float:
  """Clamp extra following headway strictly to [0.0, MAX_HEADWAY_ADD_S]."""
  f = _safe_float(value, 0.0)
  if f <= 0.0:
    return 0.0
  if f > MAX_HEADWAY_ADD_S:
    return MAX_HEADWAY_ADD_S
  return f


def clamp_conf(value: float) -> float:
  f = _safe_float(value, 0.0)
  if f <= 0.0:
    return 0.0
  if f > 1.0:
    return 1.0
  return f


def clamp_dist_m(value: float) -> float:
  f = _safe_float(value, 0.0)
  if f <= 0.0:
    return 0.0
  if f > MAX_DIST_M:
    return MAX_DIST_M
  return f


def sanitize_sign_speed_mph(value: Any) -> int:
  """Accept only valid US MUTCD posted speed signs (15..85 mph in multiples of 5), else 0."""
  mph = _safe_int(value, 0)
  if MIN_SIGN_MPH <= mph <= MAX_SIGN_MPH and (mph % 5) == 0:
    return mph
  return 0


@dataclass(frozen=True)
class TboxAssistMsg:
  mono_time: float
  seq: int
  reason_code: int
  traffic_light: int
  flags: int
  sign_speed_limit_mph: int
  posted_speed_limit_mps: float
  recommended_speed_cap_mps: float
  recommended_headway_add_s: float
  traffic_light_conf: float
  sign_conf: float
  emergency_conf: float
  work_zone_conf: float
  enforcement_dist_m: float
  traffic_dist_m: float

  @property
  def advisory_reason(self) -> str:
    if 0 <= self.reason_code < len(ADVISORY_REASONS):
      return ADVISORY_REASONS[self.reason_code]
    return "NONE"

  @property
  def traffic_light_name(self) -> str:
    if 0 <= self.traffic_light < len(TRAFFIC_LIGHT_NAMES):
      return TRAFFIC_LIGHT_NAMES[self.traffic_light]
    return "NONE"

  @property
  def green_light_go_event(self) -> bool:
    return bool(self.flags & FLAG_GREEN_LIGHT_GO)

  @property
  def sign_work_zone(self) -> bool:
    return bool(self.flags & FLAG_SIGN_WORK_ZONE)

  @property
  def enforcement_threat(self) -> bool:
    return bool(self.flags & FLAG_ENFORCEMENT_THREAT)

  @property
  def radar_active(self) -> bool:
    return bool(self.flags & FLAG_RADAR_ACTIVE)

  @property
  def radar_critical(self) -> bool:
    return bool(self.flags & FLAG_RADAR_CRITICAL)

  @property
  def traffic_jam_ahead(self) -> bool:
    return bool(self.flags & FLAG_TRAFFIC_JAM)

  @property
  def traffic_slow_ahead(self) -> bool:
    return bool(self.flags & FLAG_TRAFFIC_SLOW)

  @property
  def heavy_rain(self) -> bool:
    return bool(self.flags & FLAG_HEAVY_RAIN)

  @property
  def stop_sign(self) -> bool:
    return bool(self.flags & FLAG_STOP_SIGN)

  @property
  def emergency_vehicle(self) -> bool:
    return bool(self.flags & FLAG_EMERGENCY_VEHICLE)

  @property
  def work_zone(self) -> bool:
    return bool(self.flags & FLAG_WORK_ZONE)

  @property
  def road_hazard(self) -> bool:
    return bool(self.flags & FLAG_ROAD_HAZARD)


def parse_tbox_assist_message(
  msg: dict[str, Any],
  *,
  mono_time: float | None = None,
) -> TboxAssistMsg | None:
  """Parse and safety-clamp a Comma AR Link v1 `cmd: "tbox_assist"` JSON dict."""
  if not isinstance(msg, dict) or msg.get("cmd") != "tbox_assist":
    return None

  tactical = msg.get("tactical")
  vision = msg.get("vision")
  if tactical is not None and not isinstance(tactical, dict):
    return None
  if vision is not None and not isinstance(vision, dict):
    return None
  tactical = tactical or {}
  vision = vision or {}

  seq_raw = _safe_int(msg.get("seq"), 0)
  seq = max(0, seq_raw) & 0xFFFFFFFF

  reason_str = str(tactical.get("advisoryReason", "NONE")).strip().upper()
  reason_code = _REASON_TO_CODE.get(reason_str, 0)

  tl_str = str(vision.get("trafficLight", "NONE")).strip().upper()
  traffic_light = _TRAFFIC_LIGHT_TO_CODE.get(tl_str, TRAFFIC_LIGHT_NONE)

  flags = 0
  if bool(vision.get("greenLightGoEvent", False)):
    flags |= FLAG_GREEN_LIGHT_GO
  if bool(vision.get("signWorkZone", False)):
    flags |= FLAG_SIGN_WORK_ZONE
  if bool(tactical.get("enforcementThreat", False)):
    flags |= FLAG_ENFORCEMENT_THREAT
  if bool(tactical.get("radarActive", False)):
    flags |= FLAG_RADAR_ACTIVE
  if bool(tactical.get("radarCritical", False)):
    flags |= FLAG_RADAR_CRITICAL
  if bool(tactical.get("trafficJamAhead", False)):
    flags |= FLAG_TRAFFIC_JAM
  if bool(tactical.get("trafficSlowAhead", False)):
    flags |= FLAG_TRAFFIC_SLOW
  if bool(tactical.get("heavyRain", False)):
    flags |= FLAG_HEAVY_RAIN
  if bool(vision.get("stopSign", False)):
    flags |= FLAG_STOP_SIGN
  if bool(vision.get("emergencyVehicle", False)):
    flags |= FLAG_EMERGENCY_VEHICLE
  if bool(vision.get("workZone", False)):
    flags |= FLAG_WORK_ZONE
  if bool(vision.get("roadHazard", False)):
    flags |= FLAG_ROAD_HAZARD

  t = time.monotonic() if mono_time is None else float(mono_time)

  return TboxAssistMsg(
    mono_time=t,
    seq=seq,
    reason_code=reason_code,
    traffic_light=traffic_light,
    flags=flags,
    sign_speed_limit_mph=sanitize_sign_speed_mph(vision.get("signSpeedLimitMph", 0)),
    posted_speed_limit_mps=clamp_speed_cap_mps(tactical.get("postedSpeedLimitMps", 0.0)),
    recommended_speed_cap_mps=clamp_speed_cap_mps(tactical.get("recommendedSpeedCapMps", 0.0)),
    recommended_headway_add_s=clamp_headway_add_s(tactical.get("recommendedHeadwayAddSec", 0.0)),
    traffic_light_conf=clamp_conf(vision.get("trafficLightConf", 0.0)),
    sign_conf=clamp_conf(vision.get("signConf", 0.0)),
    emergency_conf=clamp_conf(vision.get("emergencyConf", 0.0)),
    work_zone_conf=clamp_conf(vision.get("workZoneConf", 0.0)),
    enforcement_dist_m=clamp_dist_m(tactical.get("enforcementDistM", 0.0)),
    traffic_dist_m=clamp_dist_m(tactical.get("trafficDistM", 0.0)),
  )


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


def write_tbox_assist(
  state: TboxAssistMsg,
  path: str = TBOX_ASSIST_PATH,
  *,
  mono_time: float | None = None,
) -> None:
  t = state.mono_time if mono_time is None else float(mono_time)
  payload = struct.pack(
    _STRUCT_FMT,
    _MAGIC,
    _VERSION,
    float(t),
    int(state.seq) & 0xFFFFFFFF,
    int(state.reason_code) & 0xFF,
    int(state.traffic_light) & 0xFF,
    int(state.flags) & 0xFFFF,
    sanitize_sign_speed_mph(state.sign_speed_limit_mph),
    clamp_speed_cap_mps(state.posted_speed_limit_mps),
    clamp_speed_cap_mps(state.recommended_speed_cap_mps),
    clamp_headway_add_s(state.recommended_headway_add_s),
    clamp_conf(state.traffic_light_conf),
    clamp_conf(state.sign_conf),
    clamp_conf(state.emergency_conf),
    clamp_conf(state.work_zone_conf),
    clamp_dist_m(state.enforcement_dist_m),
    clamp_dist_m(state.traffic_dist_m),
  )
  _atomic_write(path, payload)


def read_tbox_assist(
  path: str = TBOX_ASSIST_PATH,
  *,
  now: float | None = None,
  max_age_s: float = STALE_TIMEOUT_S,
) -> TboxAssistMsg | None:
  try:
    with open(path, "rb") as f:
      raw = f.read(_STRUCT_SIZE)
    if len(raw) != _STRUCT_SIZE:
      return None
    (
      magic,
      ver,
      t,
      seq,
      reason_code,
      traffic_light,
      flags,
      sign_mph,
      posted_mps,
      rec_cap_mps,
      rec_hw_s,
      tl_conf,
      sign_conf,
      emerg_conf,
      wz_conf,
      enf_dist_m,
      traf_dist_m,
    ) = struct.unpack(_STRUCT_FMT, raw)
    if magic != _MAGIC or ver != _VERSION or not math.isfinite(t):
      return None
    cur = time.monotonic() if now is None else float(now)
    if cur - t > max_age_s or t - cur > 1.0:
      return None
    return TboxAssistMsg(
      mono_time=t,
      seq=seq,
      reason_code=reason_code if reason_code < len(ADVISORY_REASONS) else 0,
      traffic_light=traffic_light if traffic_light < len(TRAFFIC_LIGHT_NAMES) else TRAFFIC_LIGHT_NONE,
      flags=flags,
      sign_speed_limit_mph=sanitize_sign_speed_mph(sign_mph),
      posted_speed_limit_mps=clamp_speed_cap_mps(posted_mps),
      recommended_speed_cap_mps=clamp_speed_cap_mps(rec_cap_mps),
      recommended_headway_add_s=clamp_headway_add_s(rec_hw_s),
      traffic_light_conf=clamp_conf(tl_conf),
      sign_conf=clamp_conf(sign_conf),
      emergency_conf=clamp_conf(emerg_conf),
      work_zone_conf=clamp_conf(wz_conf),
      enforcement_dist_m=clamp_dist_m(enf_dist_m),
      traffic_dist_m=clamp_dist_m(traf_dist_m),
    )
  except OSError:
    return None


def clear_tbox_assist(path: str = TBOX_ASSIST_PATH) -> None:
  try:
    os.unlink(path)
  except OSError:
    pass
