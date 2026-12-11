"""Fail-safe advisory consumers for OpenRadar T-Box NPU Vision & Tactical Assist.

All consumers are strictly advisory and fail open to 100% stock sunnypilot when the
T-Box link is absent, stale (>2.0 s), or the driver overrides/disengages.
"""
from __future__ import annotations

from openpilot.sunnypilot.ar_bridge.tbox_assist_ipc import (
  MIN_SAFE_SPEED_CAP_MPS,
  TBOX_ASSIST_PATH,
  TRAFFIC_LIGHT_GREEN,
  TboxAssistMsg,
  clamp_headway_add_s,
  clamp_speed_cap_mps,
  read_tbox_assist,
  sanitize_sign_speed_mph,
)

MPH_TO_MPS = 0.44704

# Speed-limit OCR confidence gates
WORK_ZONE_SIGN_MIN_CONF = 0.72
FALLBACK_SIGN_MIN_CONF = 0.78

# Vision green-light alert confidence gate
GREEN_LIGHT_MIN_CONF = 0.58

# Comfort-only longitudinal speed cap ramp limits (never harsh braking or sudden surges)
ADVISORY_DECEL_RATE_MPS2 = -0.85
ADVISORY_RELEASE_RATE_MPS2 = 0.65

# Smooth headway boost slew limits (s/s) so MPC never steps abruptly
HEADWAY_RAMP_UP_RATE_S_PER_S = 0.25
HEADWAY_RAMP_DOWN_RATE_S_PER_S = 0.20

_UNSET = object()


def _load_assist(
  assist: TboxAssistMsg | None | object,
  path: str,
  now: float | None,
) -> TboxAssistMsg | None:
  if assist is _UNSET:
    return read_tbox_assist(path=path, now=now)
  return assist  # type: ignore[return-value]


def resolve_tbox_speed_limit_supplement(
  current_speed_limit_mps: float,
  *,
  assist: TboxAssistMsg | None | object = _UNSET,
  path: str = TBOX_ASSIST_PATH,
  now: float | None = None,
) -> tuple[float, bool]:
  """Supplement SpeedLimitResolver with verified live work-zone signs and fallback PSL.

  Rules:
  1. Verified live work-zone sign (`sign_work_zone=True`, `sign_conf >= 0.72`, valid 15..85 mph):
     overrides a missing or higher stale map/car speed limit (never raises an existing lower limit).
  2. Missing speed limit (`current_speed_limit_mps <= 0`):
     falls back to a high-confidence OCR sign (`sign_conf >= 0.78`) or T-Box `posted_speed_limit_mps`.
  3. Otherwise returns `(current_speed_limit_mps, False)` untouched.
  """
  msg = _load_assist(assist, path, now)
  if msg is None:
    return current_speed_limit_mps, False

  sign_mph = sanitize_sign_speed_mph(msg.sign_speed_limit_mph)
  if msg.sign_work_zone and sign_mph > 0 and msg.sign_conf >= WORK_ZONE_SIGN_MIN_CONF:
    sign_mps = clamp_speed_cap_mps(sign_mph * MPH_TO_MPS)
    if sign_mps >= MIN_SAFE_SPEED_CAP_MPS and (current_speed_limit_mps <= 0.0 or sign_mps < current_speed_limit_mps):
      return sign_mps, True

  if current_speed_limit_mps <= 0.0:
    if sign_mph > 0 and msg.sign_conf >= FALLBACK_SIGN_MIN_CONF:
      sign_mps = clamp_speed_cap_mps(sign_mph * MPH_TO_MPS)
      if sign_mps >= MIN_SAFE_SPEED_CAP_MPS:
        return sign_mps, True
    if msg.posted_speed_limit_mps >= MIN_SAFE_SPEED_CAP_MPS:
      return clamp_speed_cap_mps(msg.posted_speed_limit_mps), True

  return current_speed_limit_mps, False


def check_tbox_green_light_trigger(
  allowed: bool,
  *,
  assist: TboxAssistMsg | None | object = _UNSET,
  path: str = TBOX_ASSIST_PATH,
  now: float | None = None,
) -> bool:
  """Return True when T-Box NPU vision confirms a debounced RED->GREEN transition while stopped."""
  if not allowed:
    return False
  msg = _load_assist(assist, path, now)
  if msg is None:
    return False
  return bool(
    msg.green_light_go_event
    and msg.traffic_light == TRAFFIC_LIGHT_GREEN
    and msg.traffic_light_conf >= GREEN_LIGHT_MIN_CONF
  )


class TboxLongitudinalAdvisor:
  """Comfort-only rate-limited advisory speed cap and bounded MPC headway supplement."""

  def __init__(self, dt: float = 0.05, path: str = TBOX_ASSIST_PATH) -> None:
    self.dt = float(dt)
    self.path = path
    self._active = False
    self._v_cap = 0.0
    self.headway_add_s = 0.0
    self.advisory_reason = "NONE"

  @property
  def is_active(self) -> bool:
    return self._active

  def reset(self) -> None:
    self._active = False
    self._v_cap = 0.0
    self.headway_add_s = 0.0
    self.advisory_reason = "NONE"

  def update(
    self,
    long_enabled: bool,
    long_override: bool,
    v_ego: float,
    a_ego: float,
    v_target: float,
    *,
    assist: TboxAssistMsg | None | object = _UNSET,
    now: float | None = None,
  ) -> tuple[float, float, float]:
    """Compute `(advised_v_target, advised_a_target, headway_add_s)`.

    Guarantees:
    - Immediate driver yield when `not long_enabled` or `long_override` (gas pressed).
    - Never raises `v_target` above the caller's `v_target`.
    - Never commands a cap below `MIN_SAFE_SPEED_CAP_MPS` (15 mph).
    - Ramps down at `<= -0.85 m/s^2` and releases smoothly at `+0.65 m/s^2`.
    - Smoothly bounds `headway_add_s` to `[0.0, 0.50]` s.
    """
    if not long_enabled or long_override:
      self.reset()
      return v_target, a_ego, 0.0

    msg = _load_assist(assist, self.path, now)
    raw_cap = clamp_speed_cap_mps(msg.recommended_speed_cap_mps) if msg is not None else 0.0
    desired_hw = clamp_headway_add_s(msg.recommended_headway_add_s) if msg is not None else 0.0

    # Smoothly slew-limit following headway boost
    if desired_hw > self.headway_add_s:
      self.headway_add_s = min(desired_hw, self.headway_add_s + HEADWAY_RAMP_UP_RATE_S_PER_S * self.dt)
    elif desired_hw < self.headway_add_s:
      self.headway_add_s = max(desired_hw, self.headway_add_s - HEADWAY_RAMP_DOWN_RATE_S_PER_S * self.dt)
    self.headway_add_s = clamp_headway_add_s(self.headway_add_s)

    cap_requested = raw_cap >= MIN_SAFE_SPEED_CAP_MPS and raw_cap < v_target
    if cap_requested:
      self.advisory_reason = msg.advisory_reason if msg is not None else "NONE"
      if not self._active:
        # Seed smoothly from current speed (capped by existing v_target) so there is zero step drop
        self._v_cap = min(v_target, max(v_ego, raw_cap))
        self._active = True
      else:
        # Never allow the tracked cap to sit above current v_target
        if self._v_cap > v_target:
          self._v_cap = v_target

      if self._v_cap > raw_cap:
        self._v_cap = max(raw_cap, self._v_cap + ADVISORY_DECEL_RATE_MPS2 * self.dt)
      elif self._v_cap < raw_cap:
        self._v_cap = min(raw_cap, v_target, self._v_cap + ADVISORY_RELEASE_RATE_MPS2 * self.dt)

      # Hard floor safeguard; preserve a_ego continuity so MPC initial acceleration never steps abruptly
      self._v_cap = max(MIN_SAFE_SPEED_CAP_MPS, self._v_cap)
      if self._v_cap < v_target:
        return self._v_cap, a_ego, self.headway_add_s
      self._active = False
      return v_target, a_ego, self.headway_add_s

    # Advisory cleared or no longer restrictive: smoothly ramp back to v_target
    self.advisory_reason = msg.advisory_reason if (msg is not None and desired_hw > 0.0) else "NONE"
    if self._active:
      self._v_cap = min(v_target, self._v_cap + ADVISORY_RELEASE_RATE_MPS2 * self.dt)
      if self._v_cap >= v_target - 1e-3:
        self._active = False
        self._v_cap = v_target
        return v_target, a_ego, self.headway_add_s
      return max(MIN_SAFE_SPEED_CAP_MPS, self._v_cap), a_ego, self.headway_add_s

    return v_target, a_ego, self.headway_add_s
