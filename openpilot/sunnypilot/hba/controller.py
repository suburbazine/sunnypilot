"""Asymmetric-safety High Beam Assist (HBA) fusion state machine.

Fuses:
  - Stock MFC HBA decision (LKAS11 CF_Lkas_HbaSysState)
  - BCM stalk & headlamp interlock (CGW1 CF_Gway_HBAControlMode, HeadLampLow, HLpHighSw)
  - Lead vehicles from Chronos (modelV2.leadsV3) & radarState
  - Real-time NV12 vision detector (oncoming headlights, taillights, urban/streetlights, signs)
  - Vehicle speed, steering angle, and optional OSM road context

Safety invariants:
  1. Never activates unless stalk is in Auto HBA mode and low beams are on (BCM also hardware-interlocks this).
  2. Instant 0 ms dim on any oncoming vehicle, taillight, lead vehicle, or manual stalk override.
  3. Minimum low-beam hold after traffic clears prevents strobing drivers on rolling/twisty roads.
  4. Overrides stock HBA's false dips (signs/porch lights) ONLY when the road is genuinely dark
     and vision+leads confirm zero oncoming/taillight/ambiguous lights in the road corridor.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from openpilot.sunnypilot.hba.detector import VisionDetection
from openpilot.sunnypilot.hba.ipc import CMD_HIGH_BEAM, CMD_LOW_BEAM, CMD_PASSTHROUGH

# Speed hysteresis (m/s): enables above ~25 mph, holds down to ~18 mph on rural curves
SPEED_ENABLE_MS = 11.2
SPEED_DISABLE_MS = 8.0

# Lead-vehicle veto range (m)
LEAD_VETO_DIST_M = 220.0
LEAD_CLEAR_HOLD_S = 2.0

# Anti-flicker timing (seconds)
TRAFFIC_CLEAR_HOLD_S = 2.5       # Hold low beams after oncoming/taillight clears
URBAN_CLEAR_HOLD_S = 3.0         # Hold low beams after leaving lit town/gas-station corridor
URBAN_ACTIVE_CONFIRM_S = 0.8     # Sustained urban/ambient confirmation before dropping already-ON high beams
MIN_HIGH_BEAM_HOLD_S = 1.5       # Minimum ON time against non-traffic dips (never delays traffic dims)
MIN_LOW_BEAM_HOLD_S = 2.0        # Minimum OFF cooldown before re-enabling even when stock=2
OVERRIDE_DARK_CONFIRM_S = 1.5    # Require 1.5s clean dark vision before turning HIGH from LOW against stock=1
MIN_LOW_BEAM_BEFORE_OVERRIDE_S = 4.0  # Minimum time in LOW before OVERRIDE_FALSE_DIP can re-enable against stock=1
AMBIGUOUS_DEFER_HOLD_S = 2.0     # After deferring to stock for an ambiguous light, wait 2.0s before overriding back HIGH
AMBIGUOUS_ACTIVE_CONFIRM_S = 0.30  # Leaky 0.3s confirmation on ambiguous light before dropping already-ON high beams (traffic is 0ms)
NONCAR_DISTRACTOR_HOLD_S = 2.5   # Hold sign-dip override briefly after the sign passes out of frame so beams don't strobe

# Sharp low-speed turn suppression (intersections / driveways)
SHARP_TURN_STEER_DEG = 60.0
SHARP_TURN_MAX_SPEED_MS = 13.4   # 30 mph


class HbaMode(IntEnum):
  OFF = 0          # Pure stock HBA passthrough
  VETO_ONLY = 1    # Only veto bad stock turn-ons + anti-flicker; never override stock LOW -> HIGH
  SUPPLEMENT = 2   # Full smart HBA: veto bad turn-ons AND override stock false dips on dark clear roads


class HbaReason(IntEnum):
  PASSTHROUGH = 0
  STALK_INACTIVE = 1
  MANUAL_OVERRIDE = 2
  LOW_SPEED = 3
  LEAD_VEHICLE = 4
  VISION_ONCOMING = 5
  VISION_TAILLIGHT = 6
  URBAN_LIT = 7
  SHARP_TURN = 8
  TRAFFIC_HOLD = 9
  STOCK_DIM_DEFER = 10      # Stock dimmed & ambiguous corridor light -> trust stock
  STOCK_HIGH_OK = 11        # Stock wants HIGH and all checks clear
  OVERRIDE_FALSE_DIP = 12   # Stock dipped for sign/porch light; vision+leads confirm dark clear road -> HIGH
  STOCK_LOW_WAIT = 13       # Stock is LOW and road not dark/confirmed clear enough to override


@dataclass(frozen=True)
class HbaInputs:
  mono_time: float
  v_ego: float
  steering_angle_deg: float
  hba_control_mode: bool
  headlamp_low: bool
  headlamp_high: bool
  headlamp_high_sw: bool
  stock_hba_state: int      # 1 = stock LOW, 2 = stock HIGH
  lead_present: bool
  lead_dist_m: float
  vision: VisionDetection | None
  urban_map_suppress: bool = False  # Optional OSM residential/low-speed-limit suppression
  blindspot_active: bool = False    # Left/right BSM radar active (blocks overriding stock=LOW into passing car)


@dataclass(frozen=True)
class HbaOutput:
  desired_state: int        # CMD_PASSTHROUGH(0), CMD_LOW_BEAM(1), CMD_HIGH_BEAM(2)
  reason: HbaReason
  confidence: float


class HbaController:
  def __init__(self, mode: HbaMode = HbaMode.SUPPLEMENT):
    self.mode = mode
    self._high_beam_active = False
    self._speed_allowed = False
    self._last_traffic_t = -1e9
    self._last_lead_t = -1e9
    self._last_urban_t = -1e9
    self._urban_accum_s = 0.0
    self._last_ambiguous_t = -1e9
    self._ambiguous_accum_s = 0.0
    self._last_update_t: float | None = None
    self._last_noncar_t = -1e9
    self._last_high_on_t = -1e9
    self._last_high_off_t = -1e9
    self._dark_clear_since_t: float | None = None
    self._prev_stock_high = False

  def reset(self) -> None:
    self._high_beam_active = False
    self._speed_allowed = False
    self._last_traffic_t = -1e9
    self._last_lead_t = -1e9
    self._last_urban_t = -1e9
    self._urban_accum_s = 0.0
    self._last_ambiguous_t = -1e9
    self._ambiguous_accum_s = 0.0
    self._last_update_t = None
    self._last_noncar_t = -1e9
    self._last_high_on_t = -1e9
    self._last_high_off_t = -1e9
    self._dark_clear_since_t = None
    self._prev_stock_high = False

  def _set_low(self, t: float) -> None:
    if self._high_beam_active:
      self._last_high_off_t = t
    self._high_beam_active = False
    self._ambiguous_accum_s = 0.0
    self._urban_accum_s = 0.0

  def update(self, inp: HbaInputs) -> HbaOutput:
    t = inp.mono_time
    dt = min(max(t - self._last_update_t, 0.0), 0.5) if self._last_update_t is not None else 0.1
    self._last_update_t = t
    if self.mode == HbaMode.OFF:
      self._high_beam_active = inp.stock_hba_state == 2
      return HbaOutput(CMD_PASSTHROUGH, HbaReason.PASSTHROUGH, 1.0)

    # Driver stalk / manual override always takes immediate precedence
    if inp.headlamp_high_sw:
      self._high_beam_active = True
      return HbaOutput(CMD_PASSTHROUGH, HbaReason.MANUAL_OVERRIDE, 1.0)

    if not inp.hba_control_mode or not inp.headlamp_low:
      self._high_beam_active = False
      self._dark_clear_since_t = None
      return HbaOutput(CMD_PASSTHROUGH, HbaReason.STALK_INACTIVE, 1.0)

    # Speed hysteresis
    if inp.v_ego >= SPEED_ENABLE_MS:
      self._speed_allowed = True
    elif inp.v_ego < SPEED_DISABLE_MS:
      self._speed_allowed = False

    stock_high = inp.stock_hba_state == 2
    stock_just_dimmed = self._prev_stock_high and not stock_high
    self._prev_stock_high = stock_high

    vis = inp.vision
    lead_blocking = inp.lead_present and inp.lead_dist_m <= LEAD_VETO_DIST_M
    if lead_blocking:
      self._last_lead_t = t

    vision_oncoming = bool(vis is not None and vis.oncoming_vehicle)
    vision_taillight = bool(vis is not None and vis.taillight_vehicle)
    if vision_oncoming or vision_taillight:
      self._last_traffic_t = t

    urban_now = inp.urban_map_suppress or bool(vis is not None and vis.urban_lit)
    if urban_now:
      self._urban_accum_s = min(1.5, self._urban_accum_s + dt)
    else:
      self._urban_accum_s = max(0.0, self._urban_accum_s - 0.5 * dt)

    high_hold_active = self._high_beam_active and (t - self._last_high_on_t) < MIN_HIGH_BEAM_HOLD_S
    urban_trigger = (
      urban_now
      if not self._high_beam_active
      else (self._urban_accum_s >= URBAN_ACTIVE_CONFIRM_S and not high_hold_active)
    )
    if urban_trigger:
      self._last_urban_t = t

    if vis is not None and vis.ambiguous_corridor_light:
      self._last_ambiguous_t = t
      self._ambiguous_accum_s = min(1.0, self._ambiguous_accum_s + dt)
    else:
      self._ambiguous_accum_s = max(0.0, self._ambiguous_accum_s - 0.5 * dt)

    strong_distractor_now = (
      vis is not None
      and (
        (vis.strong_distractor_count >= 1)
        if vis.strong_distractor_count is not None
        else (vis.noncar_light_count >= 2)
      )
    )
    if strong_distractor_now:
      self._last_noncar_t = t

    # Track how long the road has been continuously dark & 100% clear of all corridor lights
    # Never initiate an override from LOW if >=2 overhead lights are visible or BSM sees a vehicle beside us.
    vision_clean_dark_hold = (
      vis is not None
      and vis.is_dark_road
      and not vis.oncoming_vehicle
      and not vis.taillight_vehicle
      and not lead_blocking
      and not urban_trigger
      and not inp.blindspot_active
    )
    vision_clean_dark = (
      vision_clean_dark_hold
      and vis.overhead_light_count <= 1
      and not vis.ambiguous_corridor_light
    )
    if vision_clean_dark:
      if self._dark_clear_since_t is None:
        self._dark_clear_since_t = t
    else:
      self._dark_clear_since_t = None

    # --- HARD VETOES (0 ms instant dim, never override) ---
    if not self._speed_allowed:
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.LOW_SPEED, 1.0)

    if abs(inp.steering_angle_deg) >= SHARP_TURN_STEER_DEG and inp.v_ego <= SHARP_TURN_MAX_SPEED_MS:
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.SHARP_TURN, 1.0)

    if vision_oncoming:
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.VISION_ONCOMING, 1.0)

    if vision_taillight:
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.VISION_TAILLIGHT, 1.0)

    if lead_blocking:
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.LEAD_VEHICLE, 1.0)

    if urban_trigger:
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.URBAN_LIT, 1.0)

    # --- ANTI-FLICKER HOLD TIMERS ---
    if (t - self._last_traffic_t) < TRAFFIC_CLEAR_HOLD_S:
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.TRAFFIC_HOLD, 1.0)

    if (t - self._last_lead_t) < LEAD_CLEAR_HOLD_S:
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.TRAFFIC_HOLD, 1.0)

    if (t - self._last_urban_t) < URBAN_CLEAR_HOLD_S:
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.URBAN_LIT, 1.0)

    # --- ALLOW / SUPPLEMENT LOGIC ---
    if stock_high:
      if not self._high_beam_active and (t - self._last_high_off_t) < MIN_LOW_BEAM_HOLD_S:
        return HbaOutput(CMD_LOW_BEAM, HbaReason.TRAFFIC_HOLD, 1.0)
      if not self._high_beam_active:
        self._last_high_on_t = t
      self._high_beam_active = True
      return HbaOutput(CMD_HIGH_BEAM, HbaReason.STOCK_HIGH_OK, 1.0)

    # Stock HBA wants LOW (1). In VETO_ONLY mode, always respect stock LOW.
    if self.mode == HbaMode.VETO_ONLY or vis is None:
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.STOCK_LOW_WAIT, 0.5)

    # If there is an ambiguous corridor light and stock dimmed, defer to stock for safety:
    # - From LOW: defer immediately and hold for AMBIGUOUS_DEFER_HOLD_S so edge flicker never strobes.
    # - While already HIGH: use leaky 0.3s confirmation so 1-2 frame sign reflections don't blink,
    #   while flickering distant cars dim promptly instead of resetting on single-frame dropouts!
    amb_sustained = self._ambiguous_accum_s >= AMBIGUOUS_ACTIVE_CONFIRM_S
    if (not self._high_beam_active and (vis.ambiguous_corridor_light or (t - self._last_ambiguous_t) < AMBIGUOUS_DEFER_HOLD_S)) or (
      self._high_beam_active and amb_sustained
    ):
      self._set_low(t)
      return HbaOutput(CMD_LOW_BEAM, HbaReason.STOCK_DIM_DEFER, 0.8)

    # Vision + leads confirm a pitch-black road with ZERO corridor lights, ZERO blindspot car, AND a substantial
    # non-car distractor (road sign / construction barrel / streetlight — NOT a single tiny guardrail reflector!)
    # explaining why stock HBA falsely dipped.
    # Enforce MIN_LOW_BEAM_BEFORE_OVERRIDE_S when turning ON from LOW against stock=1 to prevent self-reflection strobing!
    has_false_dip_distractor = (
      strong_distractor_now
      or (self._high_beam_active and (t - self._last_noncar_t) < NONCAR_DISTRACTOR_HOLD_S)
    )
    low_hold_satisfied = (t - self._last_high_off_t) >= MIN_LOW_BEAM_BEFORE_OVERRIDE_S
    dark_confirmed = (
      self._dark_clear_since_t is not None
      and (t - self._dark_clear_since_t) >= OVERRIDE_DARK_CONFIRM_S
      and low_hold_satisfied
    )
    if (not inp.blindspot_active) and (
      (has_false_dip_distractor and (dark_confirmed or (self._high_beam_active and vision_clean_dark_hold)))
      or (high_hold_active and vision_clean_dark_hold)
    ):
      if not self._high_beam_active:
        self._last_high_on_t = t
      self._high_beam_active = True
      return HbaOutput(CMD_HIGH_BEAM, HbaReason.OVERRIDE_FALSE_DIP, 0.95)

    self._set_low(t)
    return HbaOutput(CMD_LOW_BEAM, HbaReason.STOCK_LOW_WAIT, 0.7)
