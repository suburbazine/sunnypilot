"""
Hyundai/Kia C-CAN Instrument Cluster Chime Engine (`0x485` `LFAHDA_MFC` `HDA_Chime`).

Drives `LFAHDA_MFC` (CAN ID `0x485`, 4 bytes, native 20 Hz, bit 7 of byte 0 = `HDA_Chime`)
at `soundd`'s 20 Hz (50 ms/tick) loop cadence so every Sunnypilot onboard alert and Mando ECS
voice cue produces an unmistakable instrument-cluster chime without displaying dash icons/text.

Safety & bus hygiene:
  - Emits ZERO frames when idle.
  - Strictly emits only `0x80 00 00 00` (ON) or `0x00 00 00 00` (OFF) via `send_hda_chime_frame`.
  - Always flushes `CLEAR_OFF_TICKS` (4 frames = 200 ms) of `0x00 00 00 00` after every ON pulse
    so the cluster's rising-edge chime detector resets cleanly and never latches ON.
  - Inserts `PREEMPT_OFF_TICKS` (3 frames = 150 ms) of OFF if a higher-priority alert preempts
    an in-flight ON pulse so the cluster always sees a crisp `1 -> 0 -> 1` edge.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

from openpilot.sunnypilot.mando_ecs.can_bridge import send_hda_chime_frame

# Match `cereal/log.capnp` (SelfdriveState.AudibleAlert) & `cereal/custom.capnp` (SelfdriveStateSP.AudibleAlert)
ALERT_NONE = 0
ALERT_ENGAGE = 1
ALERT_DISENGAGE = 2
ALERT_REFUSE = 3
ALERT_WARNING_SOFT = 4
ALERT_WARNING_IMMEDIATE_SYSTEM = 5
ALERT_WARNING_IMMEDIATE = ALERT_WARNING_IMMEDIATE_SYSTEM  # legacy alias
ALERT_PROMPT = 6
ALERT_PROMPT_REPEAT = 7
ALERT_PROMPT_DISTRACTED = 8
ALERT_PRE_ALERT = 9
ALERT_COMPLETE = 10
ALERT_WARNING_IMMEDIATE_USER = 11
ALERT_PROMPT_SINGLE_LOW = 31
ALERT_PROMPT_SINGLE_HIGH = 32

TICK_HZ = 20
CLEAR_OFF_TICKS = 4    # 200 ms trailing OFF clear frames after any ON pulse
PREEMPT_OFF_TICKS = 3  # 150 ms OFF gap when a new alert preempts an active ON pulse


@dataclass(frozen=True)
class ChimePattern:
  """Sequence of `(active, ticks_at_20hz)` segments."""
  segments: tuple[tuple[bool, int], ...]
  loop: bool = False


# Distinct cluster-chime cadences for all Sunnypilot AudibleAlert + AudibleAlertSP tones
SP_ALERT_PATTERNS: dict[int, ChimePattern] = {
  # One-shot cues
  ALERT_ENGAGE: ChimePattern(((True, 4),), loop=False),                               # 1x crisp chime (200 ms)
  ALERT_DISENGAGE: ChimePattern(((True, 4), (False, 5), (True, 4)), loop=False),      # 2x chimes (200/250/200 ms)
  ALERT_REFUSE: ChimePattern(((True, 4), (False, 4), (True, 4)), loop=False),         # 2x quick chimes (200/200/200 ms)
  ALERT_PROMPT: ChimePattern(((True, 4), (False, 5), (True, 4)), loop=False),         # 2x chimes (200/250/200 ms)
  ALERT_PRE_ALERT: ChimePattern(((True, 4),), loop=False),                            # 1x crisp chime (200 ms)
  ALERT_COMPLETE: ChimePattern(((True, 4),), loop=False),                             # 1x crisp chime (200 ms)
  ALERT_PROMPT_SINGLE_LOW: ChimePattern(((True, 6),), loop=False),                    # 1x longer chime (300 ms)
  ALERT_PROMPT_SINGLE_HIGH: ChimePattern(((True, 4),), loop=False),                   # 1x crisp chime (200 ms)
  # Looping warnings (repeat until alert clears)
  ALERT_PROMPT_REPEAT: ChimePattern(((True, 4), (False, 16)), loop=True),             # 1.00 s cadence
  ALERT_PROMPT_DISTRACTED: ChimePattern(((True, 4), (False, 12)), loop=True),         # 0.80 s cadence
  ALERT_WARNING_SOFT: ChimePattern(((True, 4), (False, 8)), loop=True),               # 0.60 s cadence
  ALERT_WARNING_IMMEDIATE_SYSTEM: ChimePattern(((True, 4), (False, 5)), loop=True),   # 0.45 s urgent cadence
  ALERT_WARNING_IMMEDIATE_USER: ChimePattern(((True, 4), (False, 5)), loop=True),     # 0.45 s urgent cadence
}

DEFAULT_ONE_SHOT_PATTERN = ChimePattern(((True, 4),), loop=False)
ECS_WAKE_PATTERN = ChimePattern(((True, 4),), loop=False)                             # 1x chime on "suspension" wake
ECS_CONFIRM_PATTERN = ChimePattern(((True, 4), (False, 5), (True, 4)), loop=False)    # 2x chimes on applied ECS command


class ClusterChimeController:
  """20 Hz state machine emitting `0x485` `HDA_Chime` frames on demand."""

  def __init__(
    self,
    enabled: bool = True,
    send_fn: Callable[[bool], bool] = send_hda_chime_frame,
  ):
    self._enabled: bool = bool(enabled)
    self._send_fn = send_fn
    self._segments: deque[list[object]] = deque()  # [active: bool, ticks_left: int]
    self._loop_pattern: ChimePattern | None = None
    self._last_tx_active: bool = False
    self._clear_off_remaining: int = 0

  @property
  def enabled(self) -> bool:
    return self._enabled

  @property
  def active(self) -> bool:
    return bool(self._segments) or self._loop_pattern is not None or self._clear_off_remaining > 0

  def set_enabled(self, enabled: bool) -> None:
    enabled = bool(enabled)
    if self._enabled == enabled:
      return
    self._enabled = enabled
    if not enabled:
      # Cancel active pattern cleanly; any pending `_clear_off_remaining` still flushes OFF frames
      self._segments.clear()
      self._loop_pattern = None

  def _start_pattern(self, pattern: ChimePattern) -> None:
    if not self._enabled:
      return
    self._segments.clear()
    self._loop_pattern = pattern if pattern.loop else None
    if self._last_tx_active:
      # Force a clean falling edge before the new rising edge so CLU re-triggers chime
      self._segments.append([False, PREEMPT_OFF_TICKS])
    for state, ticks in pattern.segments:
      if ticks > 0:
        self._segments.append([bool(state), int(ticks)])

  def trigger_alert(self, alert_id: int) -> None:
    alert_id = int(alert_id)
    if alert_id == ALERT_NONE:
      self.stop_looping()
      return
    pattern = SP_ALERT_PATTERNS.get(alert_id, DEFAULT_ONE_SHOT_PATTERN)
    self._start_pattern(pattern)

  def trigger_ecs_clip(self, clip_name: str) -> None:
    if not clip_name:
      return
    pattern = ECS_WAKE_PATTERN if clip_name == "wake" else ECS_CONFIRM_PATTERN
    self._start_pattern(pattern)

  def stop_looping(self) -> None:
    """Stop any repeating warning chime cleanly while letting one-shot cues finish."""
    if self._loop_pattern is not None:
      self._loop_pattern = None
      self._segments.clear()

  def _emit(self, active: bool) -> bool:
    self._send_fn(active)
    self._last_tx_active = active
    if active:
      self._clear_off_remaining = CLEAR_OFF_TICKS
    elif self._clear_off_remaining > 0:
      self._clear_off_remaining -= 1
    return active

  def step(self) -> bool | None:
    """Advance one 50 ms (20 Hz) tick. Returns transmitted `HDA_Chime` bit, or `None` when idle."""
    if not self._segments and self._enabled and self._loop_pattern is not None:
      for state, ticks in self._loop_pattern.segments:
        if ticks > 0:
          self._segments.append([bool(state), int(ticks)])

    if self._segments:
      seg = self._segments[0]
      state = bool(seg[0])
      ticks_left = int(seg[1]) - 1
      if ticks_left <= 0:
        self._segments.popleft()
      else:
        seg[1] = ticks_left
      return self._emit(state)

    if self._clear_off_remaining > 0:
      return self._emit(False)

    return None

  def flush_off(self) -> None:
    """Best-effort immediate OFF frame on process shutdown if last TX was ON."""
    self._segments.clear()
    self._loop_pattern = None
    if self._last_tx_active or self._clear_off_remaining > 0:
      self._send_fn(False)
      self._last_tx_active = False
      self._clear_off_remaining = 0
