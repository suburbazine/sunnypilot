"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from opendbc.car import structs


class ButtonStateTracker:
  __slots__ = ('pressed', 'release_toggle')

  def __init__(self) -> None:
    self.pressed: int = 0
    self.release_toggle: int = 0

  def update(self, CS: structs.CarState, button_events=None) -> None:
    if button_events is None:
      button_events = CS.buttonEvents
    if not len(button_events):
      return
    pressed = self.pressed
    release_toggle = self.release_toggle
    for b in button_events:
      bit = 1 << b.type.raw
      if b.pressed:
        pressed |= bit
      else:
        pressed &= ~bit
        release_toggle ^= bit
    self.pressed = pressed
    self.release_toggle = release_toggle

  def publish(self, ss_sp) -> None:
    ss_sp.buttonsPressed = self.pressed
    ss_sp.buttonsReleaseToggle = self.release_toggle
