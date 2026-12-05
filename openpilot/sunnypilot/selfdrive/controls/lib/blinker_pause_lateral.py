"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from opendbc.car.structs import car

from openpilot.common.constants import CV
from openpilot.common.params import Params


class BlinkerPauseLateral:
  def __init__(self):
    self.params = Params()

    self.enabled = self.params.get_bool("BlinkerPauseLateralControl")
    self.is_metric = self.params.get_bool("IsMetric")
    self.min_speed = 0
    self.reengage_delay = 0
    self.blinker_off_timer = 0.0

  def get_params(self) -> None:
    enabled = self.params.get_bool("BlinkerPauseLateralControl")
    self.enabled = enabled
    if enabled:
      self.is_metric = self.params.get_bool("IsMetric")
      self.min_speed = self.params.get("BlinkerMinLateralControlSpeed", return_default=True)
      self.reengage_delay = self.params.get("BlinkerLateralReengageDelay", return_default=True)

  def update(self, CS: car.CarState, DT_CTRL: float = 0.01) -> bool:
    if not self.enabled:
      return False

    one_blinker = CS.leftBlinker != CS.rightBlinker
    if one_blinker:
      speed_factor = CV.KPH_TO_MS if self.is_metric else CV.MPH_TO_MS
      if CS.vEgo < self.min_speed * speed_factor:
        self.blinker_off_timer = self.reengage_delay
        return True

    if self.blinker_off_timer > 0:
      self.blinker_off_timer -= DT_CTRL
      return self.blinker_off_timer > 0

    return False
