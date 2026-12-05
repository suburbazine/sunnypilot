"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.cereal import log

from opendbc.car import structs
from openpilot.common.params import Params


class LagdToggle:
  def __init__(self, CP: structs.CarParams):
    self.CP = CP
    self.params = Params()
    self.lag = 0.0
    self._last_cached_lag: float | None = None

    self.lagd_toggle = self.params.get_bool("LagdToggle")
    self.software_delay = self.params.get("LagdToggleDelay", return_default=True)

  def read_params(self) -> None:
    self.lagd_toggle = self.params.get_bool("LagdToggle")
    self.software_delay = self.params.get("LagdToggleDelay", return_default=True)

  def update(self, lag_msg: log.LateralDelay) -> None:
    self.read_params()

    if not self.lagd_toggle:
      new_lag = self.CP.steerActuatorDelay + self.software_delay
    else:
      new_lag = lag_msg.lateralDelay.lateralDelay

    self.lag = new_lag
    if self._last_cached_lag != new_lag:
      self.params.put("LagdValueCache", new_lag)
      self._last_cached_lag = new_lag
