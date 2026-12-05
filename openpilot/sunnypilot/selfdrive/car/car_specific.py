"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from openpilot.cereal import log, custom
from opendbc.car import structs

from opendbc.car.chrysler.values import RAM_DT
from openpilot.selfdrive.selfdrived.events import Events
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP

EventName = log.OnroadEvent.EventName
EventNameSP = custom.OnroadEventSP.EventName
GearShifter = structs.CarState.GearShifter


class CarSpecificEventsSP:
  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP):
    self.CP = CP
    self.CP_SP = CP_SP

    brand = CP.brand
    self._is_chrysler = brand == 'chrysler'
    self._is_ram_dt = self._is_chrysler and (CP.carFingerprint in RAM_DT)
    self._min_enable_speed = float(CP.minEnableSpeed)
    self._is_toyota_gas_interceptor = (
      brand == 'toyota'
      and bool(CP.openpilotLongitudinalControl)
      and bool(CP_SP.enableGasInterceptor)
    )

    self.low_speed_alert = False

  def update(self, CS: structs.CarState, events: Events, events_sp: EventsSP | None = None):
    if events_sp is None:
      events_sp = EventsSP()

    if self._is_chrysler:
      if self._is_ram_dt:
        # remove belowSteerSpeed event from CarSpecificEvents as RAM_DT uses a different logic
        if events.has(EventName.belowSteerSpeed):
          events.remove(EventName.belowSteerSpeed)

        # TODO-SP: use if/elif to have the gear shifter condition takes precedence over the speed condition
        # TODO-SP: add 1 m/s hysteresis
        if CS.vEgo >= self._min_enable_speed:
          self.low_speed_alert = False
        if self._min_enable_speed >= 14.5 and CS.gearShifter != GearShifter.drive:
          self.low_speed_alert = True
      if self.low_speed_alert:
        events.add(EventName.belowSteerSpeed)

    elif self._is_toyota_gas_interceptor:
      if CS.cruiseState.standstill and not CS.brakePressed:
        if events.has(EventName.resumeRequired):
          events.remove(EventName.resumeRequired)

    return events_sp
