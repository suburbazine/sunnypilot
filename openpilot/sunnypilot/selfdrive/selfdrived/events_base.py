import bisect
from enum import IntEnum
from abc import abstractmethod
from collections.abc import Callable

from openpilot.cereal import log
from opendbc.car.structs import car
import openpilot.cereal.messaging as messaging
from openpilot.common.realtime import DT_CTRL
from openpilot.common.hardware import HARDWARE

AlertSize = log.SelfdriveState.AlertSize
AlertStatus = log.SelfdriveState.AlertStatus
VisualAlert = car.CarControl.HUDControl.VisualAlert
AudibleAlert = log.SelfdriveState.AudibleAlert

_IS_MICI = HARDWARE.get_device_type() == 'mici'


# Alert priorities
class Priority(IntEnum):
  LOWEST = 0
  LOWER = 1
  LOW = 2
  MID = 3
  HIGH = 4
  HIGHEST = 5


# Event types
class ET:
  ENABLE = 'enable'
  PRE_ENABLE = 'preEnable'
  OVERRIDE_LATERAL = 'overrideLateral'
  OVERRIDE_LONGITUDINAL = 'overrideLongitudinal'
  NO_ENTRY = 'noEntry'
  WARNING = 'warning'
  USER_DISABLE = 'userDisable'
  SOFT_DISABLE = 'softDisable'
  IMMEDIATE_DISABLE = 'immediateDisable'
  PERMANENT = 'permanent'


class Alert:
  __slots__ = (
    'alert_text_1',
    'alert_text_2',
    'alert_status',
    'alert_size',
    'priority',
    'visual_alert',
    'audible_alert',
    'duration',
    'creation_delay',
    'alert_type',
    'event_type',
  )

  def __init__(self,
               alert_text_1: str,
               alert_text_2: str,
               alert_status: log.SelfdriveState.AlertStatus,
               alert_size: log.SelfdriveState.AlertSize,
               priority: Priority,
               visual_alert: car.CarControl.HUDControl.VisualAlert,
               audible_alert: log.SelfdriveState.AudibleAlert,
               duration: float,
               creation_delay: float = 0.):

    self.alert_text_1 = alert_text_1
    self.alert_text_2 = alert_text_2
    self.alert_status = alert_status
    self.alert_size = alert_size
    self.priority = priority
    self.visual_alert = visual_alert
    self.audible_alert = audible_alert

    self.duration = int(duration / DT_CTRL)

    self.creation_delay = creation_delay

    self.alert_type = ""
    self.event_type: str | None = None

  def __str__(self) -> str:
    return f"{self.alert_text_1}/{self.alert_text_2} {self.priority} {self.visual_alert} {self.audible_alert}"

  def __gt__(self, alert2) -> bool:
    if not isinstance(alert2, Alert):
      return False
    return self.priority > alert2.priority


class AlertBase(Alert):
  __slots__ = ()

  def __init__(self, alert_text_1: str, alert_text_2: str, alert_status: log.SelfdriveState.AlertStatus,
               alert_size: log.SelfdriveState.AlertSize, priority: Priority,
               visual_alert: car.CarControl.HUDControl.VisualAlert,
               audible_alert: log.SelfdriveState.AudibleAlert, duration: float):
    super().__init__(alert_text_1, alert_text_2, alert_status, alert_size, priority, visual_alert, audible_alert, duration)


AlertCallbackType = Callable[[car.CarParams, car.CarState, messaging.SubMaster, bool, int, log.ControlsState], Alert]


# ********** alert callback functions **********


def wrong_car_mode_alert(CP: car.CarParams, CS: car.CarState, sm: messaging.SubMaster, metric: bool, soft_disable_time: int, personality) -> Alert:
  text = "Enable Adaptive Cruise to Engage"
  if CP.brand == "honda":
    text = "Enable Main Switch to Engage"
  return NoEntryAlert(text)


class EventsBase:
  # Subclasses may bind these class attributes directly to avoid per-call virtual dispatch.
  _events_mapping: dict[int, dict[str, Alert | AlertCallbackType]] | None = None
  _event_names: dict[int, str] | None = None
  _event_msg_type = None
  _alert_type_cache: dict[tuple[int, str], str] | None = None

  def __init__(self):
    self.events: list[int] = []
    self.static_events: list[int] = []
    # Sparse nonzero counters (missing keys implicitly have count 0)
    self.event_counters: dict[int, int] = {}

  @property
  def names(self) -> list[int]:
    return self.events

  def __len__(self) -> int:
    return len(self.events)

  def add(self, event_name: int, static: bool = False) -> None:
    if static:
      bisect.insort(self.static_events, event_name)
    events = self.events
    if not events or event_name >= events[-1]:
      events.append(event_name)
    else:
      bisect.insort(events, event_name)

  def add_many(self, event_names) -> None:
    if not event_names:
      return
    events = self.events
    if not events:
      events.extend(event_names)
      if len(events) > 1:
        events.sort()
      return
    for event_name in event_names:
      if event_name >= events[-1]:
        events.append(event_name)
      else:
        bisect.insort(events, event_name)

  def clear(self) -> None:
    events = self.events
    if events:
      prev = self.event_counters
      self.event_counters = {e: prev.get(e, 0) + 1 for e in events}
    elif self.event_counters:
      self.event_counters = {}
    self.events = self.static_events.copy() if self.static_events else []

  def contains(self, event_type: str) -> bool:
    events = self.events
    if not events:
      return False
    mapping = self._events_mapping
    if mapping is None:
      mapping = self.get_events_mapping()
    for e in events:
      ev_map = mapping.get(e)
      if ev_map is not None and event_type in ev_map:
        return True
    return False

  def create_alerts(self, event_types: list[str], callback_args=None):
    events = self.events
    if not events or not event_types:
      return []
    if callback_args is None:
      callback_args = []

    mapping = self._events_mapping
    if mapping is None:
      mapping = self.get_events_mapping()
    event_names = self._event_names
    alert_type_cache = self._alert_type_cache
    counters = self.event_counters

    ret = []
    for e in events:
      ev_map = mapping[e]
      if not ev_map:
        continue
      for et in event_types:
        alert = ev_map.get(et)
        if alert is not None:
          if not isinstance(alert, Alert):
            alert = alert(*callback_args)

          if alert.creation_delay <= 0. or DT_CTRL * (counters.get(e, 0) + 1) >= alert.creation_delay:
            if alert_type_cache is not None:
              key = (e, et)
              atype = alert_type_cache.get(key)
              if atype is None:
                name = event_names[e] if event_names is not None else self.get_event_name(e)
                atype = f"{name}/{et}"
                alert_type_cache[key] = atype
              alert.alert_type = atype
            else:
              alert.alert_type = f"{self.get_event_name(e)}/{et}"
            alert.event_type = et
            ret.append(alert)
    return ret

  def add_from_msg(self, events):
    if not events:
      return
    ev_list = self.events
    for e in events:
      raw = e.name.raw
      if not ev_list or raw >= ev_list[-1]:
        ev_list.append(raw)
      else:
        bisect.insort(ev_list, raw)

  def to_msg(self):
    events = self.events
    if not events:
      return []
    mapping = self._events_mapping
    if mapping is None:
      mapping = self.get_events_mapping()
    msg_type = self._event_msg_type
    if msg_type is None:
      msg_type = self.get_event_msg_type()
    ret = []
    for event_name in events:
      event = msg_type.new_message()
      event.name = event_name
      ev_map = mapping.get(event_name)
      if ev_map:
        for event_type in ev_map:
          setattr(event, event_type, True)
      ret.append(event)
    return ret

  def fill_msg(self, msg_list) -> None:
    events = self.events
    if not events:
      return
    mapping = self._events_mapping
    if mapping is None:
      mapping = self.get_events_mapping()
    for i, event_name in enumerate(events):
      event = msg_list[i]
      event.name = event_name
      ev_map = mapping.get(event_name)
      if ev_map:
        for event_type in ev_map:
          setattr(event, event_type, True)

  def has(self, event_name: int) -> bool:
    return event_name in self.events

  def contains_in_list(self, events_list) -> bool:
    events = self.events
    if not events:
      return False
    for event_name in events:
      if event_name in events_list:
        return True
    return False

  def remove(self, event_name: int, static: bool = False) -> None:
    if static and event_name in self.static_events:
      self.static_events.remove(event_name)

    events = self.events
    if events and event_name in events:
      self.event_counters[event_name] = self.event_counters.get(event_name, 0) + 1
      events.remove(event_name)

  def remove_from(self, event_names: frozenset[int]) -> None:
    events = self.events
    if not events:
      return
    if len(events) == 1:
      e = events[0]
      if e in event_names:
        self.event_counters[e] = self.event_counters.get(e, 0) + 1
        events.clear()
      return
    removed: set[int] | None = None
    new_events = None
    counters = self.event_counters
    for i, e in enumerate(events):
      if e in event_names and (removed is None or e not in removed):
        if removed is None:
          removed = {e}
          new_events = events[:i]
        else:
          removed.add(e)
        counters[e] = counters.get(e, 0) + 1
      elif new_events is not None:
        new_events.append(e)
    if new_events is not None:
      self.events = new_events

  @abstractmethod
  def get_events_mapping(self) -> dict[int, dict[str, Alert | AlertCallbackType]]:
    raise NotImplementedError

  @abstractmethod
  def get_event_name(self, event: int) -> str:
    raise NotImplementedError

  @abstractmethod
  def get_event_msg_type(self):
    raise NotImplementedError


EmptyAlert = Alert("" , "", AlertStatus.normal, AlertSize.none, Priority.LOWEST,
                   VisualAlert.none, AudibleAlert.none, 0)

class NoEntryAlert(Alert):
  __slots__ = ()

  def __init__(self, alert_text_2: str,
               alert_text_1: str = "openpilot Unavailable",
               visual_alert: car.CarControl.HUDControl.VisualAlert=VisualAlert.none,
               priority: Priority = Priority.LOW):
    if _IS_MICI:
      alert_text_1, alert_text_2 = alert_text_2, alert_text_1
    super().__init__(alert_text_1, alert_text_2, AlertStatus.normal,
                     AlertSize.mid, priority, visual_alert,
                     AudibleAlert.refuse, 3.)


class SoftDisableAlert(Alert):
  __slots__ = ()

  def __init__(self, alert_text_2: str):
    super().__init__("TAKE CONTROL IMMEDIATELY", alert_text_2,
                     AlertStatus.userPrompt, AlertSize.full,
                     Priority.MID, VisualAlert.steerRequired,
                     AudibleAlert.warningSoft, 2.)


# less harsh version of SoftDisable, where the condition is user-triggered
class UserSoftDisableAlert(SoftDisableAlert):
  __slots__ = ()

  def __init__(self, alert_text_2: str):
    super().__init__(alert_text_2)
    self.alert_text_1 = "openpilot will disengage"
    self.audible_alert = AudibleAlert.warningImmediateUser


class ImmediateDisableAlert(Alert):
  __slots__ = ()

  def __init__(self, alert_text_2: str):
    super().__init__("TAKE CONTROL IMMEDIATELY", alert_text_2,
                     AlertStatus.critical, AlertSize.full,
                     Priority.HIGHEST, VisualAlert.steerRequired,
                     AudibleAlert.warningImmediateSystem, 4.)


# user-triggered ImmediateDisable, plays the driver sound
class UserImmediateDisableAlert(ImmediateDisableAlert):
  def __init__(self, alert_text_2: str):
    super().__init__(alert_text_2)
    self.audible_alert = AudibleAlert.warningImmediateUser


class EngagementAlert(Alert):
  __slots__ = ()

  def __init__(self, audible_alert: log.SelfdriveState.AudibleAlert):
    super().__init__("", "",
                     AlertStatus.normal, AlertSize.none,
                     Priority.MID, VisualAlert.none,
                     audible_alert, .2)


class NormalPermanentAlert(Alert):
  __slots__ = ()

  def __init__(self, alert_text_1: str, alert_text_2: str = "", duration: float = 0.2, priority: Priority = Priority.LOWER, creation_delay: float = 0.):
    super().__init__(alert_text_1, alert_text_2,
                     AlertStatus.normal, AlertSize.mid if len(alert_text_2) else AlertSize.small,
                     priority, VisualAlert.none, AudibleAlert.none, duration, creation_delay=creation_delay)


class StartupAlert(Alert):
  __slots__ = ()

  def __init__(self, alert_text_1: str, alert_text_2: str = "Always keep hands on wheel and eyes on road", alert_status=AlertStatus.normal):
    alert_size = AlertSize.mid
    if _IS_MICI:
      if alert_text_2 == "Always keep hands on wheel and eyes on road":
        alert_text_2 = ""
      alert_size = AlertSize.small
    super().__init__(alert_text_1, alert_text_2,
                     alert_status, alert_size,
                     Priority.LOWER, VisualAlert.none, AudibleAlert.none, 5.)
