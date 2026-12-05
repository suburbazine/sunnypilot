import copy
import os
import json
from collections import defaultdict
from dataclasses import dataclass, field

from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.selfdrive.selfdrived.events import Alert
from openpilot.sunnypilot.selfdrive.selfdrived.events_base import EmptyAlert


with open(os.path.join(BASEDIR, "openpilot/selfdrive/selfdrived/alerts_offroad.json")) as f:
  OFFROAD_ALERTS = json.load(f)


def set_offroad_alert(alert: str, show_alert: bool, extra_text: str | None = None) -> None:
  if show_alert:
    a = copy.copy(OFFROAD_ALERTS[alert])
    a['extra'] = extra_text or ''
    Params().put(alert, a, block=True)
  else:
    Params().remove(alert)


@dataclass(slots=True)
class AlertEntry:
  alert: Alert | None = None
  start_frame: int = -1
  end_frame: int = -1
  added_frame: int = -1
  _in_active: bool = field(default=False, init=False, repr=False, compare=False)
  _order: int = field(default=0, init=False, repr=False, compare=False)

  def active(self, frame: int) -> bool:
    return frame <= self.end_frame

  def just_added(self, frame: int) -> bool:
    return self.active(frame) and frame == (self.added_frame + 1)


class AlertManager:
  def __init__(self):
    self.alerts: dict[str, AlertEntry] = defaultdict(AlertEntry)
    self.current_alert = EmptyAlert
    self._active_entries: list[AlertEntry] = []
    self._last_frame: int = -1
    self._next_order: int = 0

  def add_many(self, frame: int, alerts: list[Alert]) -> None:
    if not alerts:
      return
    alerts_dict = self.alerts
    active_entries = self._active_entries
    for alert in alerts:
      atype = alert.alert_type
      entry = alerts_dict.get(atype)
      if entry is None:
        entry = AlertEntry()
        entry._order = self._next_order
        self._next_order += 1
        alerts_dict[atype] = entry
      entry.alert = alert
      if not (frame <= entry.end_frame and frame == entry.added_frame + 1):
        entry.start_frame = frame
      min_end_frame = entry.start_frame + alert.duration
      next_frame = frame + 1
      entry.end_frame = next_frame if next_frame >= min_end_frame else min_end_frame
      entry.added_frame = frame
      if not entry._in_active:
        entry._in_active = True
        active_entries.append(entry)

  def process_alerts(self, frame: int, clear_event_types: set | frozenset):
    if frame < self._last_frame:
      # Fallback for non-monotonic frames to guarantee exact equivalence
      active_entries = []
      for v in self.alerts.values():
        if v.alert is not None:
          v._in_active = True
          active_entries.append(v)
      self._active_entries = active_entries
    else:
      active_entries = self._active_entries
    self._last_frame = frame

    if not active_entries:
      self.current_alert = EmptyAlert
      return

    best_alert: Alert | None = None
    best_priority = -1
    best_start_frame = -1
    best_order = -1
    write_idx = 0
    has_clears = bool(clear_event_types)

    for v in active_entries:
      alert = v.alert
      if alert is None:
        v._in_active = False
        continue

      if has_clears and alert.event_type in clear_event_types:
        v.end_frame = -1
        v._in_active = False
        continue

      if frame <= v.end_frame:
        active_entries[write_idx] = v
        write_idx += 1
        p = alert.priority
        sf = v.start_frame
        if (best_alert is None or p > best_priority or
            (p == best_priority and (sf > best_start_frame or (sf == best_start_frame and v._order < best_order)))):
          best_alert = alert
          best_priority = p
          best_start_frame = sf
          best_order = v._order
      else:
        v._in_active = False

    if write_idx < len(active_entries):
      del active_entries[write_idx:]

    self.current_alert = best_alert if best_alert is not None else EmptyAlert
