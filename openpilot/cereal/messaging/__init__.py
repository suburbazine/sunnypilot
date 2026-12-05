# must be built with scons
from msgq import fake_event_handle, drain_sock_raw, MultiplePublishersError, IpcError, \
                 Context, Poller, SubSocket, PubSocket, SocketEventHandle, toggle_fake_events, \
                 set_fake_prefix, get_fake_prefix, delete_fake_prefix, wait_for_one_event
import msgq
import os
import capnp
import time

from typing import Union

from openpilot.cereal import log
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.fast_math import MovingAverage

__all__ = (
  "NO_TRAVERSAL_LIMIT",
  "Context",
  "FrequencyTracker",
  "IpcError",
  "MultiplePublishersError",
  "Poller",
  "PubMaster",
  "PubSocket",
  "SocketEventHandle",
  "SubMaster",
  "SubSocket",
  "delete_fake_prefix",
  "drain_sock",
  "drain_sock_raw",
  "fake_event_handle",
  "get_fake_prefix",
  "log_from_bytes",
  "new_message",
  "pub_sock",
  "recv_one",
  "recv_one_or_none",
  "recv_one_retry",
  "recv_sock",
  "reset_context",
  "set_fake_prefix",
  "sub_sock",
  "toggle_fake_events",
  "wait_for_one_event",
)

NO_TRAVERSAL_LIMIT = 2**64-1
_EVENT_NEW_MESSAGE = log.Event.new_message
_EVENT_FROM_BYTES = log.Event.from_bytes


def pub_sock(endpoint: str) -> PubSocket:
  service = SERVICE_LIST.get(endpoint)
  segment_size = service.queue_size if service else 0
  return msgq.pub_sock(endpoint, segment_size)


def sub_sock(endpoint: str, poller: Poller | None = None, addr: str = "127.0.0.1",
             conflate: bool = False, timeout: int | None = None) -> SubSocket:
  service = SERVICE_LIST.get(endpoint)
  segment_size = service.queue_size if service else 0
  return msgq.sub_sock(endpoint, poller=poller, addr=addr, conflate=conflate,
                       timeout=timeout, segment_size=segment_size)


def reset_context():
  msgq.context = Context()


def log_from_bytes(dat: bytes, struct: capnp.lib.capnp._StructModule = log.Event) -> capnp.lib.capnp._DynamicStructReader:
  with struct.from_bytes(dat, traversal_limit_in_words=NO_TRAVERSAL_LIMIT) as msg:
    return msg


def new_message(service: str | None, size: int | None = None, **kwargs) -> capnp.lib.capnp._DynamicStructBuilder:
  if kwargs:
    args = {
      'valid': False,
      'logMonoTime': time.monotonic_ns(),
      **kwargs
    }
    dat = _EVENT_NEW_MESSAGE(**args)
  else:
    dat = _EVENT_NEW_MESSAGE(valid=False, logMonoTime=time.monotonic_ns())
  if service is not None:
    if size is None:
      dat.init(service)
    else:
      dat.init(service, size)
  return dat


def drain_sock(sock: SubSocket, wait_for_one: bool = False) -> list[capnp.lib.capnp._DynamicStructReader]:
  """Receive all message currently available on the queue"""
  msgs = drain_sock_raw(sock, wait_for_one=wait_for_one)
  if not msgs:
    return []
  from_bytes = _EVENT_FROM_BYTES
  out = []
  append = out.append
  for m in msgs:
    with from_bytes(m, traversal_limit_in_words=NO_TRAVERSAL_LIMIT) as msg:
      append(msg)
  return out


# TODO: print when we drop packets?
def recv_sock(sock: SubSocket, wait: bool = False) -> capnp.lib.capnp._DynamicStructReader | None:
  """Same as drain sock, but only returns latest message. Consider using conflate instead."""
  dat = None

  while 1:
    if wait and dat is None:
      recv = sock.receive()
    else:
      recv = sock.receive(non_blocking=True)

    if recv is None:  # Timeout hit
      break

    dat = recv

  if dat is not None:
    dat = log_from_bytes(dat)

  return dat


def recv_one(sock: SubSocket) -> capnp.lib.capnp._DynamicStructReader | None:
  dat = sock.receive()
  if dat is not None:
    dat = log_from_bytes(dat)
  return dat


def recv_one_or_none(sock: SubSocket) -> capnp.lib.capnp._DynamicStructReader | None:
  dat = sock.receive(non_blocking=True)
  if dat is not None:
    dat = log_from_bytes(dat)
  return dat


def recv_one_retry(sock: SubSocket) -> capnp.lib.capnp._DynamicStructReader:
  """Keep receiving until we get a message"""
  while True:
    dat = sock.receive()
    if dat is not None:
      return log_from_bytes(dat)


class _TrackedList(list):
  """List subclass that invokes a callback on any mutation to keep SubMaster caches coherent."""
  __slots__ = ("_on_change",)

  def __init__(self, iterable=(), on_change=None):
    super().__init__(iterable)
    self._on_change = on_change

  def _notify(self) -> None:
    cb = self._on_change
    if cb is not None:
      cb()

  def append(self, value) -> None:
    super().append(value)
    self._notify()

  def extend(self, values) -> None:
    super().extend(values)
    self._notify()

  def insert(self, index, value) -> None:
    super().insert(index, value)
    self._notify()

  def pop(self, index=-1):
    res = super().pop(index)
    self._notify()
    return res

  def remove(self, value) -> None:
    super().remove(value)
    self._notify()

  def clear(self) -> None:
    super().clear()
    self._notify()

  def __setitem__(self, index, value) -> None:
    super().__setitem__(index, value)
    self._notify()

  def __delitem__(self, index) -> None:
    super().__delitem__(index)
    self._notify()

  def __iadd__(self, values):
    res = super().__iadd__(values)
    self._notify()
    return res

  def __imul__(self, n):
    res = super().__imul__(n)
    self._notify()
    return res


class _PyFrequencyTracker:
  __slots__ = ("min_freq", "max_freq", "avg_dt", "recent_avg_dt", "prev_time", "_valid", "_dirty")

  def __init__(self, service_freq: float, update_freq: float, is_poll: bool):
    freq = max(min(service_freq, update_freq), 1.)
    if is_poll:
      min_freq = max_freq = freq
    else:
      max_freq = min(freq, update_freq)
      if service_freq >= 2 * update_freq:
        min_freq = update_freq
      elif update_freq >= 2* service_freq:
        min_freq = freq
      else:
        min_freq = min(freq, freq / 2.)

    self.min_freq = min_freq * 0.8
    self.max_freq = max_freq * 1.2
    self.avg_dt = MovingAverage(int(10 * freq))
    self.recent_avg_dt = MovingAverage(int(freq))
    self.prev_time = 0.0
    self._valid = False
    self._dirty = False

  def record_recv_time(self, cur_time: float) -> None:
    # TODO: Handle case where cur_time is less than prev_time
    prev_time = self.prev_time
    if prev_time > 1e-5:
      dt = cur_time - prev_time

      self.avg_dt.add_value(dt)
      self.recent_avg_dt.add_value(dt)
      self._dirty = True

    self.prev_time = cur_time

  @property
  def valid(self) -> bool:
    if not self._dirty:
      return self._valid

    self._dirty = False
    if self.avg_dt.count == 0:
      self._valid = False
      return False

    avg_freq = 1.0 / self.avg_dt.get_average()
    if self.min_freq <= avg_freq <= self.max_freq:
      self._valid = True
      return True

    avg_freq_recent = 1.0 / self.recent_avg_dt.get_average()
    res = self.min_freq <= avg_freq_recent <= self.max_freq
    self._valid = res
    return res


try:
  from openpilot.common.fast_math_pyx import FrequencyTracker  # type: ignore[import-not-found]
except ImportError:
  FrequencyTracker = _PyFrequencyTracker  # type: ignore[misc]


class SubMaster:
  def __init__(self, services: list[str], poll: str | None = None,
               ignore_alive: list[str] | None = None, ignore_avg_freq: list[str] | None = None,
               ignore_valid: list[str] | None = None, addr: str = "127.0.0.1", frequency: float | None = None):
    self.frame = -1
    self.services = services
    self.seen = dict.fromkeys(services, False)
    self._updated_template = dict.fromkeys(services, False)
    self.updated = self._updated_template.copy()
    self.recv_time = dict.fromkeys(services, 0.0)
    self.recv_frame = dict.fromkeys(services, 0)
    self.sock = {}
    self.data = {}
    self.logMonoTime = dict.fromkeys(services, 0)

    # zero-frequency / on-demand services are always alive and presumed valid; all others must pass checks
    on_demand = {s: SERVICE_LIST[s].frequency <= 1e-5 for s in services}
    self.static_freq_services = {s for s in services if not on_demand[s]}
    self._static_freq_set = frozenset(self.static_freq_services)
    self._static_freq_delays = tuple((s, 10. / SERVICE_LIST[s].frequency) for s in self.static_freq_services)
    self.alive = {s: on_demand[s] for s in services}
    self.freq_ok = {s: on_demand[s] for s in services}
    self.valid = {s: on_demand[s] for s in services}

    self.freq_tracker: dict[str, FrequencyTracker] = {}
    self.poller = Poller()
    polled_services = set([poll, ] if poll is not None else services)
    self.non_polled_services = set(services) - polled_services

    self._check_caches_dirty = True
    self._ignore_average_freq = _TrackedList([] if ignore_avg_freq is None else ignore_avg_freq, self._invalidate_check_caches)
    self._ignore_alive = _TrackedList([] if ignore_alive is None else ignore_alive, self._invalidate_check_caches)
    self._ignore_valid = _TrackedList([] if ignore_valid is None else ignore_valid, self._invalidate_check_caches)
    self._ignore_alive_set: frozenset[str] = frozenset()
    self._ignore_avg_freq_set: frozenset[str] = frozenset()
    self._ignore_valid_set: frozenset[str] = frozenset()
    self._alive_services: tuple[str, ...] = ()
    self._freq_ok_services: tuple[str, ...] = ()
    self._valid_services: tuple[str, ...] = ()
    self._check_freq_set: frozenset[str] = frozenset()
    self._rebuild_check_caches()

    self.simulation = bool(int(os.getenv("SIMULATION", "0")))
    self._sim_freq_initialized = False

    # if freq and poll aren't specified, assume the max to be conservative
    assert frequency is None or poll is None, "Do not specify 'frequency' - frequency of the polled service will be used."
    self.update_freq = frequency or max([SERVICE_LIST[s].frequency for s in polled_services])

    for s in services:
      p = self.poller if s not in self.non_polled_services else None
      self.sock[s] = sub_sock(s, poller=p, addr=addr, conflate=True)

      try:
        data = new_message(s)
      except capnp.lib.capnp.KjException:
        data = new_message(s, 0) # lists

      self.data[s] = getattr(data.as_reader(), s)
      self.freq_tracker[s] = FrequencyTracker(SERVICE_LIST[s].frequency, self.update_freq, s == poll)

    self._non_polled_socks = tuple(self.sock[s] for s in self.non_polled_services)

  def _invalidate_check_caches(self) -> None:
    self._check_caches_dirty = True

  def _rebuild_check_caches(self) -> None:
    ignore_alive = frozenset(self._ignore_alive)
    ignore_avg_freq = frozenset(self._ignore_average_freq)
    ignore_valid = frozenset(self._ignore_valid)
    self._ignore_alive_set = ignore_alive
    self._ignore_avg_freq_set = ignore_avg_freq
    self._ignore_valid_set = ignore_valid
    self._alive_services = tuple(s for s in self.services if s not in ignore_alive)
    self._freq_ok_services = tuple(
      s for s in self.services
      if SERVICE_LIST[s].frequency > 0.99 and s not in ignore_avg_freq and s not in ignore_alive
    )
    self._valid_services = tuple(s for s in self.services if s not in ignore_valid)
    self._check_freq_set = frozenset(self._freq_ok_services)
    self._check_caches_dirty = False

  @property
  def ignore_alive(self) -> list[str]:
    return self._ignore_alive

  @ignore_alive.setter
  def ignore_alive(self, value: list[str]) -> None:
    self._ignore_alive = _TrackedList(value, self._invalidate_check_caches)
    self._check_caches_dirty = True

  @property
  def ignore_average_freq(self) -> list[str]:
    return self._ignore_average_freq

  @ignore_average_freq.setter
  def ignore_average_freq(self, value: list[str]) -> None:
    self._ignore_average_freq = _TrackedList(value, self._invalidate_check_caches)
    self._check_caches_dirty = True

  @property
  def ignore_valid(self) -> list[str]:
    return self._ignore_valid

  @ignore_valid.setter
  def ignore_valid(self, value: list[str]) -> None:
    self._ignore_valid = _TrackedList(value, self._invalidate_check_caches)
    self._check_caches_dirty = True

  def __getitem__(self, s: str) -> capnp.lib.capnp._DynamicStructReader:
    return self.data[s]

  def _check_avg_freq(self, s: str) -> bool:
    if self._check_caches_dirty:
      self._rebuild_check_caches()
    return SERVICE_LIST[s].frequency > 0.99 and (s not in self._ignore_avg_freq_set) and (s not in self._ignore_alive_set)

  def update(self, timeout: int = 100) -> None:
    msgs = []
    append = msgs.append
    from_bytes = _EVENT_FROM_BYTES
    for sock in self.poller.poll(timeout):
      dat = sock.receive(non_blocking=True)
      if dat is not None:
        with from_bytes(dat, traversal_limit_in_words=NO_TRAVERSAL_LIMIT) as msg:
          append(msg)

    # non-blocking receive for non-polled sockets
    for sock in self._non_polled_socks:
      dat = sock.receive(non_blocking=True)
      if dat is not None:
        with from_bytes(dat, traversal_limit_in_words=NO_TRAVERSAL_LIMIT) as msg:
          append(msg)
    self.update_msgs(time.monotonic(), msgs)

  def update_msgs(self, cur_time: float, msgs: list[capnp.lib.capnp._DynamicStructReader]) -> None:
    frame = self.frame + 1
    self.frame = frame
    updated = self._updated_template.copy()
    self.updated = updated

    seen = self.seen
    freq_tracker = self.freq_tracker
    recv_time = self.recv_time
    recv_frame = self.recv_frame
    data = self.data
    logMonoTime = self.logMonoTime
    valid = self.valid
    freq_ok = self.freq_ok
    sim = self.simulation
    static_set = self._static_freq_set

    for msg in msgs:
      if msg is None:
        continue

      s = msg.which()
      seen[s] = True
      updated[s] = True

      ft = freq_tracker[s]
      ft.record_recv_time(cur_time)
      recv_time[s] = cur_time
      recv_frame[s] = frame
      data[s] = getattr(msg, s)
      logMonoTime[s] = msg.logMonoTime
      valid[s] = msg.valid
      if not sim and s in static_set:
        freq_ok[s] = ft.valid

    alive = self.alive
    if sim:
      if not self._sim_freq_initialized:
        for s, _ in self._static_freq_delays:
          freq_ok[s] = True
        self._sim_freq_initialized = True
      for s, max_delay in self._static_freq_delays:
        # alive if delay is within 10x the expected frequency; checks relaxed in simulator
        alive[s] = (cur_time - recv_time[s]) < max_delay or seen[s]
    else:
      if self._sim_freq_initialized:
        for s, _ in self._static_freq_delays:
          freq_ok[s] = freq_tracker[s].valid
        self._sim_freq_initialized = False
      for s, max_delay in self._static_freq_delays:
        alive[s] = (cur_time - recv_time[s]) < max_delay

  def all_alive(self, service_list: list[str] | None = None) -> bool:
    if self._check_caches_dirty:
      self._rebuild_check_caches()
    alive = self.alive
    if not service_list:
      for s in self._alive_services:
        if not alive[s]:
          return False
      return True
    ignore = self._ignore_alive_set
    for s in service_list:
      if s not in ignore and not alive[s]:
        return False
    return True

  def all_freq_ok(self, service_list: list[str] | None = None) -> bool:
    if self._check_caches_dirty:
      self._rebuild_check_caches()
    freq_ok = self.freq_ok
    if not service_list:
      for s in self._freq_ok_services:
        if not freq_ok[s]:
          return False
      return True
    check_set = self._check_freq_set
    for s in service_list:
      if s in check_set:
        if not freq_ok[s]:
          return False
      elif s not in freq_ok and self._check_avg_freq(s):
        return bool(freq_ok[s])
    return True

  def all_valid(self, service_list: list[str] | None = None) -> bool:
    if self._check_caches_dirty:
      self._rebuild_check_caches()
    valid = self.valid
    if not service_list:
      for s in self._valid_services:
        if not valid[s]:
          return False
      return True
    ignore = self._ignore_valid_set
    for s in service_list:
      if s not in ignore and not valid[s]:
        return False
    return True

  def all_checks(self, service_list: list[str] | None = None) -> bool:
    return self.all_alive(service_list) and self.all_freq_ok(service_list) and self.all_valid(service_list)


class PubMaster:
  def __init__(self, services: list[str]):
    self.sock = {}
    for s in services:
      self.sock[s] = pub_sock(s)

  def send(self, s: str, dat: Union[bytes, capnp.lib.capnp._DynamicStructBuilder]) -> None:
    if not isinstance(dat, bytes):
      dat = dat.to_bytes()
    self.sock[s].send(dat)

  def wait_for_readers_to_update(self, s: str, timeout: int, dt: float = 0.05) -> bool:
    try:
      self.sock[s].wait_for_readers(timeout=timeout, interval=dt)
      return True
    except TimeoutError:
      return False

  def all_readers_updated(self, s: str) -> bool:
    return self.sock[s].all_readers_updated()
