import time
from openpilot.cereal import log

NO_TRAVERSAL_LIMIT = 2**64 - 1

_EVENT_NEW_MESSAGE = log.Event.new_message
_EVENT_FROM_BYTES = log.Event.from_bytes
_MONOTONIC_NS = time.monotonic_ns

# Cache schema fields for faster access (avoids string lookup on each field access)
_cached_reader_fields = None  # (address_field, dat_field, src_field) for reading
_cached_writer_fields = None  # (address_field, dat_field, src_field) for writing
_cached_event_fields = None   # (logMonoTime_field, can_field, sendcan_field) for reading


def _get_reader_fields(schema):
  """Get cached schema field objects for reading."""
  global _cached_reader_fields
  if _cached_reader_fields is None:
    fields = schema.fields
    _cached_reader_fields = (fields['address'], fields['dat'], fields['src'])
  return _cached_reader_fields


def _get_writer_fields(schema):
  """Get cached schema field objects for writing."""
  global _cached_writer_fields
  if _cached_writer_fields is None:
    fields = schema.fields
    _cached_writer_fields = (fields['address'], fields['dat'], fields['src'])
  return _cached_writer_fields


def _get_event_fields(schema):
  """Get cached Event schema field objects for reading."""
  global _cached_event_fields
  if _cached_event_fields is None:
    fields = schema.fields
    _cached_event_fields = (fields['logMonoTime'], fields['can'], fields['sendcan'])
  return _cached_event_fields


def _can_list_to_can_capnp_py(can_msgs, msgtype='can', valid=True):
  """Pure-Python fallback: convert list of CAN messages to Cap'n Proto serialized bytes.

  Args:
    can_msgs: List of tuples [(address, data_bytes, src), ...]
    msgtype: 'can' or 'sendcan'
    valid: Whether the event is valid

  Returns:
    Cap'n Proto serialized bytes
  """
  global _cached_writer_fields

  n = len(can_msgs)
  dat = _EVENT_NEW_MESSAGE(valid=valid, logMonoTime=_MONOTONIC_NS())
  can_data = dat.init(msgtype, n)

  if n > 0:
    writer_fields = _cached_writer_fields
    if writer_fields is None:
      writer_fields = _get_writer_fields(can_data[0].schema)
    addr_f, dat_f, src_f = writer_fields
    for i, msg in enumerate(can_msgs):
      f = can_data[i]
      f._set_by_field(addr_f, msg[0])
      f._set_by_field(dat_f, msg[1])
      f._set_by_field(src_f, msg[2])

  return dat.to_bytes()


def _can_capnp_to_list_py(strings, msgtype='can'):
  """Pure-Python fallback: convert Cap'n Proto serialized bytes to list of CAN messages.

  Args:
    strings: Tuple/list of serialized Cap'n Proto bytes
    msgtype: 'can' or 'sendcan'

  Returns:
    List of tuples [(nanos, [(address, data, src), ...]), ...]
  """
  global _cached_reader_fields, _cached_event_fields

  if not strings:
    return []

  result = []
  append_result = result.append
  from_bytes = _EVENT_FROM_BYTES
  is_can = msgtype == 'can'
  is_sendcan = msgtype == 'sendcan'

  event_fields = _cached_event_fields
  reader_fields = _cached_reader_fields

  for s in strings:
    with from_bytes(s, traversal_limit_in_words=NO_TRAVERSAL_LIMIT) as event:
      if event_fields is None and hasattr(event, '_get_by_field'):
        event_fields = _get_event_fields(event.schema)

      if event_fields is not None:
        lmt_f, can_f, sendcan_f = event_fields
        nanos = event._get_by_field(lmt_f)
        if is_can:
          frames = event._get_by_field(can_f)
        elif is_sendcan:
          frames = event._get_by_field(sendcan_f)
        else:
          frames = getattr(event, msgtype)
      else:
        nanos = event.logMonoTime
        frames = getattr(event, msgtype)

      if len(frames) > 0:
        if reader_fields is None:
          reader_fields = _get_reader_fields(frames[0].schema)
        addr_f, dat_f, src_f = reader_fields
        frame_list = [(f._get_by_field(addr_f), f._get_by_field(dat_f), f._get_by_field(src_f)) for f in frames]
      else:
        frame_list = []

      append_result((nanos, frame_list))
  return result


try:
  from openpilot.selfdrive.pandad._can_capnp_c import (
    can_capnp_to_list as _can_capnp_to_list_c,
    can_list_to_can_capnp as _can_list_to_can_capnp_c,
  )
except ImportError:
  _can_capnp_to_list_c = None
  _can_list_to_can_capnp_c = None

can_list_to_can_capnp = _can_list_to_can_capnp_c if _can_list_to_can_capnp_c is not None else _can_list_to_can_capnp_py
can_capnp_to_list = _can_capnp_to_list_c if _can_capnp_to_list_c is not None else _can_capnp_to_list_py
