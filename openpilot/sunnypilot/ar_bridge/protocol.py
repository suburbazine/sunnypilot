"""Comma AR Link v1 wire protocol, GOP cache, camera projection math, and telemetry extraction.

Pure-Python (stdlib only) so this module is cleanly importable on Windows and PC
without msgq, cereal, or pycapnp at module top-level.
"""
from __future__ import annotations

import math
import struct
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

PROTO_VERSION = "comma_ar_v1"

DEFAULT_WS_PORT = 8091
DEFAULT_DISCOVERY_PORT = 8092
DISCOVERY_PROBE_TOKEN = b"OPENRADAR_AR_DISCOVER"

# Binary video frame header: <4sBBBBHHIQI (28 bytes, little-endian)
# magic(4s), version(B), cam_id(B), codec(B), flags(B),
# width(H), height(H), frame_id(I), timestamp_eof_ns(Q), payload_len(I)
BINARY_MAGIC = b"CARV"
BINARY_VERSION = 1
VIDEO_HEADER_FMT = "<4sBBBBHHIQI"
VIDEO_HEADER_SIZE = struct.calcsize(VIDEO_HEADER_FMT)
assert VIDEO_HEADER_SIZE == 28

CODEC_H264 = 1  # video/avc
CODEC_HEVC = 2  # video/hevc

# V4L2 buffer flag marking an encoded keyframe (linux/videodev2.h)
V4L2_BUF_FLAG_KEYFRAME = 0x8

# Comma AR Link v1 binary header flag bits
FRAME_FLAG_KEYFRAME = 0x01

DEFAULT_CAM_HEIGHT_M = 1.22
DEFAULT_GOP_MAX_FRAMES = 35
DEFAULT_CAMERA = "wide"
CAMERA_NAMES: tuple[str, ...] = ("wide", "narrow", "qcam")

MAX_RADAR_TRACKS = 32
RADAR_MIN_DIST_M = 0.5
RADAR_MAX_DIST_M = 200.0
RADAR_MAX_LAT_M = 40.0
RADAR_MAX_REL_SPEED_MPS = 100.0
_RADAR_ERROR_FLAGS: tuple[str, ...] = (
  "canError",
  "radarFault",
  "wrongConfig",
  "radarUnavailableTemporary",
)

# Extended Mando front radar /dev/shm IPC (matches opendbc.car.hyundai.radar_ext_ipc MRDE v1)
MANDO_RADAR_EXT_PATH = "/dev/shm/mando_radar_ext"
_MANDO_EXT_MAGIC = b"MRDE"
_MANDO_EXT_VERSION = 1
_MANDO_EXT_HDR_FMT = "<4sBdB"
_MANDO_EXT_REC_FMT = "<QbBBBf"
_MANDO_EXT_HDR_SIZE = struct.calcsize(_MANDO_EXT_HDR_FMT)
_MANDO_EXT_REC_SIZE = struct.calcsize(_MANDO_EXT_REC_FMT)
_MANDO_EXT_MAX_TRACKS = 32
_MANDO_EXT_STALE_TIMEOUT_S = 0.6

# Extended Hyundai/Kia ADAS /dev/shm IPC (matches opendbc.car.hyundai.adas_ext_ipc HAEX v1)
HYUNDAI_ADAS_EXT_PATH = "/dev/shm/hyundai_adas_ext"
_ADAS_EXT_MAGIC = b"HAEX"
_ADAS_EXT_VERSION = 1
_ADAS_AVAIL_BSM = 1 << 0
_ADAS_AVAIL_PARKING = 1 << 1
_ADAS_AVAIL_AVM = 1 << 2
_ADAS_AVAIL_MFC = 1 << 3
_ADAS_AVAIL_LKAS12 = 1 << 4
_ADAS_AVAIL_FCA = 1 << 5
_ADAS_EXT_FMT = "<4sBdB" + ("B" * 11) + ("B" * 14) + ("B" * 12) + "BBBBHf"
_ADAS_EXT_SIZE = struct.calcsize(_ADAS_EXT_FMT)
assert _ADAS_EXT_SIZE == 61
_ADAS_EXT_STALE_TIMEOUT_S = 0.6
_ADAS_DEFAULT_FCA_TTC_MS = 2550
_UNSET: Any = object()

# Device frame (x=forward, y=right, z=down) -> View frame (x=right, y=down, z=forward)
_VIEW_FROM_DEVICE: tuple[tuple[float, float, float], ...] = (
  (0.0, 1.0, 0.0),
  (0.0, 0.0, 1.0),
  (1.0, 0.0, 0.0),
)

# Comma hardware camera intrinsics matching openpilot/common/transformations/camera.py
# (narrow_w, narrow_h, narrow_f, wide_w, wide_h, wide_f)
_OS04C10_GEOM = (1344, 760, 1141.5, 1344, 760, 425.25)
_AR_OX_GEOM = (1928, 1208, 2648.0, 1928, 1208, 567.0)
_NEO_GEOM = (1164, 874, 910.0, 1164, 874, 910.0)

_QCAM_WIDTH = 526
_QCAM_HEIGHT = 330

# Fallback HBA reason names matching openpilot/sunnypilot/hba/controller.py::HbaReason
_HBA_REASON_FALLBACK: dict[int, str] = {
  0: "PASSTHROUGH",
  1: "STALK_INACTIVE",
  2: "MANUAL_OVERRIDE",
  3: "LOW_SPEED",
  4: "LEAD_VEHICLE",
  5: "VISION_ONCOMING",
  6: "VISION_TAILLIGHT",
  7: "URBAN_LIT",
  8: "SHARP_TURN",
  9: "TRAFFIC_HOLD",
  10: "STOCK_DIM_DEFER",
  11: "STOCK_HIGH_OK",
  12: "OVERRIDE_FALSE_DIP",
  13: "STOCK_LOW_WAIT",
}


@dataclass(frozen=True)
class CameraSpec:
  name: str
  cam_id: int
  codec: int
  service: str
  default_width: int
  default_height: int
  focal_px: float
  is_fisheye: bool


CAMERAS: dict[str, CameraSpec] = {
  "wide": CameraSpec(
    name="wide",
    cam_id=0,
    codec=CODEC_HEVC,
    service="wideRoadEncodeData",
    default_width=1344,
    default_height=760,
    focal_px=425.25,
    is_fisheye=True,
  ),
  "narrow": CameraSpec(
    name="narrow",
    cam_id=1,
    codec=CODEC_HEVC,
    service="narrowRoadEncodeData",
    default_width=1344,
    default_height=760,
    focal_px=1141.5,
    is_fisheye=False,
  ),
  "qcam": CameraSpec(
    name="qcam",
    cam_id=2,
    codec=CODEC_H264,
    service="qNarrowRoadEncodeData",
    default_width=_QCAM_WIDTH,
    default_height=_QCAM_HEIGHT,
    focal_px=1141.5 * _QCAM_WIDTH / 1344.0,
    is_fisheye=False,
  ),
}

SERVICE_TO_CAMERA: dict[str, str] = {spec.service: name for name, spec in CAMERAS.items()}
CAM_ID_TO_NAME: dict[int, str] = {spec.cam_id: name for name, spec in CAMERAS.items()}


@dataclass(frozen=True)
class VideoFrameHeader:
  magic: bytes
  version: int
  cam_id: int
  codec: int
  flags: int
  width: int
  height: int
  frame_id: int
  timestamp_eof_ns: int
  payload_len: int

  @property
  def is_keyframe(self) -> bool:
    return bool(self.flags & FRAME_FLAG_KEYFRAME)


def pack_video_frame(
  cam: str,
  payload: bytes | bytearray | memoryview,
  frame_id: int,
  timestamp_eof_ns: int,
  is_keyframe: bool,
  *,
  width: int | None = None,
  height: int | None = None,
  codec: int | None = None,
) -> bytes:
  """Pack an encoded video frame into Comma AR Link v1 binary wire format."""
  spec = CAMERAS[cam]
  payload_bytes = bytes(payload) if not isinstance(payload, bytes) else payload
  w = spec.default_width if (width is None or width <= 0) else int(width)
  h = spec.default_height if (height is None or height <= 0) else int(height)
  c = spec.codec if codec is None else int(codec)
  flags = FRAME_FLAG_KEYFRAME if is_keyframe else 0

  header = struct.pack(
    VIDEO_HEADER_FMT,
    BINARY_MAGIC,
    BINARY_VERSION,
    spec.cam_id,
    c & 0xFF,
    flags & 0xFF,
    w & 0xFFFF,
    h & 0xFFFF,
    int(frame_id) & 0xFFFFFFFF,
    int(timestamp_eof_ns) & 0xFFFFFFFFFFFFFFFF,
    len(payload_bytes) & 0xFFFFFFFF,
  )
  return header + payload_bytes


def unpack_video_frame(packet: bytes | memoryview) -> tuple[VideoFrameHeader, bytes]:
  """Unpack a Comma AR Link v1 binary video packet into (VideoFrameHeader, payload)."""
  if len(packet) < VIDEO_HEADER_SIZE:
    raise ValueError(f"Packet too short: {len(packet)} < {VIDEO_HEADER_SIZE}")
  magic, ver, cam_id, codec, flags, width, height, frame_id, ts_eof, payload_len = struct.unpack_from(
    VIDEO_HEADER_FMT, packet, 0
  )
  if magic != BINARY_MAGIC:
    raise ValueError(f"Invalid video packet magic: {magic!r}")
  if ver != BINARY_VERSION:
    raise ValueError(f"Unsupported video packet version: {ver}")
  payload = bytes(packet[VIDEO_HEADER_SIZE:])
  if len(payload) != payload_len:
    raise ValueError(f"Payload length mismatch: header={payload_len}, actual={len(payload)}")
  hdr = VideoFrameHeader(
    magic=magic,
    version=ver,
    cam_id=cam_id,
    codec=codec,
    flags=flags,
    width=width,
    height=height,
    frame_id=frame_id,
    timestamp_eof_ns=ts_eof,
    payload_len=payload_len,
  )
  return hdr, payload


def _resolve_codec(cam: str, encode_type: Any) -> int:
  spec = CAMERAS[cam]
  if encode_type is not None:
    t_str = str(encode_type)
    if t_str in ("qcameraH264", "livestreamH264"):
      return CODEC_H264
    if t_str == "fullHEVC":
      return CODEC_HEVC
  return spec.codec


def build_video_packet_from_encode_data(cam: str, encode_data: Any) -> tuple[bytes, bool] | None:
  """Convert a cereal EncodeData message into a packed CARV binary packet and keyframe flag."""
  if encode_data is None or cam not in CAMERAS:
    return None

  idx = encode_data.idx
  raw_flags = int(getattr(idx, "flags", 0))
  raw_header = getattr(encode_data, "header", b"")
  raw_data = getattr(encode_data, "data", b"")
  header_bytes = bytes(raw_header) if raw_header else b""
  data_bytes = bytes(raw_data) if raw_data else b""

  if not data_bytes and not header_bytes:
    return None

  is_keyframe = bool(raw_flags & V4L2_BUF_FLAG_KEYFRAME) or (len(header_bytes) > 0)
  payload = (header_bytes + data_bytes) if (is_keyframe and len(header_bytes) > 0) else data_bytes

  width = int(getattr(encode_data, "width", 0))
  height = int(getattr(encode_data, "height", 0))
  frame_id = int(getattr(idx, "frameId", 0))
  ts_eof = int(getattr(idx, "timestampEof", 0))
  codec = _resolve_codec(cam, getattr(idx, "type", None))

  packet = pack_video_frame(
    cam=cam,
    payload=payload,
    frame_id=frame_id,
    timestamp_eof_ns=ts_eof,
    is_keyframe=is_keyframe,
    width=width if width > 0 else None,
    height=height if height > 0 else None,
    codec=codec,
  )
  return packet, is_keyframe


class GopCache:
  """Thread-safe 1-GOP keyframe ring cache for instant MediaCodec startup (<50 ms).

  Stores the latest IDR keyframe packet at index 0 followed by subsequent P-frames,
  capped at `max_frames` (default 35). Orphan P-frames before the first keyframe are
  never cached; if a GOP exceeds `max_frames`, index 0 (the IDR keyframe) and the
  contiguous prefix remain intact until the next IDR resets the cache.
  """

  def __init__(self, max_frames: int = DEFAULT_GOP_MAX_FRAMES) -> None:
    if max_frames < 1:
      raise ValueError("max_frames must be >= 1")
    self.max_frames = max_frames
    self._lock = threading.Lock()
    self._frames: list[bytes] = []
    self._has_keyframe = False
    self._total_frames = 0

  @property
  def has_keyframe(self) -> bool:
    with self._lock:
      return self._has_keyframe

  @property
  def total_frames(self) -> int:
    with self._lock:
      return self._total_frames

  def __len__(self) -> int:
    with self._lock:
      return len(self._frames)

  def push(self, packet: bytes, is_keyframe: bool) -> None:
    with self._lock:
      self._total_frames += 1
      if is_keyframe:
        self._frames = [packet]
        self._has_keyframe = True
      elif self._has_keyframe and len(self._frames) < self.max_frames:
        self._frames.append(packet)

  def get_gop(self) -> list[bytes]:
    with self._lock:
      return list(self._frames)

  def clear(self) -> None:
    with self._lock:
      self._frames.clear()
      self._has_keyframe = False

  def stats(self) -> dict[str, Any]:
    with self._lock:
      return {
        "frames": self._total_frames,
        "hasKeyframe": self._has_keyframe,
      }


def _finite_float(val: Any, default: float = 0.0) -> float:
  try:
    f = float(val)
    return f if math.isfinite(f) else default
  except (TypeError, ValueError):
    return default


def _sanitize_vec3(vec: Any, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[float]:
  if vec is None:
    return list(default)
  try:
    if len(vec) != 3:
      return list(default)
    vals = [float(vec[0]), float(vec[1]), float(vec[2])]
    if all(math.isfinite(v) for v in vals):
      return vals
  except (TypeError, ValueError, IndexError):
    pass
  return list(default)


def rot_from_euler_3x3(rpy: Sequence[float]) -> list[list[float]]:
  """Convert Euler angles (roll, pitch, yaw) to a 3x3 rotation matrix (Rz @ Ry @ Rx).

  Matches openpilot.common.transformations.transformations.euler2rot_single exactly.
  """
  phi, theta, psi = float(rpy[0]), float(rpy[1]), float(rpy[2])
  cx, sx = math.cos(phi), math.sin(phi)
  cy, sy = math.cos(theta), math.sin(theta)
  cz, sz = math.cos(psi), math.sin(psi)

  # Rz @ Ry @ Rx expanded explicitly for speed and zero external deps
  return [
    [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
    [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
    [-sy, cy * sx, cy * cx],
  ]


def _matmul3(
  a: Sequence[Sequence[float]],
  b: Sequence[Sequence[float]],
) -> list[list[float]]:
  return [
    [
      a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]
      for j in range(3)
    ]
    for i in range(3)
  ]


def _lookup_device_geom(device_type: str, sensor: str) -> tuple[int, int, float, int, int, float]:
  dev = str(device_type or "mici").lower()
  sen = str(sensor or "os04c10").lower()
  if sen == "os04c10":
    return _OS04C10_GEOM
  if sen in ("ar0231", "ox03c10"):
    return _AR_OX_GEOM
  if dev == "neo":
    return _NEO_GEOM
  if dev in ("tici", "tizi"):
    return _AR_OX_GEOM
  # Default to Comma Four (mici + os04c10)
  return _OS04C10_GEOM


def get_camera_intrinsics(
  cam: str,
  device_type: str = "mici",
  sensor: str = "os04c10",
) -> tuple[int, int, float, bool, list[list[float]]]:
  """Return (width, height, focal_px, is_fisheye, K_3x3) for the given camera stream."""
  if cam not in CAMERAS:
    raise KeyError(f"Unknown camera: {cam!r}")

  narrow_w, narrow_h, narrow_f, wide_w, wide_h, wide_f = _lookup_device_geom(device_type, sensor)

  if cam == "wide":
    k = [
      [wide_f, 0.0, wide_w / 2.0],
      [0.0, wide_f, wide_h / 2.0],
      [0.0, 0.0, 1.0],
    ]
    return wide_w, wide_h, wide_f, True, k

  if cam == "narrow":
    k = [
      [narrow_f, 0.0, narrow_w / 2.0],
      [0.0, narrow_f, narrow_h / 2.0],
      [0.0, 0.0, 1.0],
    ]
    return narrow_w, narrow_h, narrow_f, False, k

  # qcam (526x330 downscaled from narrow road camera)
  fx = narrow_f * (_QCAM_WIDTH / float(narrow_w))
  fy = narrow_f * (_QCAM_HEIGHT / float(narrow_h))
  k = [
    [fx, 0.0, _QCAM_WIDTH / 2.0],
    [0.0, fy, _QCAM_HEIGHT / 2.0],
    [0.0, 0.0, 1.0],
  ]
  return _QCAM_WIDTH, _QCAM_HEIGHT, fx, False, k


def compute_calib_transform(
  cam: str,
  rpy_calib: Sequence[float],
  wide_from_device_euler: Sequence[float] = (0.0, 0.0, 0.0),
  *,
  device_type: str = "mici",
  sensor: str = "os04c10",
) -> list[float]:
  """Compute the 3x3 calibration projection matrix (9 floats, row-major).

  Matches openpilot/selfdrive/ui/mici/onroad/augmented_road_view.py and
  openpilot/common/transformations/camera.py:
    - narrow: K_narrow @ view_frame_from_device_frame @ rot_from_euler(rpyCalib)
    - qcam:   K_qcam   @ view_frame_from_device_frame @ rot_from_euler(rpyCalib)
    - wide:   K_wide   @ view_frame_from_device_frame @ rot_from_euler(wideFromDeviceEuler) @ rot_from_euler(rpyCalib)
  """
  _, _, _, _, k = get_camera_intrinsics(cam, device_type=device_type, sensor=sensor)
  rpy = _sanitize_vec3(rpy_calib)
  device_from_calib = rot_from_euler_3x3(rpy)

  if cam == "wide":
    wfd = _sanitize_vec3(wide_from_device_euler)
    wide_from_device = rot_from_euler_3x3(wfd)
    view_from_calib = _matmul3(_VIEW_FROM_DEVICE, _matmul3(wide_from_device, device_from_calib))
  else:
    view_from_calib = _matmul3(_VIEW_FROM_DEVICE, device_from_calib)

  mat = _matmul3(k, view_from_calib)
  return [
    mat[0][0], mat[0][1], mat[0][2],
    mat[1][0], mat[1][1], mat[1][2],
    mat[2][0], mat[2][1], mat[2][2],
  ]


def _hba_reason_name(reason_code: int) -> str:
  try:
    from openpilot.sunnypilot.hba.controller import HbaReason
    return HbaReason(reason_code).name
  except Exception:
    return _HBA_REASON_FALLBACK.get(int(reason_code), f"CODE_{int(reason_code)}")


def read_hba_status(now: float | None = None) -> tuple[bool, bool, str]:
  """Read HBA state from /dev/shm IPC safely (never raises if HBA is absent)."""
  try:
    from openpilot.sunnypilot.hba.ipc import CMD_HIGH_BEAM, read_hba_car_state, read_hba_cmd
    car_hba = read_hba_car_state(now=now)
    cmd_hba = read_hba_cmd(now=now)
  except Exception:
    return False, False, "UNAVAILABLE"

  if car_hba is None and cmd_hba is None:
    return False, False, "OFF"

  hba_active = bool(car_hba.hba_control_mode) if car_hba is not None else bool(cmd_hba is not None and cmd_hba.mode != 0)
  if car_hba is not None:
    hba_high = bool(car_hba.headlamp_high)
  else:
    hba_high = bool(cmd_hba is not None and cmd_hba.desired_state == CMD_HIGH_BEAM)

  if cmd_hba is not None:
    hba_reason = _hba_reason_name(cmd_hba.reason_code)
  elif car_hba is not None and not car_hba.hba_control_mode:
    hba_reason = "STALK_INACTIVE"
  else:
    hba_reason = "PASSTHROUGH"

  return hba_active, hba_high, hba_reason


def _subsample_xyzt(xyzt: Any, *, z_offset: float = 0.0, step: int = 2) -> list[list[float]]:
  if xyzt is None:
    return []
  try:
    xs = xyzt.x
    ys = xyzt.y
    zs = xyzt.z
    n = min(len(xs), len(ys), len(zs))
  except Exception:
    return []
  if n == 0:
    return []

  pts: list[list[float]] = []
  for i in range(0, n, step):
    x = float(xs[i])
    y = float(ys[i])
    z = float(zs[i]) + z_offset
    if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
      pts.append([round(x, 3), round(y, 3), round(z, 3)])
  return pts


def _extract_gps(sm: Any) -> tuple[bool, float, float, float, float]:
  """Extract best available GPS fix from gpsLocationSP, gpsLocationExternal, or gpsLocation.

  Always accesses sm.data.get(...) (never `'key' in sm`).
  """
  recv_time = getattr(sm, "recv_time", {}) or {}
  seen = getattr(sm, "seen", {}) or {}

  raw_candidates: list[tuple[float, Any]] = []
  for svc in ("gpsLocationExternal", "gpsLocation"):
    msg = sm.data.get(svc)
    if msg is not None and (seen.get(svc, True) or bool(getattr(msg, "hasFix", False))):
      raw_candidates.append((float(recv_time.get(svc, 0.0)), msg))
  raw_candidates.sort(key=lambda item: item[0], reverse=True)

  best_raw = None
  for _, msg in raw_candidates:
    if bool(getattr(msg, "hasFix", False)):
      best_raw = msg
      break
  if best_raw is None and raw_candidates:
    best_raw = raw_candidates[0][1]

  raw_alt = _finite_float(getattr(best_raw, "altitude", 0.0), 0.0) if best_raw is not None else 0.0

  # Prefer 20 Hz sunnypilot fused GPS when valid and fix is active
  gps_sp = sm.data.get("gpsLocationSP")
  if gps_sp is not None and seen.get("gpsLocationSP", True):
    sp_fix = bool(getattr(gps_sp, "hasFix", False)) or bool(getattr(gps_sp, "gpsOK", False))
    lat = _finite_float(getattr(gps_sp, "latitude", math.nan), math.nan)
    lon = _finite_float(getattr(gps_sp, "longitude", math.nan), math.nan)
    if sp_fix and math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
      bearing = _finite_float(getattr(gps_sp, "bearingDeg", 0.0), 0.0)
      return True, lat, lon, bearing, raw_alt

  if best_raw is not None and bool(getattr(best_raw, "hasFix", False)):
    lat = _finite_float(getattr(best_raw, "latitude", math.nan), math.nan)
    lon = _finite_float(getattr(best_raw, "longitude", math.nan), math.nan)
    if math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
      bearing = _finite_float(getattr(best_raw, "bearingDeg", 0.0), 0.0)
      return True, lat, lon, bearing, raw_alt

  return False, 0.0, 0.0, 0.0, 0.0


def _extract_lateral_state(sm: Any) -> tuple[bool, str]:
  seen = getattr(sm, "seen", {}) or {}
  if not seen.get("controlsState", True):
    return False, "none"
  controls = sm.data.get("controlsState")
  if controls is None:
    return False, "none"
  try:
    lcs = controls.lateralControlState
    which_attr = getattr(lcs, "which", None)
    mode = which_attr() if callable(which_attr) else which_attr
    if isinstance(mode, str) and mode:
      state = getattr(lcs, mode, None)
      active = bool(getattr(state, "active", False)) if state is not None else False
      return active, mode
  except Exception:
    pass
  return False, "none"


def _extract_leads(sm: Any, v_ego: float) -> list[dict[str, Any]]:
  leads: list[dict[str, Any]] = []

  radar_state = sm.data.get("radarState")
  if radar_state is not None:
    for attr in ("leadOne", "leadTwo"):
      lead = getattr(radar_state, attr, None)
      if lead is not None and bool(getattr(lead, "present", False)):
        d_rel = _finite_float(getattr(lead, "dRel", 0.0), 0.0)
        if d_rel > 0.0:
          leads.append({
            "dRel": round(d_rel, 2),
            "yRel": round(_finite_float(getattr(lead, "yRel", 0.0), 0.0), 2),
            "vRel": round(_finite_float(getattr(lead, "vRel", 0.0), 0.0), 2),
            "prob": round(_finite_float(getattr(lead, "modelProb", 1.0), 1.0), 3),
            "radar": bool(getattr(lead, "radar", False)),
          })

  if leads:
    return leads

  model_v2 = sm.data.get("modelV2")
  if model_v2 is not None:
    leads_v3 = getattr(model_v2, "leadsV3", None)
    if leads_v3:
      for lv3 in list(leads_v3)[:2]:
        prob = _finite_float(getattr(lv3, "prob", 0.0), 0.0)
        xs = getattr(lv3, "x", ())
        ys = getattr(lv3, "y", ())
        vs = getattr(lv3, "v", ())
        if prob >= 0.5 and len(xs) > 0 and len(ys) > 0:
          d_rel = _finite_float(xs[0], 0.0)
          if d_rel > 0.0:
            # modelV2.leadsV3.y is device-frame (+right); radarState.yRel is car-frame (+left)
            y_rel = -_finite_float(ys[0], 0.0)
            v_rel = (_finite_float(vs[0], v_ego) - v_ego) if len(vs) > 0 else 0.0
            leads.append({
              "dRel": round(d_rel, 2),
              "yRel": round(y_rel, 2),
              "vRel": round(v_rel, 2),
              "prob": round(prob, 3),
              "radar": False,
            })

  return leads


def read_mando_radar_ext(
  now: float | None = None,
  *,
  path: str = MANDO_RADAR_EXT_PATH,
  max_age_s: float = _MANDO_EXT_STALE_TIMEOUT_S,
) -> dict[int, tuple[int, int, int, int, float]] | None:
  """Read extended Mando front radar per-track metadata from `/dev/shm` IPC safely.

  Returns `{track_id: (rcs_dbsm, state, state2, slot, rel_accel)}` or `None` when absent,
  stale, or corrupt. Pure stdlib (matches `opendbc.car.hyundai.radar_ext_ipc` MRDE v1).
  """
  try:
    with open(path, "rb") as f:
      raw = f.read(_MANDO_EXT_HDR_SIZE + _MANDO_EXT_MAX_TRACKS * _MANDO_EXT_REC_SIZE)
  except OSError:
    return None

  if len(raw) < _MANDO_EXT_HDR_SIZE:
    return None
  magic, ver, mono_t, count = struct.unpack_from(_MANDO_EXT_HDR_FMT, raw, 0)
  if magic != _MANDO_EXT_MAGIC or ver != _MANDO_EXT_VERSION or count > _MANDO_EXT_MAX_TRACKS:
    return None
  if len(raw) < _MANDO_EXT_HDR_SIZE + count * _MANDO_EXT_REC_SIZE:
    return None

  cur = time.monotonic() if now is None else float(now)
  if (cur - mono_t) > max_age_s or (mono_t - cur) > 1.0:
    return None

  out: dict[int, tuple[int, int, int, int, float]] = {}
  off = _MANDO_EXT_HDR_SIZE
  for _ in range(count):
    track_id, rcs_dbsm, state, state2, slot, rel_accel = struct.unpack_from(_MANDO_EXT_REC_FMT, raw, off)
    out[track_id] = (rcs_dbsm, state, state2, slot, rel_accel)
    off += _MANDO_EXT_REC_SIZE
  return out


def read_hyundai_adas_ext(
  now: float | None = None,
  *,
  path: str = HYUNDAI_ADAS_EXT_PATH,
  max_age_s: float = _ADAS_EXT_STALE_TIMEOUT_S,
) -> dict[str, Any] | None:
  """Read extended Hyundai/Kia ADAS telemetry (`LCA11`/`PAS11`/`AVM`/`LKAS11`/`LKAS12`/`FCA11`).

  Pure stdlib (matches `opendbc.car.hyundai.adas_ext_ipc` HAEX v1). Returns a dict with
  `availMask`, `bsm`, `parking`, and `mfc` (each `dict | None`), or `None` when absent/stale/corrupt.
  """
  try:
    with open(path, "rb") as f:
      raw = f.read(_ADAS_EXT_SIZE + 1)
  except OSError:
    return None

  if len(raw) != _ADAS_EXT_SIZE:
    return None

  fields = struct.unpack_from(_ADAS_EXT_FMT, raw, 0)
  magic, ver, mono_t, avail_mask = fields[0], fields[1], fields[2], fields[3]
  if magic != _ADAS_EXT_MAGIC or ver != _ADAS_EXT_VERSION or not math.isfinite(mono_t):
    return None

  cur = time.monotonic() if now is None else float(now)
  if (cur - mono_t) > max_age_s or (mono_t - cur) > 1.0:
    return None

  bsm: dict[str, Any] | None = None
  if avail_mask & _ADAS_AVAIL_BSM:
    bsm = {
      "available": True,
      "stat": int(fields[4]),
      "indLeft": int(fields[5]),
      "indRight": int(fields[6]),
      "rctaStat": int(fields[7]),
      "rctaLeft": int(fields[8]),
      "rctaRight": int(fields[9]),
      "rcwStat": int(fields[10]),
      "rcwWarning": int(fields[11]),
      "soundWarnStat": int(fields[12]),
      "cornerWarnMask": int(fields[13]),
      "cluSoundWarn": bool(fields[14]),
    }

  parking: dict[str, Any] | None = None
  if avail_mask & (_ADAS_AVAIL_PARKING | _ADAS_AVAIL_AVM):
    has_avm = bool(avail_mask & _ADAS_AVAIL_AVM)
    avm_view = int(fields[27]) if has_avm else 0
    avm_ready = int(fields[28]) if has_avm else 0
    parking = {
      "available": True,
      "option": int(fields[15]),
      "systemOn": int(fields[16]),
      "distanceMode": int(fields[17]),
      "fl": int(fields[18]),
      "fc": int(fields[19]),
      "fr": int(fields[20]),
      "rl": int(fields[21]),
      "rc": int(fields[22]),
      "rr": int(fields[23]),
      "frontSound": int(fields[24]),
      "rearSound": int(fields[25]),
      "checkSound": int(fields[26]),
      "avmActive": bool(has_avm and avm_ready == 2 and avm_view > 1),
      "avmView": avm_view,
    }

  mfc: dict[str, Any] | None = None
  if avail_mask & (_ADAS_AVAIL_MFC | _ADAS_AVAIL_LKAS12 | _ADAS_AVAIL_FCA):
    has_lkas12 = bool(avail_mask & _ADAS_AVAIL_LKAS12)
    has_fca = bool(avail_mask & _ADAS_AVAIL_FCA)
    mfc = {
      "available": True,
      "fcwSysState": int(fields[29]),
      "fcwWarning": int(fields[30]),
      "fcwBasReq": bool(fields[31]),
      "fusionState": int(fields[32]),
      "ldwsLeftWarning": int(fields[33]),
      "ldwsRightWarning": int(fields[34]),
      "sysWarning": int(fields[35]),
      "hbaSysState": int(fields[36]),
      "hbaLamp": bool(fields[37]),
      "fcaStatus": int(fields[41]) if has_fca else 0,
      "fcaWarn": int(fields[42]) if has_fca else 0,
      "fcaCmdAct": bool(fields[43]) if has_fca else False,
      "fcaStopReq": bool(fields[44]) if has_fca else False,
      "fcaTtcMs": int(fields[45]) if has_fca else _ADAS_DEFAULT_FCA_TTC_MS,
      "fcaRelVelMps": round(_finite_float(fields[46], 0.0), 2) if has_fca else 0.0,
      "dawStatus": int(fields[38]) if has_lkas12 else 0,
      "tsrStatus": int(fields[39]) if has_lkas12 else 0,
      "tsrSpeedKph": int(fields[40]) if has_lkas12 else 0,
      "objects": [],
    }

  return {
    "availMask": int(avail_mask),
    "bsm": bsm,
    "parking": parking,
    "mfc": mfc,
  }


def _extract_adas_blocks(
  adas_ext: dict[str, Any] | None,
  left_blindspot: bool,
  right_blindspot: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
  """Resolve optional `bsm`, `parking`, and `mfc` dicts with carState BSM fallback."""
  bsm = adas_ext.get("bsm") if isinstance(adas_ext, dict) else None
  parking = adas_ext.get("parking") if isinstance(adas_ext, dict) else None
  mfc = adas_ext.get("mfc") if isinstance(adas_ext, dict) else None

  if bsm is None and (left_blindspot or right_blindspot):
    bsm = {
      "available": True,
      "stat": 2,
      "indLeft": 1 if left_blindspot else 0,
      "indRight": 1 if right_blindspot else 0,
      "rctaStat": 0,
      "rctaLeft": 0,
      "rctaRight": 0,
      "rcwStat": 0,
      "rcwWarning": 0,
      "soundWarnStat": 0,
      "cornerWarnMask": 0,
      "cluSoundWarn": False,
    }

  return bsm, parking, mfc


def _extract_radar_errors(err_obj: Any) -> list[str]:
  if err_obj is None:
    return []
  return [flag for flag in _RADAR_ERROR_FLAGS if bool(getattr(err_obj, flag, False))]


def _extract_radar_shim(
  sm: Any,
  v_ego: float,
  radar_ext: dict[int, Any] | None = None,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
  """Extract native millimeter-wave radar health & multi-track point cloud for OpenRadar AR.

  Follows openpilot `radarState` / `RadarData.RadarPoint` conventions:
    - `dRel`: meters forward from front bumper
    - `yRel`: meters lateral in car frame (+LEFT; negate to `yRight = -yRel` in device frame)
    - `vRel`: relative longitudinal speed in m/s (`vLead - vEgo`)
    - `vLead`: absolute longitudinal speed in m/s (`vEgo + vRel`)
    - `aRel`: relative longitudinal acceleration in m/s^2 (0.0 if unreported)
    - `yvRel`: relative lateral velocity in m/s (0.0 if unreported)
    - `leadIndex`: 0 if fused as `radarState.leadOne`, 1 if `leadTwo`, else -1
    - `rcs`: Radar Cross-Section in dBsm (`UNKNOWN_1` on Mando front radar, `None` if unavailable)
    - `state`: Mando track `STATE` (3/4 active, 0 if unavailable)
    - `state2`: Mando track `STATE_2` (0..3 motion/classification flags, 0 if unavailable)

  Always accesses `sm.data.get(...)` (never `'key' in sm`).
  """
  seen_map = getattr(sm, "seen", None)
  valid_map = getattr(sm, "valid", None)

  def _is_seen(svc: str) -> bool:
    return bool(seen_map.get(svc, True)) if isinstance(seen_map, dict) else True

  def _is_valid(svc: str) -> bool:
    return bool(valid_map.get(svc, True)) if isinstance(valid_map, dict) else True

  radar_tracks_msg = sm.data.get("radarTracks")
  radar_state = sm.data.get("radarState")
  car_params = sm.data.get("carParams")

  rt_active = radar_tracks_msg is not None and _is_seen("radarTracks") and _is_valid("radarTracks")
  rs_active = radar_state is not None and _is_seen("radarState")

  # Collect active radar error flags from radarTracks and radarState (deduplicated, stable order)
  error_set: set[str] = set()
  if radar_tracks_msg is not None and _is_seen("radarTracks"):
    error_set.update(_extract_radar_errors(getattr(radar_tracks_msg, "errors", None)))
  if rs_active:
    error_set.update(_extract_radar_errors(getattr(radar_state, "radarErrors", None)))
  radar_errors = [flag for flag in _RADAR_ERROR_FLAGS if flag in error_set]

  # Map fused leadOne/leadTwo radarTrackIds -> leadIndex (0 or 1)
  lead_track_map: dict[int, int] = {}
  has_radar_lead = False
  if rs_active:
    for idx, attr in enumerate(("leadOne", "leadTwo")):
      lead = getattr(radar_state, attr, None)
      if lead is not None and bool(getattr(lead, "present", False)) and bool(getattr(lead, "radar", False)):
        has_radar_lead = True
        tid = getattr(lead, "radarTrackId", -1)
        try:
          tid_int = int(tid)
        except (TypeError, ValueError):
          tid_int = -1
        if tid_int >= 0 and tid_int not in lead_track_map:
          lead_track_map[tid_int] = idx

  cp_unavail: bool | None = None
  if car_params is not None and _is_seen("carParams"):
    raw_unavail = getattr(car_params, "radarUnavailable", None)
    if raw_unavail is not None:
      cp_unavail = bool(raw_unavail)

  if radar_errors or cp_unavail is True:
    return False, radar_errors, []

  radar_available = bool(rt_active or (cp_unavail is False) or has_radar_lead)
  if not rt_active:
    return radar_available, radar_errors, []

  points = getattr(radar_tracks_msg, "points", None)
  if not points:
    return radar_available, radar_errors, []

  tracks: list[dict[str, Any]] = []
  for pt in points:
    try:
      track_id = int(getattr(pt, "trackId", -1))
      d_rel = float(getattr(pt, "dRel", math.nan))
      y_rel = float(getattr(pt, "yRel", math.nan))
      v_rel = float(getattr(pt, "vRel", math.nan))
    except (TypeError, ValueError):
      continue
    if track_id < 0:
      continue
    if not (math.isfinite(d_rel) and math.isfinite(y_rel) and math.isfinite(v_rel)):
      continue
    if not (RADAR_MIN_DIST_M <= d_rel <= RADAR_MAX_DIST_M):
      continue
    if abs(y_rel) > RADAR_MAX_LAT_M or abs(v_rel) > RADAR_MAX_REL_SPEED_MPS:
      continue

    ext_rcs: int | None = None
    ext_state = 0
    ext_state2 = 0
    ext_a_rel = 0.0
    if radar_ext is not None:
      ext = radar_ext.get(track_id)
      if ext is not None:
        if isinstance(ext, tuple) and len(ext) >= 5:
          ext_rcs = int(ext[0])
          ext_state = int(ext[1])
          ext_state2 = int(ext[2])
          ext_a_rel = _finite_float(ext[4], 0.0)
        else:
          raw_rcs = getattr(ext, "rcs_dbsm", None)
          ext_rcs = int(raw_rcs) if raw_rcs is not None else None
          ext_state = int(getattr(ext, "state", 0))
          ext_state2 = int(getattr(ext, "state2", 0))
          ext_a_rel = _finite_float(getattr(ext, "rel_accel", 0.0), 0.0)

    a_rel = _finite_float(getattr(pt, "aRel", 0.0), 0.0)
    if a_rel == 0.0 and ext_a_rel != 0.0:
      a_rel = ext_a_rel
    yv_rel = _finite_float(getattr(pt, "yvRel", 0.0), 0.0)
    v_lead = v_ego + v_rel

    tracks.append({
      "trackId": track_id,
      "dRel": round(d_rel, 2),
      "yRel": round(y_rel, 2),
      "vRel": round(v_rel, 2),
      "vLead": round(v_lead, 2),
      "aRel": round(a_rel, 2),
      "yvRel": round(yv_rel, 2),
      "leadIndex": lead_track_map.get(track_id, -1),
      "rcs": ext_rcs,
      "state": ext_state,
      "state2": ext_state2,
    })

  tracks.sort(key=lambda tr: (tr["dRel"], abs(tr["yRel"]), tr["trackId"]))
  if len(tracks) > MAX_RADAR_TRACKS:
    tracks = tracks[:MAX_RADAR_TRACKS]

  return radar_available, radar_errors, tracks


def _extract_accel_mps2(sm: Any) -> list[float]:
  """Extract raw 3-axis Comma Four windshield IMU acceleration [ax, ay, az] in m/s^2."""
  accel_evt = sm.data.get("accelerometer")
  if accel_evt is None:
    return []
  seen_map = getattr(sm, "seen", None)
  if isinstance(seen_map, dict) and not seen_map.get("accelerometer", False):
    return []
  valid_map = getattr(sm, "valid", None)
  if isinstance(valid_map, dict) and not valid_map.get("accelerometer", True):
    return []
  which_fn = getattr(accel_evt, "which", None)
  if callable(which_fn):
    try:
      if which_fn() != "acceleration":
        return []
    except Exception:
      return []
  acc = getattr(accel_evt, "acceleration", None)
  vec = getattr(acc, "v", None) if acc is not None else None
  if vec is None or len(vec) != 3:
    return []
  try:
    vals = [float(vec[0]), float(vec[1]), float(vec[2])]
  except (TypeError, ValueError, IndexError):
    return []
  if not all(math.isfinite(v) for v in vals):
    return []
  # Reject uninitialized zero vectors (a live 1g IMU always has |a| > 1.0 m/s^2)
  if (vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2]) < 1.0:
    return []
  return [round(vals[0], 3), round(vals[1], 3), round(vals[2], 3)]


def extract_telemetry_base(
  sm: Any,
  *,
  now_ns: int | None = None,
  hba_status: tuple[bool, bool, str] | None = None,
  radar_ext: dict[int, Any] | None = None,
  adas_ext: Any = _UNSET,
  device_type: str = "mici",
) -> dict[str, Any]:
  """Extract all camera-independent AR telemetry fields from a SubMaster instance.

  CRITICAL: Uses `sm.data.get(...)` exclusively (never `'key' in sm`).
  """
  model_v2 = sm.data.get("modelV2")
  calib = sm.data.get("extrinsicsCalibration")
  car_state = sm.data.get("carState")
  selfdrive_state = sm.data.get("selfdriveState")
  selfdrive_state_sp = sm.data.get("selfdriveStateSP")
  device_state = sm.data.get("deviceState")

  # Timestamp & frame ID
  ts_ns = 0
  frame_id = 0
  if model_v2 is not None:
    ts_ns = int(getattr(model_v2, "timestampEof", 0) or 0)
    frame_id = int(getattr(model_v2, "frameId", 0) or 0)
  if ts_ns <= 0:
    log_times = getattr(sm, "logMonoTime", {}) or {}
    ts_ns = int(log_times.get("modelV2", 0) or 0)
  if ts_ns <= 0:
    ts_ns = time.monotonic_ns() if now_ns is None else int(now_ns)

  # Calibration extrinsics
  rpy_calib = _sanitize_vec3(getattr(calib, "rpyCalib", None) if calib is not None else None)
  wide_euler = _sanitize_vec3(getattr(calib, "wideFromDeviceEuler", None) if calib is not None else None)

  cam_height_m = DEFAULT_CAM_HEIGHT_M
  if calib is not None:
    heights = getattr(calib, "height", None)
    if heights and len(heights) > 0:
      h0 = _finite_float(heights[0], DEFAULT_CAM_HEIGHT_M)
      if h0 > 0.1:
        cam_height_m = h0

  # Vehicle state
  v_ego = _finite_float(getattr(car_state, "vEgo", 0.0), 0.0) if car_state is not None else 0.0
  steer_deg = _finite_float(getattr(car_state, "steeringAngleDeg", 0.0), 0.0) if car_state is not None else 0.0
  left_blinker = bool(getattr(car_state, "leftBlinker", False)) if car_state is not None else False
  right_blinker = bool(getattr(car_state, "rightBlinker", False)) if car_state is not None else False
  raw_gear = getattr(car_state, "gearShifter", None) if car_state is not None else None
  gear = str(raw_gear).lower() if raw_gear is not None else ""
  left_blindspot = bool(getattr(car_state, "leftBlindspot", False)) if car_state is not None else False
  right_blindspot = bool(getattr(car_state, "rightBlindspot", False)) if car_state is not None else False

  # Engagement & lateral control state (includes sunnypilot MADS)
  sd_enabled = bool(getattr(selfdrive_state, "enabled", False)) if selfdrive_state is not None else False
  mads_enabled = False
  if selfdrive_state_sp is not None:
    mads = getattr(selfdrive_state_sp, "mads", None)
    if mads is not None:
      mads_enabled = bool(getattr(mads, "enabled", False))
  engaged = sd_enabled or mads_enabled

  lat_active, lat_mode = _extract_lateral_state(sm)

  # HBA state (safe shm read or injected override)
  if hba_status is None:
    hba_active, hba_high, hba_reason = read_hba_status()
  else:
    hba_active, hba_high, hba_reason = hba_status

  # Onroad / device state
  started = bool(getattr(device_state, "started", False)) if device_state is not None else False

  # GPS
  gps_valid, gps_lat, gps_lon, gps_bearing_deg, gps_alt_m = _extract_gps(sm)

  # Model trajectories (33 points -> every 2nd point -> ~17 points)
  # Per openpilot ModelRenderer (openpilot/selfdrive/ui/onroad/model_renderer.py L281-L306)
  # and ui_helpers.py (L176-L186):
  #   - modelV2.position.z is camera-centered (~0 m) -> add camHeightM (_path_offset_z)
  #   - modelV2.laneLines[i].z and modelV2.roadEdges[i].z are already predicted on the road
  #     surface in device frame (~+1.22 m) -> z_offset = 0.0 so they align with road markings!
  path_pts: list[list[float]] = []
  lanes_out: list[dict[str, Any]] = []
  edges_out: list[list[list[float]]] = []

  if model_v2 is not None:
    path_pts = _subsample_xyzt(getattr(model_v2, "position", None), z_offset=cam_height_m, step=2)

    lane_lines = getattr(model_v2, "laneLines", None) or ()
    lane_probs = getattr(model_v2, "laneLineProbs", None) or ()
    for idx in (1, 2):
      if idx < len(lane_lines):
        prob = _finite_float(lane_probs[idx], 0.0) if idx < len(lane_probs) else 0.0
        pts = _subsample_xyzt(lane_lines[idx], z_offset=0.0, step=2)
        lanes_out.append({
          "prob": round(prob, 3),
          "pts": pts,
        })

    road_edges = getattr(model_v2, "roadEdges", None) or ()
    for idx in (0, 1):
      if idx < len(road_edges):
        edges_out.append(_subsample_xyzt(road_edges[idx], z_offset=0.0, step=2))

  leads_out = _extract_leads(sm, v_ego)
  resolved_radar_ext = read_mando_radar_ext() if radar_ext is None else radar_ext
  radar_available, radar_errors, radar_tracks = _extract_radar_shim(sm, v_ego, radar_ext=resolved_radar_ext)
  accel_mps2 = _extract_accel_mps2(sm)
  resolved_adas_ext = read_hyundai_adas_ext() if adas_ext is _UNSET else adas_ext
  bsm_out, parking_out, mfc_out = _extract_adas_blocks(resolved_adas_ext, left_blindspot, right_blindspot)

  return {
    "type": "telemetry",
    "tsNs": ts_ns,
    "frameId": frame_id,
    "rpyCalib": [round(v, 6) for v in rpy_calib],
    "wideFromDeviceEuler": [round(v, 6) for v in wide_euler],
    "camHeightM": round(cam_height_m, 4),
    "vEgoMps": round(v_ego, 3),
    "steerDeg": round(steer_deg, 2),
    "leftBlinker": left_blinker,
    "rightBlinker": right_blinker,
    "gear": gear,
    "leftBlindspot": left_blindspot,
    "rightBlindspot": right_blindspot,
    "engaged": engaged,
    "latActive": lat_active,
    "latMode": lat_mode,
    "hbaActive": bool(hba_active),
    "hbaHigh": bool(hba_high),
    "hbaReason": str(hba_reason),
    "started": started,
    "gpsValid": gps_valid,
    "gpsLat": round(gps_lat, 7) if gps_valid else 0.0,
    "gpsLon": round(gps_lon, 7) if gps_valid else 0.0,
    "gpsBearingDeg": round(gps_bearing_deg, 2) if gps_valid else 0.0,
    "gpsAltM": round(gps_alt_m, 2) if gps_valid else 0.0,
    "path": path_pts,
    "lanes": lanes_out,
    "edges": edges_out,
    "leads": leads_out,
    "radarAvailable": radar_available,
    "radarErrors": radar_errors,
    "radarTracks": radar_tracks,
    "accelMps2": accel_mps2,
    "bsm": bsm_out,
    "parking": parking_out,
    "mfc": mfc_out,
  }


def finalize_telemetry_for_camera(
  base: dict[str, Any],
  cam: str,
  *,
  device_type: str = "mici",
  sensor: str = "os04c10",
) -> dict[str, Any]:
  """Stamp camera-specific geometry and calibTransform onto a base telemetry dict."""
  if cam not in CAMERAS:
    cam = DEFAULT_CAMERA
  cam_w, cam_h, focal_px, is_fisheye, _ = get_camera_intrinsics(cam, device_type=device_type, sensor=sensor)
  calib_transform = compute_calib_transform(
    cam,
    base.get("rpyCalib", (0.0, 0.0, 0.0)),
    base.get("wideFromDeviceEuler", (0.0, 0.0, 0.0)),
    device_type=device_type,
    sensor=sensor,
  )

  return {
    "type": "telemetry",
    "tsNs": base["tsNs"],
    "frameId": base["frameId"],
    "cam": cam,
    "camWidth": cam_w,
    "camHeight": cam_h,
    "focalPx": round(focal_px, 4),
    "isFisheye": is_fisheye,
    "calibTransform": calib_transform,
    "rpyCalib": base["rpyCalib"],
    "wideFromDeviceEuler": base["wideFromDeviceEuler"],
    "camHeightM": base["camHeightM"],
    "vEgoMps": base["vEgoMps"],
    "steerDeg": base["steerDeg"],
    "leftBlinker": base["leftBlinker"],
    "rightBlinker": base["rightBlinker"],
    "gear": base.get("gear", ""),
    "leftBlindspot": bool(base.get("leftBlindspot", False)),
    "rightBlindspot": bool(base.get("rightBlindspot", False)),
    "engaged": base["engaged"],
    "latActive": base["latActive"],
    "latMode": base["latMode"],
    "hbaActive": base["hbaActive"],
    "hbaHigh": base["hbaHigh"],
    "hbaReason": base["hbaReason"],
    "started": base["started"],
    "gpsValid": base["gpsValid"],
    "gpsLat": base["gpsLat"],
    "gpsLon": base["gpsLon"],
    "gpsBearingDeg": base["gpsBearingDeg"],
    "gpsAltM": base["gpsAltM"],
    "path": base["path"],
    "lanes": base["lanes"],
    "edges": base["edges"],
    "leads": base["leads"],
    "radarAvailable": bool(base.get("radarAvailable", False)),
    "radarErrors": list(base.get("radarErrors", ())),
    "radarTracks": list(base.get("radarTracks", ())),
    "accelMps2": base.get("accelMps2", []),
    "bsm": base.get("bsm"),
    "parking": base.get("parking"),
    "mfc": base.get("mfc"),
  }


def build_telemetry(
  sm: Any,
  cam: str = DEFAULT_CAMERA,
  *,
  now_ns: int | None = None,
  hba_status: tuple[bool, bool, str] | None = None,
  radar_ext: dict[int, Any] | None = None,
  adas_ext: Any = _UNSET,
  device_type: str = "mici",
  sensor: str | None = None,
) -> dict[str, Any]:
  """Build a complete camera-ready AR telemetry JSON dictionary from a SubMaster."""
  resolved_sensor = sensor
  if resolved_sensor is None:
    cam_state = sm.data.get("narrowRoadCameraState")
    if cam_state is not None and getattr(cam_state, "sensor", None) is not None:
      s_val = str(cam_state.sensor)
      if s_val and s_val != "unknown":
        resolved_sensor = s_val
  if not resolved_sensor:
    resolved_sensor = "os04c10"

  resolved_dev = device_type
  dev_state = sm.data.get("deviceState")
  if dev_state is not None and getattr(dev_state, "deviceType", None) is not None:
    d_val = str(dev_state.deviceType)
    if d_val and d_val != "unknown":
      resolved_dev = d_val

  base = extract_telemetry_base(
    sm,
    now_ns=now_ns,
    hba_status=hba_status,
    radar_ext=radar_ext,
    adas_ext=adas_ext,
    device_type=resolved_dev,
  )
  return finalize_telemetry_for_camera(base, cam, device_type=resolved_dev, sensor=resolved_sensor)


def build_discovery_beacon(
  *,
  dongle_id: str,
  device_type: str,
  car_fingerprint: str,
  ws_port: int,
  started: bool,
) -> dict[str, Any]:
  """Build the UDP port 8092 JSON discovery beacon payload."""
  return {
    "proto": PROTO_VERSION,
    "dongleId": str(dongle_id or ""),
    "deviceType": str(device_type or "mici"),
    "carFingerprint": str(car_fingerprint or ""),
    "wsPort": int(ws_port),
    "cameras": list(CAMERA_NAMES),
    "started": bool(started),
  }
