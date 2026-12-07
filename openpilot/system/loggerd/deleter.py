#!/usr/bin/env python3
import os
import time
import shutil
import threading
from pathlib import Path
from openpilot.common.hardware.hw import Paths
from openpilot.common.swaglog import cloudlog
from openpilot.system.loggerd.config import get_available_bytes, get_available_percent
from openpilot.system.loggerd.uploader import listdir_by_creation
from openpilot.system.loggerd.xattr_cache import getxattr

MIN_BYTES = 5 * 1024 * 1024 * 1024
MIN_PERCENT = 10

DELETE_LAST = ['boot', 'crash']

PRESERVE_ATTR_NAME = 'user.preserve'
PRESERVE_ATTR_VALUE = b'1'
PRESERVE_COUNT = 5

EXTERNAL_EXCLUDE_PREFIXES = ('dcamera.',)
EXTERNAL_TMP_PREFIX = '.offload_tmp_'
EXTERNAL_IGNORE_DIRS = frozenset({'lost+found'})
OFFLOAD_COPY_CHUNK_BYTES = 1024 * 1024


def has_preserve_xattr(d: str) -> bool:
  return getxattr(os.path.join(Paths.log_root(), d), PRESERVE_ATTR_NAME) == PRESERVE_ATTR_VALUE


def should_offload_file(filename: str) -> bool:
  return not filename.startswith(EXTERNAL_EXCLUDE_PREFIXES)


def _list_external_dirs(dst_root: str) -> list[str]:
  return [
    d for d in listdir_by_creation(dst_root)
    if not d.startswith('.') and d not in EXTERNAL_IGNORE_DIRS
  ]


def _cleanup_external_tmp(dst_root: str) -> None:
  try:
    for entry in os.listdir(dst_root):
      if entry.startswith(EXTERNAL_TMP_PREFIX):
        shutil.rmtree(os.path.join(dst_root, entry), ignore_errors=True)
  except OSError:
    pass


def _copy_file_synced(src_file: str, dst_file: str) -> None:
  with open(src_file, 'rb') as sf, open(dst_file, 'wb') as df:
    shutil.copyfileobj(sf, df, length=OFFLOAD_COPY_CHUNK_BYTES)
    df.flush()
    os.fsync(df.fileno())
  try:
    shutil.copystat(src_file, dst_file)
  except OSError:
    pass


def offload_dir_to_external(src_dir: str, dst_root: str, dir_name: str) -> str:
  """Atomically copy a segment/log directory to external storage, excluding driver camera files."""
  _cleanup_external_tmp(dst_root)

  # Rotate oldest external directories if external storage is low on space
  for _ in range(10):
    out_of_bytes_ext = get_available_bytes(default=MIN_BYTES + 1, path_type="external") < MIN_BYTES
    out_of_percent_ext = get_available_percent(default=MIN_PERCENT + 1, path_type="external") < MIN_PERCENT
    if not (out_of_bytes_ext or out_of_percent_ext):
      break

    dirs_ext = _list_external_dirs(dst_root)
    if not dirs_ext:
      break
    deleted_any = False
    for delete_dir_ext in dirs_ext:
      delete_path_ext = os.path.join(dst_root, delete_dir_ext)
      try:
        cloudlog.warning(f"deleting {delete_path_ext}")
        shutil.rmtree(delete_path_ext)
        deleted_any = True
        break
      except OSError:
        cloudlog.exception(f"issue deleting {delete_path_ext}")
    if not deleted_any:
      break

  tmp_path = os.path.join(dst_root, f"{EXTERNAL_TMP_PREFIX}{dir_name}")
  final_path = os.path.join(dst_root, dir_name)

  try:
    os.makedirs(tmp_path, exist_ok=True)
    for root, dirs, files in os.walk(src_dir):
      rel_root = os.path.relpath(root, src_dir)
      dst_sub = tmp_path if rel_root == '.' else os.path.join(tmp_path, rel_root)
      os.makedirs(dst_sub, exist_ok=True)
      for fname in files:
        if not should_offload_file(fname):
          continue
        _copy_file_synced(os.path.join(root, fname), os.path.join(dst_sub, fname))

    if os.path.exists(final_path):
      shutil.rmtree(final_path)
    os.replace(tmp_path, final_path)
    try:
      dir_fd = os.open(dst_root, os.O_RDONLY)
      try:
        os.fsync(dir_fd)
      finally:
        os.close(dir_fd)
    except OSError:
      pass
    return final_path
  except Exception:
    shutil.rmtree(tmp_path, ignore_errors=True)
    raise


def get_preserved_segments(dirs_by_creation: list[str]) -> set[str]:
  # skip deleting most recent N preserved segments (and their prior segment)
  preserved = set()
  for n, d in enumerate(filter(has_preserve_xattr, reversed(dirs_by_creation))):
    if n == PRESERVE_COUNT:
      break
    date_str, _, seg_str = d.rpartition("--")

    # ignore non-segment directories
    if not date_str:
      continue
    try:
      seg_num = int(seg_str)
    except ValueError:
      continue

    # preserve segment and two prior
    for _seg_num in range(max(0, seg_num - 2), seg_num + 1):
      preserved.add(f"{date_str}--{_seg_num}")

  return preserved


def deleter_step() -> tuple[bool, str | None]:
  out_of_bytes = get_available_bytes(default=MIN_BYTES + 1) < MIN_BYTES
  out_of_percent = get_available_percent(default=MIN_PERCENT + 1) < MIN_PERCENT
  out_of_space = out_of_percent or out_of_bytes
  if not out_of_space:
    return False, None

  dirs = listdir_by_creation(Paths.log_root())
  preserved_dirs = get_preserved_segments(dirs)

  # remove or offload the earliest directory we can
  for delete_dir in sorted(dirs, key=lambda d: (d in DELETE_LAST, d in preserved_dirs)):
    delete_path = os.path.join(Paths.log_root(), delete_dir)

    if any(name.endswith(".lock") for name in os.listdir(delete_path)):
      continue

    ext_root = Paths.log_root_external()
    if Path(ext_root).is_mount():
      try:
        start = time.monotonic()
        path_external = offload_dir_to_external(delete_path, ext_root, delete_dir)
        shutil.rmtree(delete_path)
        cloudlog.warning(f"offloaded {delete_path} to {path_external} (excluding dcam) in {time.monotonic() - start:.2f}s")
        return True, delete_path
      except Exception:
        cloudlog.exception(f"issue offloading {delete_path} to {ext_root}, falling back to delete")
        try:
          cloudlog.warning(f"deleting {delete_path}")
          shutil.rmtree(delete_path)
          return True, delete_path
        except OSError:
          cloudlog.exception(f"issue deleting {delete_path}")
      continue

    try:
      cloudlog.info(f"deleting {delete_path}")
      shutil.rmtree(delete_path)
      return True, delete_path
    except OSError:
      cloudlog.exception(f"issue deleting {delete_path}")
  return True, None


def deleter_thread(exit_event: threading.Event):
  while not exit_event.is_set():
    out_of_space, _ = deleter_step()
    exit_event.wait(0.1 if out_of_space else 30)


def main():
  try:
    os.nice(10)
  except OSError:
    pass
  deleter_thread(threading.Event())


if __name__ == "__main__":
  main()
