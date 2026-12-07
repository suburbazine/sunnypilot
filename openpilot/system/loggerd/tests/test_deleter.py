from collections import namedtuple
from pathlib import Path
from collections.abc import Sequence
import tempfile
from unittest import mock

import openpilot.system.loggerd.deleter as deleter
from openpilot.system.loggerd.tests.loggerd_tests_common import UploaderTestCase

Stats = namedtuple("Stats", ['f_bavail', 'f_blocks', 'f_frsize'])


class TestDeleter(UploaderTestCase):
  # Deletion behavior is independent of file size; use smaller files to keep these tests fast.
  def make_file_with_data(self, f_dir: str, fn: str, size_mb: float = .001, lock: bool = False,
                          upload_xattr: bytes | None = None, preserve_xattr: bytes | None = None) -> Path:
    return super().make_file_with_data(f_dir, fn, size_mb, lock, upload_xattr, preserve_xattr)

  def fake_statvfs(self, d):
    return self.fake_stats

  def setup_method(self):
    self.f_type = "fcamera.hevc"
    super().openpilot_setup_method()
    self.fake_stats = Stats(f_bavail=0, f_blocks=10, f_frsize=4096)
    self.enterContext(mock.patch.object(deleter.os, "statvfs", self.fake_statvfs))

  def test_delete(self):
    f_path = self.make_file_with_data(self.seg_dir, self.f_type)
    assert deleter.deleter_step() == (True, str(f_path.parent))
    assert not f_path.exists()

  def assertDeleteOrder(self, f_paths: Sequence[Path]) -> None:
    deleted_order = []
    for _ in f_paths:
      out_of_space, deleted_path = deleter.deleter_step()
      assert out_of_space and deleted_path is not None
      deleted_order.append(next(f for f in f_paths if f.parent == Path(deleted_path)))

    assert deleted_order == f_paths, "Files not deleted in expected order"

  def test_delete_order(self):
    self.assertDeleteOrder([
      self.make_file_with_data(self.seg_format.format(0), self.f_type),
      self.make_file_with_data(self.seg_format.format(1), self.f_type),
      self.make_file_with_data(self.seg_format2.format(0), self.f_type),
    ])

  def test_delete_many_preserved(self):
    self.assertDeleteOrder([
      self.make_file_with_data(self.seg_format.format(0), self.f_type),
      self.make_file_with_data(self.seg_format.format(1), self.f_type, preserve_xattr=deleter.PRESERVE_ATTR_VALUE),
      self.make_file_with_data(self.seg_format.format(2), self.f_type),
    ] + [
      self.make_file_with_data(self.seg_format2.format(i), self.f_type, preserve_xattr=deleter.PRESERVE_ATTR_VALUE)
      for i in range(5)
    ])

  def test_delete_last(self):
    self.assertDeleteOrder([
      self.make_file_with_data(self.seg_format.format(1), self.f_type),
      self.make_file_with_data(self.seg_format2.format(0), self.f_type),
      self.make_file_with_data(self.seg_format.format(0), self.f_type, preserve_xattr=deleter.PRESERVE_ATTR_VALUE),
      self.make_file_with_data("boot", self.seg_format[:-4]),
      self.make_file_with_data("crash", self.seg_format2[:-4]),
    ])

  def test_no_delete_when_available_space(self):
    f_path = self.make_file_with_data(self.seg_dir, self.f_type)

    block_size = 4096
    available = (10 * 1024 * 1024 * 1024) / block_size  # 10GB free
    self.fake_stats = Stats(f_bavail=available, f_blocks=10, f_frsize=block_size)

    assert deleter.deleter_step() == (False, None)
    assert f_path.exists(), "File deleted with available space"

  def test_no_delete_with_lock_file(self):
    f_path = self.make_file_with_data(self.seg_dir, self.f_type, lock=True)

    assert deleter.deleter_step() == (True, None)
    assert f_path.exists(), "File deleted when locked"

  def test_offload_to_external_excludes_dcam_keeps_ecam_fcam_logs(self):
    with tempfile.TemporaryDirectory() as td:
      ext_root = Path(td) / "external_realdata"
      ext_root.mkdir()
      stale_tmp = ext_root / f"{deleter.EXTERNAL_TMP_PREFIX}stale_seg"
      stale_tmp.mkdir()
      (stale_tmp / "partial.bin").write_bytes(b"stale")

      seg = self.seg_format.format(0)
      self.make_file_with_data(seg, "dcamera.hevc")
      self.make_file_with_data(seg, "ecamera.hevc")
      self.make_file_with_data(seg, "fcamera.hevc")
      self.make_file_with_data(seg, "qcamera.ts")
      self.make_file_with_data(seg, "rlog.zst")
      self.make_file_with_data(seg, "qlog.zst")

      block_size = 4096
      ext_free = Stats(f_bavail=(20 * 1024 * 1024 * 1024) // block_size, f_blocks=(100 * 1024 * 1024 * 1024) // block_size, f_frsize=block_size)

      def statvfs_by_path(path):
        return ext_free if str(path) == str(ext_root) else self.fake_stats

      with (
        mock.patch.object(deleter.Paths, "log_root_external", return_value=str(ext_root)),
        mock.patch.dict("openpilot.system.loggerd.config.PATH_DICT", {"external": str(ext_root)}),
        mock.patch.object(Path, "is_mount", return_value=True),
        mock.patch.object(deleter.os, "statvfs", side_effect=statvfs_by_path),
      ):
        out_of_space, handled = deleter.deleter_step()

      assert out_of_space and handled is not None
      assert not (Path(deleter.Paths.log_root()) / seg).exists()
      assert not stale_tmp.exists()

      offloaded = ext_root / seg
      assert offloaded.is_dir()
      kept = sorted(p.name for p in offloaded.iterdir())
      assert kept == ["ecamera.hevc", "fcamera.hevc", "qcamera.ts", "qlog.zst", "rlog.zst"]
      assert not (offloaded / "dcamera.hevc").exists()

  def test_offload_external_rotation_skips_lost_and_found(self):
    with tempfile.TemporaryDirectory() as td:
      ext_root = Path(td) / "external_realdata"
      ext_root.mkdir()
      (ext_root / "lost+found").mkdir()
      old_seg2 = ext_root / self.seg_format.format(2)
      old_seg10 = ext_root / self.seg_format.format(10)
      old_seg2.mkdir()
      old_seg10.mkdir()
      (old_seg2 / "rlog.zst").write_bytes(b"old2")
      (old_seg10 / "rlog.zst").write_bytes(b"old10")

      new_seg = self.seg_format2.format(0)
      self.make_file_with_data(new_seg, "ecamera.hevc")
      self.make_file_with_data(new_seg, "dcamera.hevc")

      block_size = 4096
      ext_full = Stats(f_bavail=0, f_blocks=100, f_frsize=block_size)
      ext_ok = Stats(f_bavail=(20 * 1024 * 1024 * 1024) // block_size, f_blocks=(100 * 1024 * 1024 * 1024) // block_size, f_frsize=block_size)
      ext_calls = {"n": 0}

      def statvfs_by_path(path):
        if str(path) == str(ext_root):
          ext_calls["n"] += 1
          # First check (bytes + percent) sees full; after deleting oldest seg2, sees space free
          return ext_full if ext_calls["n"] <= 2 else ext_ok
        return self.fake_stats

      with (
        mock.patch.object(deleter.Paths, "log_root_external", return_value=str(ext_root)),
        mock.patch.dict("openpilot.system.loggerd.config.PATH_DICT", {"external": str(ext_root)}),
        mock.patch.object(Path, "is_mount", return_value=True),
        mock.patch.object(deleter.os, "statvfs", side_effect=statvfs_by_path),
      ):
        out_of_space, handled = deleter.deleter_step()

      assert out_of_space and handled is not None
      assert (ext_root / "lost+found").is_dir(), "lost+found must never be deleted"
      assert not old_seg2.exists(), "Chronologically oldest external segment (--2) should be rotated before --10"
      assert old_seg10.exists()
      assert (ext_root / new_seg / "ecamera.hevc").exists()
      assert not (ext_root / new_seg / "dcamera.hevc").exists()

  def test_offload_error_cleans_tmp_and_falls_back_to_delete(self):
    with tempfile.TemporaryDirectory() as td:
      ext_root = Path(td) / "external_realdata"
      ext_root.mkdir()
      seg = self.seg_format.format(0)
      self.make_file_with_data(seg, "fcamera.hevc")

      block_size = 4096
      ext_free = Stats(f_bavail=(20 * 1024 * 1024 * 1024) // block_size, f_blocks=(100 * 1024 * 1024 * 1024) // block_size, f_frsize=block_size)

      def statvfs_by_path(path):
        return ext_free if str(path) == str(ext_root) else self.fake_stats

      with (
        mock.patch.object(deleter.Paths, "log_root_external", return_value=str(ext_root)),
        mock.patch.dict("openpilot.system.loggerd.config.PATH_DICT", {"external": str(ext_root)}),
        mock.patch.object(Path, "is_mount", return_value=True),
        mock.patch.object(deleter.os, "statvfs", side_effect=statvfs_by_path),
        mock.patch.object(deleter, "_copy_file_synced", side_effect=OSError("USB disconnected")),
      ):
        out_of_space, handled = deleter.deleter_step()

      assert out_of_space and handled is not None
      assert not (Path(deleter.Paths.log_root()) / seg).exists()
      assert not any(p.name.startswith(deleter.EXTERNAL_TMP_PREFIX) for p in ext_root.iterdir())
