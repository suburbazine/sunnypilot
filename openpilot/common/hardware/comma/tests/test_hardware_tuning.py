import os
import tempfile
import time
from unittest import mock

from openpilot.common.hardware.comma import hardware as hw
from openpilot.common.test import OpenpilotTestCase


class TestHardwareTuning(OpenpilotTestCase):
  def test_find_kthread_pids_matches_display_and_rotator_only(self):
    with tempfile.TemporaryDirectory() as proc_root:
      entries = {
        "100": "kworker/0:1",
        "440": "crtc_commit:109",
        "441": "crtc_event:109",
        "458": "rot_commitq_0_0",
        "460": "rot_doneq_0_0",
        "462": "rot_fenceq_0_0",
        "notapid": "crtc_commit:999",
      }
      for pid, comm in entries.items():
        d = os.path.join(proc_root, pid)
        os.makedirs(d)
        with open(os.path.join(d, "comm"), "w") as f:
          f.write(comm + "\n")

      pids = sorted(hw._find_kthread_pids(hw.DISPLAY_KTHREAD_PREFIXES, proc_root=proc_root))
      self.assertEqual(pids, [440, 441, 458, 460, 462])

  def test_maybe_fstrim_data_rate_limited(self):
    with tempfile.TemporaryDirectory() as tmp:
      stamp = os.path.join(tmp, "last_fstrim")
      with mock.patch("os.path.exists", side_effect=lambda p: p == "/usr/sbin/fstrim" or os.path.lexists(p)), \
           mock.patch("subprocess.Popen") as popen:
        self.assertTrue(hw._maybe_fstrim_data(stamp_path=stamp, min_interval_s=3600.0))
        self.assertEqual(popen.call_count, 1)
        # Second call inside window must not re-run fstrim
        self.assertFalse(hw._maybe_fstrim_data(stamp_path=stamp, min_interval_s=3600.0))
        self.assertEqual(popen.call_count, 1)
        # Expired timestamp triggers again
        old = time.time() - 7200.0
        os.utime(stamp, (old, old))
        self.assertTrue(hw._maybe_fstrim_data(stamp_path=stamp, min_interval_s=3600.0))
        self.assertEqual(popen.call_count, 2)

  def test_write_if_exists_skips_missing_paths_and_catches_oserror(self):
    with mock.patch.object(hw, "sudo_write") as sw:
      self.assertFalse(hw._write_if_exists("1", "/nonexistent/path/for/test"))
      sw.assert_not_called()
    with mock.patch("os.path.exists", return_value=True), \
         mock.patch.object(hw, "sudo_write", side_effect=OSError(22, "Invalid argument")):
      self.assertFalse(hw._write_if_exists("50", "/fake/sysfs/node"))
