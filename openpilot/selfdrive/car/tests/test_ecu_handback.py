#!/usr/bin/env python3
import os
import tempfile
import unittest
from unittest import mock

from openpilot.selfdrive.car.card import _disabled_ecus_shm_path, write_disabled_ecus_handoff


class TestEcuHandbackShm(unittest.TestCase):
  def test_write_and_clear_disabled_ecus_handoff(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      with mock.patch("openpilot.selfdrive.car.card.Paths.shm_path", return_value=tmpdir), \
           mock.patch.dict(os.environ, {"OPENPILOT_PREFIX": "_test_handback"}):
        expected_path = os.path.join(tmpdir, "openpilot_disabled_ecus_test_handback")
        self.assertEqual(_disabled_ecus_shm_path(), expected_path)

        write_disabled_ecus_handoff([(0x7d0, 0, None)])
        with open(expected_path, encoding="ascii") as f:
          self.assertEqual(f.read(), "0x7d0:0\n")

        write_disabled_ecus_handoff([(0x750, 0, 0x0f), (0x730, 1, None)])
        with open(expected_path, encoding="ascii") as f:
          self.assertEqual(f.read(), "0x750:0:0xf\n0x730:1\n")

        write_disabled_ecus_handoff([])
        self.assertFalse(os.path.exists(expected_path))

        # Idempotent clear when file does not exist
        write_disabled_ecus_handoff([])
        self.assertFalse(os.path.exists(expected_path))


if __name__ == "__main__":
  unittest.main()
