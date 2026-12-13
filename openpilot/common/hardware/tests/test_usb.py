import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from openpilot.common.hardware import usb
from openpilot.selfdrive.modeld import helpers as modeld_helpers


class TestUsbChestnutDetection(unittest.TestCase):
  def test_cable_connected_false_when_typec_mode_nothing_attached_with_latched_cc(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cc = root / "typec_cc_orientation"
      mode = root / "typec_mode"
      cc.write_text("2\n")
      mode.write_text("Nothing attached\n")
      with mock.patch.object(usb, "TYPEC_CC_ORIENTATION_PATH", cc), \
           mock.patch.object(usb, "TYPEC_MODE_PATH", mode):
        self.assertFalse(usb.cable_connected())

  def test_cable_connected_true_when_sink_attached(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cc = root / "typec_cc_orientation"
      mode = root / "typec_mode"
      cc.write_text("2\n")
      mode.write_text("Sink attached (default current)\n")
      with mock.patch.object(usb, "TYPEC_CC_ORIENTATION_PATH", cc), \
           mock.patch.object(usb, "TYPEC_MODE_PATH", mode):
        self.assertTrue(usb.cable_connected())

  def test_cable_connected_falls_back_to_cc_when_typec_mode_missing(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cc = root / "typec_cc_orientation"
      mode = root / "typec_mode_missing"
      cc.write_text("1\n")
      with mock.patch.object(usb, "TYPEC_CC_ORIENTATION_PATH", cc), \
           mock.patch.object(usb, "TYPEC_MODE_PATH", mode):
        self.assertTrue(usb.cable_connected())
      cc.write_text("0\n")
      with mock.patch.object(usb, "TYPEC_CC_ORIENTATION_PATH", cc), \
           mock.patch.object(usb, "TYPEC_MODE_PATH", mode):
        self.assertFalse(usb.cable_connected())

  def test_non_chestnut_usb_device_connected_filters_root_hubs_secondary_ctrl_and_chestnut(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      primary_ctrl = root / usb.PRIMARY_USB_CONTROLLER
      secondary_ctrl = root / "a800000.ssusb"

      def make_dev(ctrl_dir: Path, name: str, vid: str, pid: str) -> Path:
        d = ctrl_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "idVendor").write_text(vid + "\n")
        (d / "idProduct").write_text(pid + "\n")
        return d

      modem = make_dev(secondary_ctrl, "1-1", "2c7c", "6007")
      root_hub = make_dev(primary_ctrl, "usb3", "1d6b", "0003")
      chestnut = make_dev(primary_ctrl, "3-1", "add1", "0001")
      chestnut_rom = make_dev(primary_ctrl, "3-2", "174c", "2464")
      ssd = make_dev(primary_ctrl, "3-3", "04e8", "4001")

      with mock.patch.object(usb, "usb_devices", return_value=[modem, root_hub, chestnut, chestnut_rom]):
        self.assertFalse(usb.non_chestnut_usb_device_connected())

      with mock.patch.object(usb, "usb_devices", return_value=[modem, root_hub, ssd]):
        self.assertTrue(usb.non_chestnut_usb_device_connected())

  def test_wait_for_chestnut_aborts_immediately_when_cable_detached_or_non_chestnut(self):
    t0 = time.monotonic()
    with mock.patch.object(modeld_helpers, "chestnut_present", return_value=False), \
         mock.patch.object(modeld_helpers, "cable_connected", return_value=False), \
         mock.patch.object(modeld_helpers, "non_chestnut_usb_device_connected", return_value=False):
      with self.assertRaisesRegex(TimeoutError, "disconnected"):
        modeld_helpers.wait_for_chestnut(timeout=10.0)
    self.assertLess(time.monotonic() - t0, 1.0)

    t1 = time.monotonic()
    with mock.patch.object(modeld_helpers, "chestnut_present", return_value=False), \
         mock.patch.object(modeld_helpers, "cable_connected", return_value=True), \
         mock.patch.object(modeld_helpers, "non_chestnut_usb_device_connected", return_value=True):
      with self.assertRaisesRegex(TimeoutError, "non-chestnut"):
        modeld_helpers.wait_for_chestnut(timeout=10.0)
    self.assertLess(time.monotonic() - t1, 1.0)


if __name__ == "__main__":
  unittest.main()
