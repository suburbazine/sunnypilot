#!/usr/bin/env python3
"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import os
os.environ['GMMU'] = '0'
import multiprocessing
import time
from openpilot.common.hardware import HARDWARE
from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.modeld_v2.frame_fusion import fused_with_warp
from openpilot.sunnypilot.modeld_v2.helpers import cache_is_fresh, load_model
from openpilot.sunnypilot.models.helpers import get_selected_bundle


def _camera_dims() -> tuple[int, int]:
  return (1344, 760) if HARDWARE.get_device_type() == "mici" else (1928, 1208)


def _warmup_worker(path: str, cam_w: int, cam_h: int) -> None:
  load_model(path, extend=fused_with_warp(cam_w, cam_h, False))


def main():
  """
  The main entry point for offroad cache creation.
  Runs every 10 seconds and checks for a stale qcom model cache.
  """
  params, failed, spawn = Params(), set(), multiprocessing.get_context("spawn")
  cam_w, cam_h = _camera_dims()
  extend = fused_with_warp(cam_w, cam_h, False)
  while True:
    bundle = get_selected_bundle(params, "qcom")
    path = os.path.join(Paths.model_root(), bundle.models[0].artifact.fileName) if bundle and bundle.models else ""
    if os.path.isfile(path):
      st = os.stat(path)
      attempt = (path, st.st_size, st.st_mtime_ns)
      if attempt not in failed and not cache_is_fresh(path, extend=extend):
        (worker := spawn.Process(target=_warmup_worker, args=(path, cam_w, cam_h), daemon=True)).start()
        worker.join()
        if not cache_is_fresh(path, extend=extend):
          cloudlog.error(f"model cache warmup failed for {path} with exit code {worker.exitcode}")
          failed.add(attempt)
    time.sleep(10)


if __name__ == "__main__":
  main()
