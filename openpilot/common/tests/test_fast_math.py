import importlib.util
import math
import random
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.common.fast_math import (
  InterpTable,
  MovingAverage,
  _PyInterpTable,
  _PyMovingAverage,
  _py_clip,
  _py_interp,
  clip,
  interp,
)
from openpilot.common.filter_simple import BounceFilter, FirstOrderFilter
from openpilot.common.pid import PIDController

_HAS_REALTIME = (
  importlib.util.find_spec("setproctitle") is not None
  and importlib.util.find_spec("capnp") is not None
)


class _RefPIDController:
  """Original numpy-based PIDController reference for numerical equivalence checks."""
  def __init__(self, k_p, k_i, k_d=0., pos_limit=1e308, neg_limit=-1e308, rate=100):
    self._k_p = ([0], [k_p]) if isinstance(k_p, (int, float)) else k_p
    self._k_i = ([0], [k_i]) if isinstance(k_i, (int, float)) else k_i
    self._k_d = ([0], [k_d]) if isinstance(k_d, (int, float)) else k_d
    self.pos_limit = pos_limit
    self.neg_limit = neg_limit
    self.i_dt = 1.0 / rate
    self.speed = 0.0
    self.reset()

  def reset(self):
    self.p = 0.0
    self.i = 0.0
    self.d = 0.0
    self.f = 0.0
    self.control = 0

  def update(self, error, error_rate=0.0, speed=0.0, feedforward=0., freeze_integrator=False):
    self.speed = speed
    self.p = np.interp(self.speed, self._k_p[0], self._k_p[1]) * float(error)
    self.d = np.interp(self.speed, self._k_d[0], self._k_d[1]) * error_rate
    self.f = feedforward
    if not freeze_integrator:
      i = self.i + np.interp(self.speed, self._k_i[0], self._k_i[1]) * self.i_dt * error
      test_control = self.p + i + self.d + self.f
      i_upperbound = self.i if test_control > self.pos_limit else self.pos_limit
      i_lowerbound = self.i if test_control < self.neg_limit else self.neg_limit
      self.i = np.clip(i, i_lowerbound, i_upperbound)
    control = self.p + self.i + self.d + self.f
    self.control = np.clip(control, self.neg_limit, self.pos_limit)
    return self.control


class TestFastMath(unittest.TestCase):
  def test_clip_equivalence(self):
    rng = random.Random(42)
    for fn in (clip, _py_clip):
      for _ in range(2000):
        x = rng.uniform(-100.0, 100.0)
        lo = rng.uniform(-50.0, 50.0)
        hi = rng.uniform(-50.0, 50.0)
        expected = float(np.clip(x, lo, hi))
        self.assertEqual(fn(x, lo, hi), expected)

      # Edge cases: NaN, infinities, lo > hi, lo == hi
      self.assertTrue(math.isnan(fn(float("nan"), -1.0, 1.0)))
      self.assertEqual(fn(float("-inf"), -1.0, 1.0), -1.0)
      self.assertEqual(fn(float("inf"), -1.0, 1.0), 1.0)
      self.assertEqual(fn(0.0, 2.0, 1.0), float(np.clip(0.0, 2.0, 1.0)))
      self.assertEqual(fn(0.5, 2.0, 1.0), float(np.clip(0.5, 2.0, 1.0)))
      self.assertEqual(fn(3.0, 2.0, 1.0), float(np.clip(3.0, 2.0, 1.0)))
      self.assertEqual(fn(5.0, 3.0, 3.0), 3.0)

  def test_interp_and_table_equivalence(self):
    rng = random.Random(123)
    cases = [
      ([0.0], [42.0]),
      ([0.0, 10.0], [-1.0, 5.0]),
      ([0.0, 5.0, 10.0, 20.0, 30.0], [1.5, 1.2, 0.9, 0.6, 0.4]),
      (tuple(range(16)), tuple(math.sin(i * 0.3) for i in range(16))),
      (np.linspace(-10.0, 40.0, 25), np.cos(np.linspace(-10.0, 40.0, 25))),
      # Duplicate breakpoints (step functions)
      ([0.0, 0.0, 1.0], [10.0, 20.0, 30.0]),
      ([0.0, 1.0, 1.0, 2.0], [0.0, 10.0, 20.0, 30.0]),
      ([0.0, 1.0, 2.0, 2.0], [0.0, 10.0, 20.0, 30.0]),
    ]
    for xp, fp in cases:
      tbl = InterpTable(xp, fp)
      py_tbl = _PyInterpTable(xp, fp)
      test_xs = [
        float("-inf"), float("inf"), float("nan"),
        -100.0, 100.0,
        *[float(v) for v in xp],
        *[rng.uniform(float(xp[0]) - 5.0, float(xp[-1]) + 5.0) for _ in range(200)],
      ]
      for x in test_xs:
        expected = float(np.interp(x, xp, fp))
        for got in (interp(x, xp, fp), _py_interp(x, xp, fp), tbl(x), py_tbl(x)):
          if math.isnan(expected):
            self.assertTrue(math.isnan(got))
          else:
            self.assertLessEqual(abs(got - expected), 1e-14, f"x={x}, xp={xp}, got={got}, expected={expected}")

    with self.assertRaises(ValueError):
      interp(1.0, [], [])
    with self.assertRaises(ValueError):
      interp(1.0, [0.0, 1.0], [0.0])
    with self.assertRaises(ValueError):
      InterpTable([], [])
    with self.assertRaises(ValueError):
      InterpTable([0.0, 1.0], [0.0])

  def test_moving_average_equivalence(self):
    rng = random.Random(7)
    for win in (1, 5, 20, 100):
      for cls in (MovingAverage, _PyMovingAverage):
        ma = cls(win)
        self.assertTrue(math.isnan(ma.get_average()))
        ref_buf = [0.0] * win
        ref_idx = 0
        ref_cnt = 0
        ref_sum = 0.0
        for _ in range(win * 3 + 17):
          v = rng.uniform(0.005, 0.05)
          ma.add_value(v)
          ref_sum -= ref_buf[ref_idx]
          ref_buf[ref_idx] = v
          ref_sum += v
          ref_idx = (ref_idx + 1) % win
          ref_cnt = min(ref_cnt + 1, win)
          self.assertEqual(ma.count, ref_cnt)
          self.assertEqual(ma.index, ref_idx)
          self.assertEqual(ma.sum, ref_sum)
          self.assertEqual(ma.get_average(), ref_sum / ref_cnt)
        self.assertEqual(ma.buffer, ref_buf)

  def test_first_order_and_bounce_filter(self):
    # Scalar + uninitialized start
    f = FirstOrderFilter(0.0, 0.5, 0.01, initialized=False)
    self.assertEqual(f.update(3.5), 3.5)
    self.assertTrue(f.initialized)
    expected = 3.5
    alpha = 0.01 / (0.5 + 0.01)
    for x in (4.0, 2.0, -1.5, 0.0):
      expected = (1.0 - alpha) * expected + alpha * x
      self.assertEqual(f.update(x), expected)

    # Direct alpha mutation still works
    f.alpha = 0.25
    expected = (1.0 - 0.25) * expected + 0.25 * 10.0
    self.assertEqual(f.update(10.0), expected)

    # NumPy ndarray support (used by blendful.py)
    fa = FirstOrderFilter(np.zeros(2), 2.0, 0.05)
    out = fa.update(np.array([1.0, 2.0]))
    self.assertIsInstance(out, np.ndarray)
    np.testing.assert_allclose(out, (0.05 / 2.05) * np.array([1.0, 2.0]))

    # BounceFilter sanity
    bf = BounceFilter(0.0, 0.1, 1.0 / 60.0)
    val = bf.update(1.0)
    self.assertGreater(val, 0.0)

  def test_pid_controller_equivalence(self):
    rng = random.Random(99)
    configs = [
      dict(k_p=0.0, k_i=([0., 35.], [0.3, 0.1]), k_d=0.0, pos_limit=2.0, neg_limit=-3.5, rate=100),
      dict(k_p=([0., 10., 20., 35.], [1.0, 0.8, 0.6, 0.4]), k_i=0.3, k_d=0.05, pos_limit=1.0, neg_limit=-1.0, rate=100),
      dict(k_p=([0., 15., 30.], [0.5, 0.4, 0.2]), k_i=([0., 15., 30.], [0.1, 0.08, 0.05]),
           k_d=([0., 20.], [0.02, 0.01]), pos_limit=1.5, neg_limit=-1.5, rate=50),
    ]
    for cfg in configs:
      pid = PIDController(**cfg)
      ref = _RefPIDController(**cfg)
      for step in range(500):
        err = rng.uniform(-3.0, 3.0)
        err_rate = rng.uniform(-1.0, 1.0)
        spd = rng.uniform(0.0, 40.0)
        ff = rng.uniform(-1.0, 1.0)
        freeze = (step % 17 == 0)
        if step == 200:
          pid.pos_limit = 0.8
          ref.pos_limit = 0.8
          pid.neg_limit = -0.9
          ref.neg_limit = -0.9
        if step == 350:
          pid.reset()
          ref.reset()
        got = pid.update(err, error_rate=err_rate, speed=spd, feedforward=ff, freeze_integrator=freeze)
        exp = float(ref.update(err, error_rate=err_rate, speed=spd, feedforward=ff, freeze_integrator=freeze))
        self.assertLessEqual(abs(got - exp), 1e-13)
        self.assertLessEqual(abs(pid.p - ref.p), 1e-13)
        self.assertLessEqual(abs(pid.i - ref.i), 1e-13)
        self.assertLessEqual(abs(pid.d - ref.d), 1e-13)
        self.assertEqual(pid.f, ref.f)
        self.assertLessEqual(abs(pid.k_p - np.interp(spd, ref._k_p[0], ref._k_p[1])), 1e-13)
        self.assertLessEqual(abs(pid.k_i - np.interp(spd, ref._k_i[0], ref._k_i[1])), 1e-13)
        self.assertLessEqual(abs(pid.k_d - np.interp(spd, ref._k_d[0], ref._k_d[1])), 1e-13)

  @unittest.skipUnless(_HAS_REALTIME, "requires setproctitle/capnp environment")
  def test_ratekeeper_single_monotonic_and_resync(self):
    from openpilot.common.realtime import Ratekeeper
    times = iter([100.0, 100.009, 100.019, 100.100])
    calls = 0

    def fake_monotonic():
      nonlocal calls
      calls += 1
      return next(times)

    with patch("openpilot.common.realtime.time.monotonic", side_effect=fake_monotonic):
      rk = Ratekeeper(100, print_delay_threshold=None)
      # Tick 0: 1 call to monotonic()
      lag0 = rk.monitor_time()
      self.assertFalse(lag0)
      self.assertEqual(calls, 1)
      self.assertEqual(rk.frame, 1)
      self.assertAlmostEqual(rk.remaining, 0.01, places=9)

      # Tick 1: 1 call to monotonic()
      rk.monitor_time()
      self.assertEqual(calls, 2)
      self.assertEqual(rk.frame, 2)
      self.assertAlmostEqual(rk.remaining, 0.011, places=9)

      # Tick 2: 1 call
      rk.monitor_time()
      self.assertEqual(calls, 3)

      # Tick 3: stall > 1 frame -> resyncs _next_frame_time to now + interval
      rk.monitor_time()
      self.assertEqual(calls, 4)
      self.assertLess(rk.remaining, -0.01)
      self.assertAlmostEqual(rk._next_frame_time, 100.11, places=9)


if __name__ == "__main__":
  unittest.main()
