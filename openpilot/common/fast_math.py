"""Fast scalar math and moving-average primitives for 100 Hz real-time loops.

Uses the compiled Cython extension (`fast_math_pyx`) when available (AGNOS / Linux / macOS
after `scons`) and falls back transparently to exact pure-Python implementations on
uncompiled environments (e.g. Windows dev machines).
"""
from __future__ import annotations

from collections.abc import Sequence

_NAN = float("nan")


def _py_clip(x: float, lo: float, hi: float) -> float:
  """Scalar clamp matching np.clip(x, lo, hi), including NaN and lo > hi."""
  if x < lo:
    x = lo
  if x > hi:
    return hi
  return x


def _py_interp(x: float, xp: Sequence[float], fp: Sequence[float]) -> float:
  """Fast 1D scalar piecewise linear interpolation matching np.interp(x, xp, fp)."""
  n = len(xp)
  if n == 0:
    raise ValueError("array of sample points is empty")
  if len(fp) != n:
    raise ValueError("fp and xp are not of the same length.")

  if n == 1:
    return float(fp[0])

  if x != x:
    return x

  if x < xp[0]:
    return float(fp[0])

  if x >= xp[n - 1]:
    return float(fp[n - 1])

  if n <= 8:
    j = 0
    while j + 1 < n and xp[j + 1] <= x:
      j += 1
  else:
    lo = 0
    hi = n - 1
    while lo + 1 < hi:
      mid = (lo + hi) >> 1
      if xp[mid] <= x:
        lo = mid
      else:
        hi = mid
    j = lo

  xj = xp[j]
  yj = fp[j]
  if x == xj:
    return float(yj)

  return float(yj + (x - xj) * (fp[j + 1] - yj) / (xp[j + 1] - xj))


class _PyInterpTable:
  """Precomputed 1D piecewise-linear lookup table matching np.interp(x, xp, fp)."""
  __slots__ = ("_xp", "_fp", "_slopes", "_n", "_x0", "_xlast", "_y0", "_ylast")

  def __init__(self, xp: Sequence[float], fp: Sequence[float]):
    n = len(xp)
    if n == 0:
      raise ValueError("array of sample points is empty")
    if len(fp) != n:
      raise ValueError("fp and xp are not of the same length.")

    xp_t = tuple(float(v) for v in xp)
    fp_t = tuple(float(v) for v in fp)
    self._xp = xp_t
    self._fp = fp_t
    self._n = n
    self._x0 = xp_t[0]
    self._xlast = xp_t[n - 1]
    self._y0 = fp_t[0]
    self._ylast = fp_t[n - 1]
    self._slopes = tuple(
      (fp_t[i + 1] - fp_t[i]) / (xp_t[i + 1] - xp_t[i]) if xp_t[i + 1] != xp_t[i] else 0.0
      for i in range(n - 1)
    )

  @property
  def xp(self) -> tuple[float, ...]:
    return self._xp

  @property
  def fp(self) -> tuple[float, ...]:
    return self._fp

  def eval(self, x: float) -> float:
    n = self._n
    if n == 1:
      return self._y0
    if x != x:
      return x
    if x < self._x0:
      return self._y0
    if x >= self._xlast:
      return self._ylast

    xp = self._xp
    if n <= 8:
      j = 0
      while j + 1 < n and xp[j + 1] <= x:
        j += 1
    else:
      lo = 0
      hi = n - 1
      while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if xp[mid] <= x:
          lo = mid
        else:
          hi = mid
      j = lo

    xj = xp[j]
    if x == xj:
      return self._fp[j]
    return self._fp[j] + (x - xj) * self._slopes[j]

  __call__ = eval


class _PyMovingAverage:
  """Fixed-window O(1) circular moving average."""
  __slots__ = ("window_size", "buffer", "index", "count", "sum")

  def __init__(self, window_size: int):
    self.window_size: int = window_size
    self.buffer: list[float] = [0.0] * window_size
    self.index: int = 0
    self.count: int = 0
    self.sum: float = 0.0

  def add_value(self, new_value: float) -> None:
    idx = self.index
    buf = self.buffer
    self.sum = self.sum - buf[idx] + new_value
    buf[idx] = new_value
    idx += 1
    if idx == self.window_size:
      idx = 0
    self.index = idx
    if self.count < self.window_size:
      self.count += 1

  def get_average(self) -> float:
    if self.count == 0:
      return _NAN
    return self.sum / self.count


try:
  from openpilot.common.fast_math_pyx import (  # type: ignore[import-not-found]
    InterpTable,
    MovingAverage,
    clip,
    interp,
  )
  USING_CYTHON = True
except ImportError:
  clip = _py_clip
  interp = _py_interp
  InterpTable = _PyInterpTable  # type: ignore[misc]
  MovingAverage = _PyMovingAverage  # type: ignore[misc]
  USING_CYTHON = False


__all__ = (
  "InterpTable",
  "MovingAverage",
  "USING_CYTHON",
  "clip",
  "interp",
)
