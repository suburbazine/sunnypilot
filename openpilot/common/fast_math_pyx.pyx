# distutils: language = c++
# cython: language_level = 3
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
"""Cython-accelerated scalar math, moving average, and frequency tracking for 100 Hz loops."""

from libcpp.vector cimport vector

cdef double _NAN = float("nan")


cdef inline double _seq_get(object seq, Py_ssize_t idx, bint is_list, bint is_tuple) except? -1e308:
  if is_list:
    return <double>(<list>seq)[idx]
  if is_tuple:
    return <double>(<tuple>seq)[idx]
  return <double>seq[idx]


cpdef double clip(double x, double lo, double hi) noexcept:
  """Scalar clamp matching np.clip(x, lo, hi), including NaN and lo > hi."""
  if x < lo:
    x = lo
  if x > hi:
    return hi
  return x


cpdef double interp(double x, object xp, object fp):
  """Fast 1D scalar piecewise linear interpolation matching np.interp(x, xp, fp)."""
  cdef Py_ssize_t n = len(xp)
  if n == 0:
    raise ValueError("array of sample points is empty")
  if len(fp) != n:
    raise ValueError("fp and xp are not of the same length.")

  cdef bint xp_list = isinstance(xp, list)
  cdef bint xp_tuple = (not xp_list) and isinstance(xp, tuple)
  cdef bint fp_list = isinstance(fp, list)
  cdef bint fp_tuple = (not fp_list) and isinstance(fp, tuple)

  if n == 1:
    return _seq_get(fp, 0, fp_list, fp_tuple)

  if x != x:
    return x

  cdef double x0 = _seq_get(xp, 0, xp_list, xp_tuple)
  if x < x0:
    return _seq_get(fp, 0, fp_list, fp_tuple)

  cdef double xlast = _seq_get(xp, n - 1, xp_list, xp_tuple)
  if x >= xlast:
    return _seq_get(fp, n - 1, fp_list, fp_tuple)

  cdef Py_ssize_t j = 0
  cdef Py_ssize_t lo, hi, mid
  cdef double xj, xj1, yj, yj1

  if n <= 8:
    while j + 1 < n and _seq_get(xp, j + 1, xp_list, xp_tuple) <= x:
      j += 1
  else:
    lo = 0
    hi = n - 1
    while lo + 1 < hi:
      mid = (lo + hi) >> 1
      if _seq_get(xp, mid, xp_list, xp_tuple) <= x:
        lo = mid
      else:
        hi = mid
    j = lo

  xj = _seq_get(xp, j, xp_list, xp_tuple)
  yj = _seq_get(fp, j, fp_list, fp_tuple)
  if x == xj:
    return yj

  xj1 = _seq_get(xp, j + 1, xp_list, xp_tuple)
  yj1 = _seq_get(fp, j + 1, fp_list, fp_tuple)
  return yj + (x - xj) * (yj1 - yj) / (xj1 - xj)


cdef class InterpTable:
  """Precomputed 1D piecewise-linear lookup table matching np.interp(x, xp, fp)."""
  cdef vector[double] _xp
  cdef vector[double] _fp
  cdef vector[double] _slopes
  cdef Py_ssize_t _n
  cdef double _x0
  cdef double _xlast
  cdef double _y0
  cdef double _ylast

  def __cinit__(self, object xp, object fp):
    cdef Py_ssize_t n = len(xp)
    if n == 0:
      raise ValueError("array of sample points is empty")
    if len(fp) != n:
      raise ValueError("fp and xp are not of the same length.")

    cdef Py_ssize_t i
    cdef double dx
    self._n = n
    self._xp.resize(n)
    self._fp.resize(n)
    for i in range(n):
      self._xp[i] = <double>xp[i]
      self._fp[i] = <double>fp[i]

    self._x0 = self._xp[0]
    self._xlast = self._xp[n - 1]
    self._y0 = self._fp[0]
    self._ylast = self._fp[n - 1]

    if n > 1:
      self._slopes.resize(n - 1)
      for i in range(n - 1):
        dx = self._xp[i + 1] - self._xp[i]
        self._slopes[i] = (self._fp[i + 1] - self._fp[i]) / dx if dx != 0.0 else 0.0

  @property
  def xp(self):
    cdef Py_ssize_t i
    return tuple(self._xp[i] for i in range(self._n))

  @property
  def fp(self):
    cdef Py_ssize_t i
    return tuple(self._fp[i] for i in range(self._n))

  cpdef double eval(self, double x) noexcept:
    if self._n == 1:
      return self._y0
    if x != x:
      return x
    if x < self._x0:
      return self._y0
    if x >= self._xlast:
      return self._ylast

    cdef Py_ssize_t j = 0
    cdef Py_ssize_t lo, hi, mid
    if self._n <= 8:
      while j + 1 < self._n and self._xp[j + 1] <= x:
        j += 1
    else:
      lo = 0
      hi = self._n - 1
      while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if self._xp[mid] <= x:
          lo = mid
        else:
          hi = mid
      j = lo

    if x == self._xp[j]:
      return self._fp[j]
    return self._fp[j] + (x - self._xp[j]) * self._slopes[j]

  def __call__(self, double x):
    return self.eval(x)


cdef class MovingAverage:
  """Fixed-window O(1) circular moving average."""
  cdef public Py_ssize_t window_size
  cdef public Py_ssize_t index
  cdef public Py_ssize_t count
  cdef public double sum
  cdef vector[double] _buf

  def __cinit__(self, Py_ssize_t window_size):
    if window_size < 0:
      raise ValueError("window_size must be non-negative")
    self.window_size = window_size
    self._buf.assign(window_size, 0.0)
    self.index = 0
    self.count = 0
    self.sum = 0.0

  @property
  def buffer(self):
    cdef Py_ssize_t i
    return [self._buf[i] for i in range(self.window_size)]

  cpdef void add_value(self, double new_value) except *:
    if self.window_size == 0:
      raise IndexError("window_size is 0")
    cdef Py_ssize_t idx = self.index
    self.sum = self.sum - self._buf[idx] + new_value
    self._buf[idx] = new_value
    idx += 1
    if idx == self.window_size:
      idx = 0
    self.index = idx
    if self.count < self.window_size:
      self.count += 1

  cpdef double get_average(self) noexcept:
    if self.count == 0:
      return _NAN
    return self.sum / self.count


cdef class FrequencyTracker:
  """Cython-accelerated SubMaster message frequency tracker."""
  cdef public double min_freq
  cdef public double max_freq
  cdef public MovingAverage avg_dt
  cdef public MovingAverage recent_avg_dt
  cdef public double prev_time
  cdef bint _valid
  cdef bint _dirty

  def __cinit__(self, double service_freq, double update_freq, bint is_poll):
    cdef double freq = service_freq if service_freq < update_freq else update_freq
    if freq < 1.0:
      freq = 1.0
    cdef double min_f, max_f
    if is_poll:
      min_f = freq
      max_f = freq
    else:
      max_f = freq if freq < update_freq else update_freq
      if service_freq >= 2.0 * update_freq:
        min_f = update_freq
      elif update_freq >= 2.0 * service_freq:
        min_f = freq
      else:
        min_f = freq * 0.5 if (freq * 0.5) < freq else freq

    self.min_freq = min_f * 0.8
    self.max_freq = max_f * 1.2
    self.avg_dt = MovingAverage(<Py_ssize_t>(10.0 * freq))
    self.recent_avg_dt = MovingAverage(<Py_ssize_t>freq)
    self.prev_time = 0.0
    self._valid = False
    self._dirty = False

  cpdef void record_recv_time(self, double cur_time) except *:
    cdef double dt
    if self.prev_time > 1e-5:
      dt = cur_time - self.prev_time
      self.avg_dt.add_value(dt)
      self.recent_avg_dt.add_value(dt)
      self._dirty = True
    self.prev_time = cur_time

  @property
  def valid(self):
    cdef double avg_dt_val, avg_freq, recent_dt_val, avg_freq_recent
    cdef bint res
    if not self._dirty:
      return self._valid
    self._dirty = False
    if self.avg_dt.count == 0:
      self._valid = False
      return False
    avg_dt_val = self.avg_dt.get_average()
    if avg_dt_val == 0.0:
      raise ZeroDivisionError("float division by zero")
    avg_freq = 1.0 / avg_dt_val
    if self.min_freq <= avg_freq <= self.max_freq:
      self._valid = True
      return True
    recent_dt_val = self.recent_avg_dt.get_average()
    if recent_dt_val == 0.0:
      raise ZeroDivisionError("float division by zero")
    avg_freq_recent = 1.0 / recent_dt_val
    res = self.min_freq <= avg_freq_recent <= self.max_freq
    self._valid = res
    return res
