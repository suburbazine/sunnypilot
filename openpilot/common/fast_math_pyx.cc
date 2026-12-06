#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>

#include <cmath>
#include <limits>
#include <vector>

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

inline bool to_double(PyObject *obj, double *out) {
  if (PyFloat_CheckExact(obj)) {
    *out = PyFloat_AS_DOUBLE(obj);
    return true;
  }
  if (PyLong_CheckExact(obj)) {
    double v = PyLong_AsDouble(obj);
    if (v == -1.0 && PyErr_Occurred()) return false;
    *out = v;
    return true;
  }
  double v = PyFloat_AsDouble(obj);
  if (v == -1.0 && PyErr_Occurred()) return false;
  *out = v;
  return true;
}

inline bool seq_get_double(PyObject *seq, Py_ssize_t idx, bool is_list, bool is_tuple, double *out) {
  if (is_list) {
    return to_double(PyList_GET_ITEM(seq, idx), out);
  }
  if (is_tuple) {
    return to_double(PyTuple_GET_ITEM(seq, idx), out);
  }
  PyObject *item = PySequence_GetItem(seq, idx);
  if (!item) return false;
  bool ok = to_double(item, out);
  Py_DECREF(item);
  return ok;
}

// ---------- clip(x, lo, hi) ----------

static PyObject *py_clip(PyObject * /*self*/, PyObject *const *args, Py_ssize_t nargs) {
  if (nargs != 3) {
    PyErr_Format(PyExc_TypeError, "clip() takes exactly 3 arguments (%zd given)", nargs);
    return nullptr;
  }
  double x, lo, hi;
  if (!to_double(args[0], &x) || !to_double(args[1], &lo) || !to_double(args[2], &hi)) {
    return nullptr;
  }
  if (x < lo) x = lo;
  if (x > hi) return PyFloat_FromDouble(hi);
  return PyFloat_FromDouble(x);
}

// ---------- interp(x, xp, fp) ----------

static PyObject *py_interp(PyObject * /*self*/, PyObject *const *args, Py_ssize_t nargs) {
  if (nargs != 3) {
    PyErr_Format(PyExc_TypeError, "interp() takes exactly 3 arguments (%zd given)", nargs);
    return nullptr;
  }
  double x;
  if (!to_double(args[0], &x)) return nullptr;

  PyObject *xp = args[1];
  PyObject *fp = args[2];
  const bool xp_list = PyList_CheckExact(xp);
  const bool xp_tuple = !xp_list && PyTuple_CheckExact(xp);
  const bool fp_list = PyList_CheckExact(fp);
  const bool fp_tuple = !fp_list && PyTuple_CheckExact(fp);

  const Py_ssize_t n = xp_list ? PyList_GET_SIZE(xp) : (xp_tuple ? PyTuple_GET_SIZE(xp) : PyObject_Length(xp));
  if (n < 0) return nullptr;
  if (n == 0) {
    PyErr_SetString(PyExc_ValueError, "array of sample points is empty");
    return nullptr;
  }
  const Py_ssize_t nfp = fp_list ? PyList_GET_SIZE(fp) : (fp_tuple ? PyTuple_GET_SIZE(fp) : PyObject_Length(fp));
  if (nfp < 0) return nullptr;
  if (nfp != n) {
    PyErr_SetString(PyExc_ValueError, "fp and xp are not of the same length.");
    return nullptr;
  }

  if (n == 1) {
    double y0;
    if (!seq_get_double(fp, 0, fp_list, fp_tuple, &y0)) return nullptr;
    return PyFloat_FromDouble(y0);
  }

  if (x != x) {
    return PyFloat_FromDouble(x);
  }

  double x0;
  if (!seq_get_double(xp, 0, xp_list, xp_tuple, &x0)) return nullptr;
  if (x < x0) {
    double y0;
    if (!seq_get_double(fp, 0, fp_list, fp_tuple, &y0)) return nullptr;
    return PyFloat_FromDouble(y0);
  }

  double xlast;
  if (!seq_get_double(xp, n - 1, xp_list, xp_tuple, &xlast)) return nullptr;
  if (x >= xlast) {
    double ylast;
    if (!seq_get_double(fp, n - 1, fp_list, fp_tuple, &ylast)) return nullptr;
    return PyFloat_FromDouble(ylast);
  }

  Py_ssize_t j = 0;
  if (n <= 8) {
    while (j + 1 < n) {
      double xnext;
      if (!seq_get_double(xp, j + 1, xp_list, xp_tuple, &xnext)) return nullptr;
      if (xnext > x) break;
      j += 1;
    }
  } else {
    Py_ssize_t lo = 0;
    Py_ssize_t hi = n - 1;
    while (lo + 1 < hi) {
      Py_ssize_t mid = (lo + hi) >> 1;
      double xmid;
      if (!seq_get_double(xp, mid, xp_list, xp_tuple, &xmid)) return nullptr;
      if (xmid <= x) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    j = lo;
  }

  double xj, yj;
  if (!seq_get_double(xp, j, xp_list, xp_tuple, &xj)) return nullptr;
  if (!seq_get_double(fp, j, fp_list, fp_tuple, &yj)) return nullptr;
  if (x == xj) {
    return PyFloat_FromDouble(yj);
  }

  double xj1, yj1;
  if (!seq_get_double(xp, j + 1, xp_list, xp_tuple, &xj1)) return nullptr;
  if (!seq_get_double(fp, j + 1, fp_list, fp_tuple, &yj1)) return nullptr;
  return PyFloat_FromDouble(yj + (x - xj) * (yj1 - yj) / (xj1 - xj));
}

// ---------- InterpTable ----------

struct InterpTableObject {
  PyObject_HEAD
  vectorcallfunc vectorcall;
  std::vector<double> *xp;
  std::vector<double> *fp;
  std::vector<double> *slopes;
  Py_ssize_t n;
  double x0;
  double xlast;
  double y0;
  double ylast;
};

static inline double interp_table_eval_c(const InterpTableObject *self, double x) {
  const Py_ssize_t n = self->n;
  if (n == 0 || self->xp == nullptr) return kNaN;
  if (n == 1) return self->y0;
  if (x != x) return x;
  if (x < self->x0) return self->y0;
  if (x >= self->xlast) return self->ylast;

  const double *xp = self->xp->data();
  Py_ssize_t j = 0;
  if (n <= 8) {
    while (j + 1 < n && xp[j + 1] <= x) {
      j += 1;
    }
  } else {
    Py_ssize_t lo = 0;
    Py_ssize_t hi = n - 1;
    while (lo + 1 < hi) {
      Py_ssize_t mid = (lo + hi) >> 1;
      if (xp[mid] <= x) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    j = lo;
  }

  const double *fp = self->fp->data();
  if (x == xp[j]) return fp[j];
  return fp[j] + (x - xp[j]) * (*self->slopes)[j];
}

static PyObject *InterpTable_vectorcall(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames) {
  if (kwnames != nullptr && PyTuple_GET_SIZE(kwnames) > 0) {
    PyErr_SetString(PyExc_TypeError, "InterpTable.__call__() takes no keyword arguments");
    return nullptr;
  }
  Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  if (nargs != 1) {
    PyErr_Format(PyExc_TypeError, "InterpTable.__call__() takes exactly 1 argument (%zd given)", nargs);
    return nullptr;
  }
  double x;
  if (!to_double(args[0], &x)) return nullptr;
  return PyFloat_FromDouble(interp_table_eval_c(reinterpret_cast<InterpTableObject *>(callable), x));
}

static PyObject *InterpTable_new(PyTypeObject *type, PyObject * /*args*/, PyObject * /*kwds*/) {
  auto *self = reinterpret_cast<InterpTableObject *>(type->tp_alloc(type, 0));
  if (self) {
    self->vectorcall = InterpTable_vectorcall;
    self->xp = nullptr;
    self->fp = nullptr;
    self->slopes = nullptr;
    self->n = 0;
    self->x0 = self->xlast = self->y0 = self->ylast = 0.0;
  }
  return reinterpret_cast<PyObject *>(self);
}

static void InterpTable_dealloc(InterpTableObject *self) {
  delete self->xp;
  delete self->fp;
  delete self->slopes;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject *>(self));
}

static int InterpTable_init(InterpTableObject *self, PyObject *args, PyObject *kwds) {
  static char *kwlist[] = {const_cast<char *>("xp"), const_cast<char *>("fp"), nullptr};
  PyObject *xp_obj = nullptr;
  PyObject *fp_obj = nullptr;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO", kwlist, &xp_obj, &fp_obj)) {
    return -1;
  }

  const bool xp_list = PyList_CheckExact(xp_obj);
  const bool xp_tuple = !xp_list && PyTuple_CheckExact(xp_obj);
  const bool fp_list = PyList_CheckExact(fp_obj);
  const bool fp_tuple = !fp_list && PyTuple_CheckExact(fp_obj);

  const Py_ssize_t n = xp_list ? PyList_GET_SIZE(xp_obj) : (xp_tuple ? PyTuple_GET_SIZE(xp_obj) : PyObject_Length(xp_obj));
  if (n < 0) return -1;
  if (n == 0) {
    PyErr_SetString(PyExc_ValueError, "array of sample points is empty");
    return -1;
  }
  const Py_ssize_t nfp = fp_list ? PyList_GET_SIZE(fp_obj) : (fp_tuple ? PyTuple_GET_SIZE(fp_obj) : PyObject_Length(fp_obj));
  if (nfp < 0) return -1;
  if (nfp != n) {
    PyErr_SetString(PyExc_ValueError, "fp and xp are not of the same length.");
    return -1;
  }

  auto *xp = new std::vector<double>(n);
  auto *fp = new std::vector<double>(n);
  for (Py_ssize_t i = 0; i < n; ++i) {
    if (!seq_get_double(xp_obj, i, xp_list, xp_tuple, &(*xp)[i]) ||
        !seq_get_double(fp_obj, i, fp_list, fp_tuple, &(*fp)[i])) {
      delete xp;
      delete fp;
      return -1;
    }
  }

  auto *slopes = new std::vector<double>();
  if (n > 1) {
    slopes->resize(n - 1);
    for (Py_ssize_t i = 0; i < n - 1; ++i) {
      double dx = (*xp)[i + 1] - (*xp)[i];
      (*slopes)[i] = (dx != 0.0) ? ((*fp)[i + 1] - (*fp)[i]) / dx : 0.0;
    }
  }

  delete self->xp;
  delete self->fp;
  delete self->slopes;
  self->xp = xp;
  self->fp = fp;
  self->slopes = slopes;
  self->n = n;
  self->x0 = (*xp)[0];
  self->xlast = (*xp)[n - 1];
  self->y0 = (*fp)[0];
  self->ylast = (*fp)[n - 1];
  return 0;
}

static PyObject *InterpTable_eval(InterpTableObject *self, PyObject *arg) {
  double x;
  if (!to_double(arg, &x)) return nullptr;
  return PyFloat_FromDouble(interp_table_eval_c(self, x));
}

static PyObject *InterpTable_get_xp(InterpTableObject *self, void * /*closure*/) {
  PyObject *t = PyTuple_New(self->n);
  if (!t) return nullptr;
  for (Py_ssize_t i = 0; i < self->n; ++i) {
    PyObject *v = PyFloat_FromDouble((*self->xp)[i]);
    if (!v) {
      Py_DECREF(t);
      return nullptr;
    }
    PyTuple_SET_ITEM(t, i, v);
  }
  return t;
}

static PyObject *InterpTable_get_fp(InterpTableObject *self, void * /*closure*/) {
  PyObject *t = PyTuple_New(self->n);
  if (!t) return nullptr;
  for (Py_ssize_t i = 0; i < self->n; ++i) {
    PyObject *v = PyFloat_FromDouble((*self->fp)[i]);
    if (!v) {
      Py_DECREF(t);
      return nullptr;
    }
    PyTuple_SET_ITEM(t, i, v);
  }
  return t;
}

static PyMethodDef InterpTable_methods[] = {
  {"eval", reinterpret_cast<PyCFunction>(InterpTable_eval), METH_O, "Evaluate table at x."},
  {nullptr, nullptr, 0, nullptr},
};

static PyGetSetDef InterpTable_getset[] = {
  {"xp", reinterpret_cast<getter>(InterpTable_get_xp), nullptr, nullptr, nullptr},
  {"fp", reinterpret_cast<getter>(InterpTable_get_fp), nullptr, nullptr, nullptr},
  {nullptr, nullptr, nullptr, nullptr, nullptr},
};

static PyTypeObject InterpTableType = {
  PyVarObject_HEAD_INIT(nullptr, 0)
  "openpilot.common.fast_math_pyx.InterpTable",  // tp_name
  sizeof(InterpTableObject),                     // tp_basicsize
  0,                                             // tp_itemsize
  reinterpret_cast<destructor>(InterpTable_dealloc),  // tp_dealloc
  offsetof(InterpTableObject, vectorcall),       // tp_vectorcall_offset
  nullptr,                                       // tp_getattr
  nullptr,                                       // tp_setattr
  nullptr,                                       // tp_as_async
  nullptr,                                       // tp_repr
  nullptr,                                       // tp_as_number
  nullptr,                                       // tp_as_sequence
  nullptr,                                       // tp_as_mapping
  nullptr,                                       // tp_hash
  PyVectorcall_Call,                             // tp_call
  nullptr,                                       // tp_str
  nullptr,                                       // tp_getattro
  nullptr,                                       // tp_setattro
  nullptr,                                       // tp_as_buffer
  Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL,  // tp_flags
  "Precomputed 1D piecewise-linear lookup table matching np.interp(x, xp, fp).",  // tp_doc
  nullptr,                                       // tp_traverse
  nullptr,                                       // tp_clear
  nullptr,                                       // tp_richcompare
  0,                                             // tp_weaklistoffset
  nullptr,                                       // tp_iter
  nullptr,                                       // tp_iternext
  InterpTable_methods,                           // tp_methods
  nullptr,                                       // tp_members
  InterpTable_getset,                            // tp_getset
  nullptr,                                       // tp_base
  nullptr,                                       // tp_dict
  nullptr,                                       // tp_descr_get
  nullptr,                                       // tp_descr_set
  0,                                             // tp_dictoffset
  reinterpret_cast<initproc>(InterpTable_init),  // tp_init
  nullptr,                                       // tp_alloc
  InterpTable_new,                               // tp_new
};

// ---------- MovingAverage ----------

struct MovingAverageObject {
  PyObject_HEAD
  Py_ssize_t window_size;
  Py_ssize_t index;
  Py_ssize_t count;
  double sum;
  std::vector<double> *buf;
};

static inline bool moving_average_add_c(MovingAverageObject *self, double new_value) {
  if (self->window_size == 0 || self->buf == nullptr) {
    PyErr_SetString(PyExc_IndexError, "window_size is 0");
    return false;
  }
  Py_ssize_t idx = self->index;
  double *data = self->buf->data();
  self->sum = self->sum - data[idx] + new_value;
  data[idx] = new_value;
  idx += 1;
  if (idx == self->window_size) idx = 0;
  self->index = idx;
  if (self->count < self->window_size) self->count += 1;
  return true;
}

static inline double moving_average_get_c(const MovingAverageObject *self) {
  if (self->count == 0) return kNaN;
  return self->sum / static_cast<double>(self->count);
}

static PyObject *MovingAverage_new(PyTypeObject *type, PyObject * /*args*/, PyObject * /*kwds*/) {
  auto *self = reinterpret_cast<MovingAverageObject *>(type->tp_alloc(type, 0));
  if (self) {
    self->window_size = 0;
    self->index = 0;
    self->count = 0;
    self->sum = 0.0;
    self->buf = nullptr;
  }
  return reinterpret_cast<PyObject *>(self);
}

static void MovingAverage_dealloc(MovingAverageObject *self) {
  delete self->buf;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject *>(self));
}

static int MovingAverage_init(MovingAverageObject *self, PyObject *args, PyObject *kwds) {
  static char *kwlist[] = {const_cast<char *>("window_size"), nullptr};
  Py_ssize_t window_size = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "n", kwlist, &window_size)) {
    return -1;
  }
  if (window_size < 0) {
    PyErr_SetString(PyExc_ValueError, "window_size must be non-negative");
    return -1;
  }
  delete self->buf;
  self->buf = new std::vector<double>(window_size, 0.0);
  self->window_size = window_size;
  self->index = 0;
  self->count = 0;
  self->sum = 0.0;
  return 0;
}

static PyObject *MovingAverage_add_value(MovingAverageObject *self, PyObject *arg) {
  double v;
  if (!to_double(arg, &v)) return nullptr;
  if (!moving_average_add_c(self, v)) return nullptr;
  Py_RETURN_NONE;
}

static PyObject *MovingAverage_get_average(MovingAverageObject *self, PyObject * /*unused*/) {
  return PyFloat_FromDouble(moving_average_get_c(self));
}

static PyObject *MovingAverage_get_buffer(MovingAverageObject *self, void * /*closure*/) {
  if (self->buf == nullptr) {
    return PyList_New(0);
  }
  PyObject *lst = PyList_New(self->window_size);
  if (!lst) return nullptr;
  const double *data = self->buf->data();
  for (Py_ssize_t i = 0; i < self->window_size; ++i) {
    PyObject *v = PyFloat_FromDouble(data[i]);
    if (!v) {
      Py_DECREF(lst);
      return nullptr;
    }
    PyList_SET_ITEM(lst, i, v);
  }
  return lst;
}

static PyMemberDef MovingAverage_members[] = {
  {"window_size", T_PYSSIZET, offsetof(MovingAverageObject, window_size), 0, nullptr},
  {"index", T_PYSSIZET, offsetof(MovingAverageObject, index), 0, nullptr},
  {"count", T_PYSSIZET, offsetof(MovingAverageObject, count), 0, nullptr},
  {"sum", T_DOUBLE, offsetof(MovingAverageObject, sum), 0, nullptr},
  {nullptr, 0, 0, 0, nullptr},
};

static PyMethodDef MovingAverage_methods[] = {
  {"add_value", reinterpret_cast<PyCFunction>(MovingAverage_add_value), METH_O, "Add a sample to the moving average."},
  {"get_average", reinterpret_cast<PyCFunction>(MovingAverage_get_average), METH_NOARGS, "Return the current average."},
  {nullptr, nullptr, 0, nullptr},
};

static PyGetSetDef MovingAverage_getset[] = {
  {"buffer", reinterpret_cast<getter>(MovingAverage_get_buffer), nullptr, nullptr, nullptr},
  {nullptr, nullptr, nullptr, nullptr, nullptr},
};

static PyTypeObject MovingAverageType = {
  PyVarObject_HEAD_INIT(nullptr, 0)
  "openpilot.common.fast_math_pyx.MovingAverage",  // tp_name
  sizeof(MovingAverageObject),                     // tp_basicsize
  0,                                               // tp_itemsize
  reinterpret_cast<destructor>(MovingAverage_dealloc),  // tp_dealloc
  0,                                               // tp_vectorcall_offset
  nullptr,                                         // tp_getattr
  nullptr,                                         // tp_setattr
  nullptr,                                         // tp_as_async
  nullptr,                                         // tp_repr
  nullptr,                                         // tp_as_number
  nullptr,                                         // tp_as_sequence
  nullptr,                                         // tp_as_mapping
  nullptr,                                         // tp_hash
  nullptr,                                         // tp_call
  nullptr,                                         // tp_str
  nullptr,                                         // tp_getattro
  nullptr,                                         // tp_setattro
  nullptr,                                         // tp_as_buffer
  Py_TPFLAGS_DEFAULT,                              // tp_flags
  "Fixed-window O(1) circular moving average.",    // tp_doc
  nullptr,                                         // tp_traverse
  nullptr,                                         // tp_clear
  nullptr,                                         // tp_richcompare
  0,                                               // tp_weaklistoffset
  nullptr,                                         // tp_iter
  nullptr,                                         // tp_iternext
  MovingAverage_methods,                           // tp_methods
  MovingAverage_members,                           // tp_members
  MovingAverage_getset,                            // tp_getset
  nullptr,                                         // tp_base
  nullptr,                                         // tp_dict
  nullptr,                                         // tp_descr_get
  nullptr,                                         // tp_descr_set
  0,                                               // tp_dictoffset
  reinterpret_cast<initproc>(MovingAverage_init),  // tp_init
  nullptr,                                         // tp_alloc
  MovingAverage_new,                               // tp_new
};

static MovingAverageObject *make_moving_average(Py_ssize_t window_size) {
  auto *obj = reinterpret_cast<MovingAverageObject *>(MovingAverageType.tp_alloc(&MovingAverageType, 0));
  if (!obj) return nullptr;
  obj->window_size = window_size;
  obj->index = 0;
  obj->count = 0;
  obj->sum = 0.0;
  obj->buf = new std::vector<double>(window_size, 0.0);
  return obj;
}

// ---------- FrequencyTracker ----------

struct FrequencyTrackerObject {
  PyObject_HEAD
  double min_freq;
  double max_freq;
  MovingAverageObject *avg_dt;
  MovingAverageObject *recent_avg_dt;
  double prev_time;
  bool valid_cache;
  bool dirty;
};

static PyObject *FrequencyTracker_new(PyTypeObject *type, PyObject * /*args*/, PyObject * /*kwds*/) {
  auto *self = reinterpret_cast<FrequencyTrackerObject *>(type->tp_alloc(type, 0));
  if (self) {
    self->min_freq = 0.0;
    self->max_freq = 0.0;
    self->avg_dt = nullptr;
    self->recent_avg_dt = nullptr;
    self->prev_time = 0.0;
    self->valid_cache = false;
    self->dirty = false;
  }
  return reinterpret_cast<PyObject *>(self);
}

static void FrequencyTracker_dealloc(FrequencyTrackerObject *self) {
  Py_XDECREF(self->avg_dt);
  Py_XDECREF(self->recent_avg_dt);
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject *>(self));
}

static int FrequencyTracker_init(FrequencyTrackerObject *self, PyObject *args, PyObject *kwds) {
  static char *kwlist[] = {
    const_cast<char *>("service_freq"),
    const_cast<char *>("update_freq"),
    const_cast<char *>("is_poll"),
    nullptr,
  };
  double service_freq = 0.0;
  double update_freq = 0.0;
  int is_poll = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "ddp", kwlist, &service_freq, &update_freq, &is_poll)) {
    return -1;
  }

  double freq = (service_freq < update_freq) ? service_freq : update_freq;
  if (freq < 1.0) freq = 1.0;

  double min_f, max_f;
  if (is_poll) {
    min_f = freq;
    max_f = freq;
  } else {
    max_f = (freq < update_freq) ? freq : update_freq;
    if (service_freq >= 2.0 * update_freq) {
      min_f = update_freq;
    } else if (update_freq >= 2.0 * service_freq) {
      min_f = freq;
    } else {
      min_f = (freq * 0.5 < freq) ? (freq * 0.5) : freq;
    }
  }

  MovingAverageObject *avg = make_moving_average(static_cast<Py_ssize_t>(10.0 * freq));
  if (!avg) return -1;
  MovingAverageObject *recent = make_moving_average(static_cast<Py_ssize_t>(freq));
  if (!recent) {
    Py_DECREF(avg);
    return -1;
  }

  Py_XDECREF(self->avg_dt);
  Py_XDECREF(self->recent_avg_dt);
  self->min_freq = min_f * 0.8;
  self->max_freq = max_f * 1.2;
  self->avg_dt = avg;
  self->recent_avg_dt = recent;
  self->prev_time = 0.0;
  self->valid_cache = false;
  self->dirty = false;
  return 0;
}

static PyObject *FrequencyTracker_record_recv_time(FrequencyTrackerObject *self, PyObject *arg) {
  double cur_time;
  if (!to_double(arg, &cur_time)) return nullptr;
  if (self->prev_time > 1e-5) {
    double dt = cur_time - self->prev_time;
    if (!moving_average_add_c(self->avg_dt, dt)) return nullptr;
    if (!moving_average_add_c(self->recent_avg_dt, dt)) return nullptr;
    self->dirty = true;
  }
  self->prev_time = cur_time;
  Py_RETURN_NONE;
}

static PyObject *FrequencyTracker_get_valid(FrequencyTrackerObject *self, void * /*closure*/) {
  if (!self->dirty) {
    return PyBool_FromLong(self->valid_cache);
  }
  self->dirty = false;
  if (self->avg_dt->count == 0) {
    self->valid_cache = false;
    Py_RETURN_FALSE;
  }
  double avg_dt_val = moving_average_get_c(self->avg_dt);
  if (avg_dt_val == 0.0) {
    PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
    return nullptr;
  }
  double avg_freq = 1.0 / avg_dt_val;
  if (self->min_freq <= avg_freq && avg_freq <= self->max_freq) {
    self->valid_cache = true;
    Py_RETURN_TRUE;
  }
  double recent_dt_val = moving_average_get_c(self->recent_avg_dt);
  if (recent_dt_val == 0.0) {
    PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
    return nullptr;
  }
  double avg_freq_recent = 1.0 / recent_dt_val;
  bool res = (self->min_freq <= avg_freq_recent && avg_freq_recent <= self->max_freq);
  self->valid_cache = res;
  return PyBool_FromLong(res);
}

static PyMemberDef FrequencyTracker_members[] = {
  {"min_freq", T_DOUBLE, offsetof(FrequencyTrackerObject, min_freq), 0, nullptr},
  {"max_freq", T_DOUBLE, offsetof(FrequencyTrackerObject, max_freq), 0, nullptr},
  {"avg_dt", T_OBJECT_EX, offsetof(FrequencyTrackerObject, avg_dt), READONLY, nullptr},
  {"recent_avg_dt", T_OBJECT_EX, offsetof(FrequencyTrackerObject, recent_avg_dt), READONLY, nullptr},
  {"prev_time", T_DOUBLE, offsetof(FrequencyTrackerObject, prev_time), 0, nullptr},
  {nullptr, 0, 0, 0, nullptr},
};

static PyMethodDef FrequencyTracker_methods[] = {
  {"record_recv_time", reinterpret_cast<PyCFunction>(FrequencyTracker_record_recv_time), METH_O, "Record message receive timestamp."},
  {nullptr, nullptr, 0, nullptr},
};

static PyGetSetDef FrequencyTracker_getset[] = {
  {"valid", reinterpret_cast<getter>(FrequencyTracker_get_valid), nullptr, nullptr, nullptr},
  {nullptr, nullptr, nullptr, nullptr, nullptr},
};

static PyTypeObject FrequencyTrackerType = {
  PyVarObject_HEAD_INIT(nullptr, 0)
  "openpilot.common.fast_math_pyx.FrequencyTracker",  // tp_name
  sizeof(FrequencyTrackerObject),                     // tp_basicsize
  0,                                                  // tp_itemsize
  reinterpret_cast<destructor>(FrequencyTracker_dealloc),  // tp_dealloc
  0,                                                  // tp_vectorcall_offset
  nullptr,                                            // tp_getattr
  nullptr,                                            // tp_setattr
  nullptr,                                            // tp_as_async
  nullptr,                                            // tp_repr
  nullptr,                                            // tp_as_number
  nullptr,                                            // tp_as_sequence
  nullptr,                                            // tp_as_mapping
  nullptr,                                            // tp_hash
  nullptr,                                            // tp_call
  nullptr,                                            // tp_str
  nullptr,                                            // tp_getattro
  nullptr,                                            // tp_setattro
  nullptr,                                            // tp_as_buffer
  Py_TPFLAGS_DEFAULT,                                 // tp_flags
  "Native C++ SubMaster message frequency tracker.",  // tp_doc
  nullptr,                                            // tp_traverse
  nullptr,                                            // tp_clear
  nullptr,                                            // tp_richcompare
  0,                                                  // tp_weaklistoffset
  nullptr,                                            // tp_iter
  nullptr,                                            // tp_iternext
  FrequencyTracker_methods,                           // tp_methods
  FrequencyTracker_members,                           // tp_members
  FrequencyTracker_getset,                            // tp_getset
  nullptr,                                            // tp_base
  nullptr,                                            // tp_dict
  nullptr,                                            // tp_descr_get
  nullptr,                                            // tp_descr_set
  0,                                                  // tp_dictoffset
  reinterpret_cast<initproc>(FrequencyTracker_init),  // tp_init
  nullptr,                                            // tp_alloc
  FrequencyTracker_new,                               // tp_new
};

static PyMethodDef module_methods[] = {
  {"clip", reinterpret_cast<PyCFunction>(py_clip), METH_FASTCALL, "Scalar clamp matching np.clip(x, lo, hi)."},
  {"interp", reinterpret_cast<PyCFunction>(py_interp), METH_FASTCALL, "Fast 1D scalar piecewise linear interpolation."},
  {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef fast_math_pyx_module = {
  PyModuleDef_HEAD_INIT,
  "fast_math_pyx",
  "Native C++-accelerated scalar math, moving average, and frequency tracking for 100 Hz loops.",
  -1,
  module_methods,
};

}  // namespace

PyMODINIT_FUNC PyInit_fast_math_pyx(void) {
  if (PyType_Ready(&InterpTableType) < 0) return nullptr;
  if (PyType_Ready(&MovingAverageType) < 0) return nullptr;
  if (PyType_Ready(&FrequencyTrackerType) < 0) return nullptr;

  PyObject *m = PyModule_Create(&fast_math_pyx_module);
  if (!m) return nullptr;

  Py_INCREF(&InterpTableType);
  if (PyModule_AddObject(m, "InterpTable", reinterpret_cast<PyObject *>(&InterpTableType)) < 0) {
    Py_DECREF(&InterpTableType);
    Py_DECREF(m);
    return nullptr;
  }

  Py_INCREF(&MovingAverageType);
  if (PyModule_AddObject(m, "MovingAverage", reinterpret_cast<PyObject *>(&MovingAverageType)) < 0) {
    Py_DECREF(&MovingAverageType);
    Py_DECREF(m);
    return nullptr;
  }

  Py_INCREF(&FrequencyTrackerType);
  if (PyModule_AddObject(m, "FrequencyTracker", reinterpret_cast<PyObject *>(&FrequencyTrackerType)) < 0) {
    Py_DECREF(&FrequencyTrackerType);
    Py_DECREF(m);
    return nullptr;
  }

  return m;
}
