#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <kj/array.h>
#include <kj/exception.h>
#include <kj/io.h>

#include "openpilot/cereal/gen/cpp/log.capnp.h"
#include "common/timing.h"

namespace {

class FastAlignedBuffer {
public:
  kj::ArrayPtr<const capnp::word> align(const char *data, const size_t size) {
    const size_t words_size = (size + sizeof(capnp::word) - 1) / sizeof(capnp::word);
    if (words_size == 0) {
      return {};
    }
    if (buf_.size() < words_size) {
      const size_t alloc_words = words_size < 512 ? 512 : words_size;
      buf_ = kj::heapArray<capnp::word>(alloc_words);
    }
    std::memset(&buf_[words_size - 1], 0, sizeof(capnp::word));
    std::memcpy(buf_.begin(), data, size);
    return buf_.slice(0, words_size);
  }

private:
  kj::Array<capnp::word> buf_;
};

thread_local FastAlignedBuffer tls_aligned_buf;
// Zero-initialized once per thread; ~MallocMessageBuilder() re-zeroes used words on destruction.
thread_local capnp::word tls_tx_scratch[512] = {};

bool parse_msgtype(const char *msgtype, bool *is_sendcan) {
  if (std::strcmp(msgtype, "can") == 0) {
    *is_sendcan = false;
    return true;
  }
  if (std::strcmp(msgtype, "sendcan") == 0) {
    *is_sendcan = true;
    return true;
  }
  PyErr_Format(PyExc_ValueError, "Unsupported msgtype: %s (expected 'can' or 'sendcan')", msgtype);
  return false;
}

PyObject *py_can_list_to_can_capnp(PyObject * /*self*/, PyObject *args, PyObject *kwargs) {
  static const char *kwlist[] = {"can_msgs", "msgtype", "valid", nullptr};
  PyObject *can_msgs_obj = nullptr;
  const char *msgtype = "can";
  int valid_int = 1;

  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|sp", const_cast<char **>(kwlist),
                                   &can_msgs_obj, &msgtype, &valid_int)) {
    return nullptr;
  }

  bool is_sendcan = false;
  if (!parse_msgtype(msgtype, &is_sendcan)) {
    return nullptr;
  }

  PyObject *seq = PySequence_Fast(can_msgs_obj, "can_msgs must be a sequence");
  if (seq == nullptr) {
    return nullptr;
  }

  const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  PyObject **items = PySequence_Fast_ITEMS(seq);

  try {
    capnp::MallocMessageBuilder msg(kj::ArrayPtr<capnp::word>(tls_tx_scratch, 512));
    cereal::Event::Builder event = msg.initRoot<cereal::Event>();
    event.setLogMonoTime(nanos_since_boot());
    event.setValid(valid_int != 0);

    auto can_data = is_sendcan
                        ? event.initSendcan(static_cast<unsigned int>(n))
                        : event.initCan(static_cast<unsigned int>(n));

    for (Py_ssize_t i = 0; i < n; ++i) {
      PyObject *item = items[i];
      PyObject *addr_obj = nullptr;
      PyObject *dat_obj = nullptr;
      PyObject *src_obj = nullptr;
      PyObject *item_seq = nullptr;

      if (PyTuple_Check(item) && PyTuple_GET_SIZE(item) == 3) {
        addr_obj = PyTuple_GET_ITEM(item, 0);
        dat_obj = PyTuple_GET_ITEM(item, 1);
        src_obj = PyTuple_GET_ITEM(item, 2);
      } else {
        item_seq = PySequence_Fast(item, "CAN frame must be a 3-element sequence (address, dat, src)");
        if (item_seq == nullptr) {
          Py_DECREF(seq);
          return nullptr;
        }
        if (PySequence_Fast_GET_SIZE(item_seq) != 3) {
          Py_DECREF(item_seq);
          Py_DECREF(seq);
          PyErr_SetString(PyExc_ValueError, "CAN frame must have 3 elements (address, dat, src)");
          return nullptr;
        }
        PyObject **f_items = PySequence_Fast_ITEMS(item_seq);
        addr_obj = f_items[0];
        dat_obj = f_items[1];
        src_obj = f_items[2];
      }

      const unsigned long addr = PyLong_AsUnsignedLong(addr_obj);
      if (addr == static_cast<unsigned long>(-1) && PyErr_Occurred()) {
        Py_XDECREF(item_seq);
        Py_DECREF(seq);
        return nullptr;
      }
      if (addr > std::numeric_limits<uint32_t>::max()) {
        Py_XDECREF(item_seq);
        Py_DECREF(seq);
        PyErr_SetString(PyExc_OverflowError, "CAN address out of uint32 range");
        return nullptr;
      }

      const long src = PyLong_AsLong(src_obj);
      if (src == -1 && PyErr_Occurred()) {
        Py_XDECREF(item_seq);
        Py_DECREF(seq);
        return nullptr;
      }
      if (src < 0 || src > 255) {
        Py_XDECREF(item_seq);
        Py_DECREF(seq);
        PyErr_SetString(PyExc_OverflowError, "CAN src out of uint8 range");
        return nullptr;
      }

      auto c = can_data[static_cast<unsigned int>(i)];
      c.setAddress(static_cast<uint32_t>(addr));
      c.setSrc(static_cast<uint8_t>(src));

      if (PyBytes_CheckExact(dat_obj)) {
        const char *buf = PyBytes_AS_STRING(dat_obj);
        const Py_ssize_t len = PyBytes_GET_SIZE(dat_obj);
        c.setDat(kj::arrayPtr(reinterpret_cast<const capnp::byte *>(buf), static_cast<size_t>(len)));
      } else {
        Py_buffer view;
        if (PyObject_GetBuffer(dat_obj, &view, PyBUF_SIMPLE) < 0) {
          Py_XDECREF(item_seq);
          Py_DECREF(seq);
          return nullptr;
        }
        c.setDat(kj::arrayPtr(reinterpret_cast<const capnp::byte *>(view.buf), static_cast<size_t>(view.len)));
        PyBuffer_Release(&view);
      }

      Py_XDECREF(item_seq);
    }

    Py_DECREF(seq);
    seq = nullptr;

    const size_t msg_size = capnp::computeSerializedSizeInWords(msg) * sizeof(capnp::word);
    PyObject *out = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(msg_size));
    if (out == nullptr) {
      return nullptr;
    }

    kj::ArrayOutputStream output_stream(
        kj::ArrayPtr<capnp::byte>(reinterpret_cast<capnp::byte *>(PyBytes_AS_STRING(out)), msg_size));
    capnp::writeMessage(output_stream, msg);
    return out;
  } catch (const kj::Exception &e) {
    Py_XDECREF(seq);
    PyErr_SetString(PyExc_RuntimeError, e.getDescription().cStr());
    return nullptr;
  } catch (const std::exception &e) {
    Py_XDECREF(seq);
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

PyObject *py_can_capnp_to_list(PyObject * /*self*/, PyObject *args, PyObject *kwargs) {
  static const char *kwlist[] = {"strings", "msgtype", nullptr};
  PyObject *strings_obj = nullptr;
  const char *msgtype = "can";

  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|s", const_cast<char **>(kwlist),
                                   &strings_obj, &msgtype)) {
    return nullptr;
  }

  bool is_sendcan = false;
  if (!parse_msgtype(msgtype, &is_sendcan)) {
    return nullptr;
  }

  PyObject *seq = PySequence_Fast(strings_obj, "strings must be a sequence");
  if (seq == nullptr) {
    return nullptr;
  }

  const Py_ssize_t num_msgs = PySequence_Fast_GET_SIZE(seq);
  PyObject **items = PySequence_Fast_ITEMS(seq);

  PyObject *result = PyList_New(num_msgs);
  if (result == nullptr) {
    Py_DECREF(seq);
    return nullptr;
  }

  capnp::ReaderOptions options;
  options.traversalLimitInWords = kj::maxValue;

  try {
    for (Py_ssize_t i = 0; i < num_msgs; ++i) {
      PyObject *s_obj = items[i];
      const char *buf_ptr = nullptr;
      Py_ssize_t buf_len = 0;
      Py_buffer view;
      bool has_view = false;

      if (PyBytes_CheckExact(s_obj)) {
        buf_ptr = PyBytes_AS_STRING(s_obj);
        buf_len = PyBytes_GET_SIZE(s_obj);
      } else {
        if (PyObject_GetBuffer(s_obj, &view, PyBUF_SIMPLE) < 0) {
          Py_DECREF(result);
          Py_DECREF(seq);
          return nullptr;
        }
        buf_ptr = static_cast<const char *>(view.buf);
        buf_len = view.len;
        has_view = true;
      }

      kj::ArrayPtr<const capnp::word> words = tls_aligned_buf.align(buf_ptr, static_cast<size_t>(buf_len));
      if (has_view) {
        PyBuffer_Release(&view);
      }

      capnp::FlatArrayMessageReader reader(words, options);
      cereal::Event::Reader event = reader.getRoot<cereal::Event>();
      const uint64_t nanos = event.getLogMonoTime();
      auto frames = is_sendcan ? event.getSendcan() : event.getCan();
      const size_t num_frames = frames.size();

      PyObject *frame_list = PyList_New(static_cast<Py_ssize_t>(num_frames));
      if (frame_list == nullptr) {
        Py_DECREF(result);
        Py_DECREF(seq);
        return nullptr;
      }

      for (size_t j = 0; j < num_frames; ++j) {
        auto frame = frames[static_cast<unsigned int>(j)];
        auto dat = frame.getDat();

        PyObject *addr_obj = PyLong_FromUnsignedLong(frame.getAddress());
        PyObject *dat_obj = PyBytes_FromStringAndSize(
            reinterpret_cast<const char *>(dat.begin()), static_cast<Py_ssize_t>(dat.size()));
        PyObject *src_obj = PyLong_FromLong(static_cast<long>(frame.getSrc()));

        if (addr_obj == nullptr || dat_obj == nullptr || src_obj == nullptr) {
          Py_XDECREF(addr_obj);
          Py_XDECREF(dat_obj);
          Py_XDECREF(src_obj);
          Py_DECREF(frame_list);
          Py_DECREF(result);
          Py_DECREF(seq);
          return nullptr;
        }

        PyObject *frame_tup = PyTuple_New(3);
        if (frame_tup == nullptr) {
          Py_DECREF(addr_obj);
          Py_DECREF(dat_obj);
          Py_DECREF(src_obj);
          Py_DECREF(frame_list);
          Py_DECREF(result);
          Py_DECREF(seq);
          return nullptr;
        }
        PyTuple_SET_ITEM(frame_tup, 0, addr_obj);
        PyTuple_SET_ITEM(frame_tup, 1, dat_obj);
        PyTuple_SET_ITEM(frame_tup, 2, src_obj);
        PyList_SET_ITEM(frame_list, static_cast<Py_ssize_t>(j), frame_tup);
      }

      PyObject *nanos_obj = PyLong_FromUnsignedLongLong(nanos);
      if (nanos_obj == nullptr) {
        Py_DECREF(frame_list);
        Py_DECREF(result);
        Py_DECREF(seq);
        return nullptr;
      }

      PyObject *entry_tup = PyTuple_New(2);
      if (entry_tup == nullptr) {
        Py_DECREF(nanos_obj);
        Py_DECREF(frame_list);
        Py_DECREF(result);
        Py_DECREF(seq);
        return nullptr;
      }
      PyTuple_SET_ITEM(entry_tup, 0, nanos_obj);
      PyTuple_SET_ITEM(entry_tup, 1, frame_list);
      PyList_SET_ITEM(result, i, entry_tup);
    }
  } catch (const kj::Exception &e) {
    Py_DECREF(result);
    Py_DECREF(seq);
    PyErr_SetString(PyExc_RuntimeError, e.getDescription().cStr());
    return nullptr;
  } catch (const std::exception &e) {
    Py_DECREF(result);
    Py_DECREF(seq);
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }

  Py_DECREF(seq);
  return result;
}

PyMethodDef module_methods[] = {
    {"can_list_to_can_capnp",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(py_can_list_to_can_capnp)),
     METH_VARARGS | METH_KEYWORDS,
     "Convert sequence of CAN frames [(address, dat, src), ...] to serialized Cap'n Proto Event bytes."},
    {"can_capnp_to_list",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(py_can_capnp_to_list)),
     METH_VARARGS | METH_KEYWORDS,
     "Convert sequence of serialized Cap'n Proto Event bytes to [(logMonoTime, [(address, dat, src), ...]), ...]."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "_can_capnp_c",
    "Fast C++ Cap'n Proto CAN marshaling helpers for pandad/card",
    -1,
    module_methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__can_capnp_c(void) {
  return PyModule_Create(&module_def);
}
