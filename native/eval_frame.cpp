#include <cassert>

#define PY_SSIZE_T_CLEAN
#include <Python.h>

namespace {

PyObject* _enter_frame_str = nullptr;
PyObject* _exit_frame_str = nullptr;

bool _is_hook_installed = false;
_PyFrameEvalFunction _prev_hook = nullptr; 
thread_local bool _tracing_enabled = false;
thread_local PyObject* _tracer = nullptr; // simple_trace.tracer.Tracer

}

extern "C" PyObject* eval_frame(PyThreadState* tstate,
    _PyInterpreterFrame* frame,
    int throw_flag) {

    // Call tracer.enter_frame
    if (_tracing_enabled) {
      _tracing_enabled = false;
      assert(_tracer != nullptr);

      auto* code = PyUnstable_InterpreterFrame_GetCode(frame);
      if (code == nullptr) {
        return nullptr;
      }
      auto enter_frame_result = PyObject_CallMethod(_tracer, "enter_frame", "O", code);
      Py_DECREF(code);
      if (enter_frame_result == nullptr) {
        return nullptr;
      }

      Py_DECREF(enter_frame_result);
      _tracing_enabled = true;
    }
    
    // Run the underlying interpreter.
    auto interp = _prev_hook ? _prev_hook : _PyEval_EvalFrameDefault;
    auto result = interp(tstate, frame, throw_flag);
    if (result == nullptr) {
      return nullptr;
    }

    // Call tracer.exit_frame
    if (_tracing_enabled) {
      _tracing_enabled = false;

      assert(_tracer != nullptr);
      auto exit_frame_result = PyObject_CallMethod(_tracer, "exit_frame", nullptr);
      if (exit_frame_result == nullptr) {
        Py_DECREF(result);
        return nullptr;
      }

      Py_DECREF(exit_frame_result);
      _tracing_enabled = true;
    }

    return result;
}

namespace {

PyObject* is_available(PyObject*, PyObject*) {
  Py_RETURN_TRUE;
}

PyObject* python_abi_tag(PyObject*, PyObject*) {
  return PyUnicode_FromFormat("%d.%d.%d", PY_MAJOR_VERSION, PY_MINOR_VERSION, PY_MICRO_VERSION);
}

PyObject* install_eval_frame(PyObject*, PyObject* args, PyObject* kwargs) {
  static const char* kwlist[] = {"tracer", nullptr};
  PyObject* tracer = Py_None;

  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwargs,
          "|O:install_eval_frame",
          const_cast<char**>(kwlist),
          &tracer)) {
    return nullptr;
  }

  if (_is_hook_installed) {
    PyErr_SetString(
      PyExc_RuntimeError,
      "Eval frame hook is already installed.");
    return nullptr;
  }

  auto tstate = PyThreadState_GET();
  auto active_hook = _PyInterpreterState_GetEvalFrameFunc(tstate->interp);
  if (active_hook == eval_frame) {
    PyErr_SetString(
      PyExc_RuntimeError,
      "simple_trace eval_frame hook is already the active hook.");
    return nullptr;
  }

  _prev_hook = active_hook;
  _PyInterpreterState_SetEvalFrameFunc(tstate->interp, eval_frame);
  _is_hook_installed = true;
  _tracing_enabled = true;
  Py_INCREF(tracer);
  _tracer = tracer;
  Py_RETURN_NONE;
}

PyObject* remove_eval_frame(PyObject*, PyObject*) {
  if (!_is_hook_installed) {
    PyErr_SetString(
      PyExc_RuntimeError,
      "Eval frame hook is not installed.");
    return nullptr;
  }

  if (_tracer == nullptr) {
    PyErr_SetString(
      PyExc_RuntimeError,
      "Eval frame hook is not active on this thread.");
    return nullptr;
  }

  auto tstate = PyThreadState_GET();
  if (_PyInterpreterState_GetEvalFrameFunc(tstate->interp) != eval_frame) {
    PyErr_SetString(
      PyExc_RuntimeError,
      "Eval frame hook is not the active hook.");
    return nullptr;
  }

  _PyInterpreterState_SetEvalFrameFunc(tstate->interp, _prev_hook);
  _is_hook_installed = false;
  _tracing_enabled = false;
  Py_DECREF(_tracer);
  _tracer = nullptr;
  _prev_hook = nullptr;
  Py_RETURN_NONE;
}

PyMethodDef kMethods[] = {
    {"is_available", reinterpret_cast<PyCFunction>(is_available), METH_NOARGS, PyDoc_STR("Return whether the native extension is available.")},
    {"python_abi_tag", reinterpret_cast<PyCFunction>(python_abi_tag), METH_NOARGS, PyDoc_STR("Return the CPython version used to build this extension.")},
    {"install_eval_frame", reinterpret_cast<PyCFunction>(install_eval_frame), METH_VARARGS | METH_KEYWORDS, PyDoc_STR("Install the eval_frame hook.")},
    {"remove_eval_frame", reinterpret_cast<PyCFunction>(remove_eval_frame), METH_NOARGS, PyDoc_STR("Remove the eval_frame hook.")},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_eval_frame",
    PyDoc_STR("Native eval_frame support for simple_trace."),
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit__eval_frame(void) {
  return PyModule_Create(&kModule);
}
