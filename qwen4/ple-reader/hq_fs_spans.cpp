// The span reader of vllm-project/vllm#66464 (fs_io_spans.cpp and .h, unchanged, at 4b93f3bd4) as an extension of
// its own, vllm.hq_fs_spans: there it is part of vllm.fs_io_C, which the wheel brings compiled.
#include <Python.h>

#include "fs_io_spans.h"

static PyMethodDef methods[] = {
    {"read_spans_init", read_spans_init, METH_VARARGS,
     "read_spans_init(threads=16, queue_depth=16, use_io_uring=True) -> 'io_uring' or 'pread'"},
    {"batch_read_spans", batch_read_spans, METH_VARARGS,
     "batch_read_spans(fds, offsets, length, out): span i, `length` bytes at offsets[i] of the O_DIRECT file "
     "fds[i], into out[i * length:]"},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "hq_fs_spans", nullptr, -1, methods};

PyMODINIT_FUNC PyInit_hq_fs_spans(void) { return PyModule_Create(&module); }
