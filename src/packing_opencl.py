"""OpenCL 1.2 driver interface for discrete and integrated GPUs; no pip dependencies."""

import ctypes as C
from ctypes.util import find_library
import sys

import numpy as np

P, I, U, Z, B = C.c_void_p, C.c_int32, C.c_uint32, C.c_size_t, C.c_uint64
PP, PI, PU = C.POINTER(P), C.POINTER(I), C.POINTER(U)


def _check(status):
    if status:
        raise RuntimeError(f"OpenCL error {status}")


class OpenCL:
    def __init__(self, source, kernel_name="contact", require_double=False, double_fallback=None):
        self.owned = []
        self.cl = (C.WinDLL("OpenCL.dll", winmode=0x800) if sys.platform == "win32"
                   else C.CDLL(find_library("OpenCL") or "libOpenCL.so.1"))
        def bind(name, result, *types):
            f = getattr(self.cl, "cl"+name)
            f.restype, f.argtypes = result, types
            setattr(self, name, f)
        bind("GetPlatformIDs", I, U, PP, PU)
        bind("GetDeviceIDs", I, P, B, U, PP, PU)
        bind("GetDeviceInfo", I, P, U, Z, P, C.POINTER(Z))
        bind("CreateContext", P, P, U, PP, P, P, PI)
        bind("CreateCommandQueue", P, P, P, B, PI)
        bind("CreateProgramWithSource", P, P, U, C.POINTER(C.c_char_p), C.POINTER(Z), PI)
        bind("BuildProgram", I, P, U, PP, C.c_char_p, P, P)
        bind("CreateKernel", P, P, C.c_char_p, PI)
        bind("CreateBuffer", P, P, B, Z, P, PI)
        bind("SetKernelArg", I, P, U, Z, P)
        bind("EnqueueWriteBuffer", I, P, P, U, Z, Z, P, U, P, P)
        bind("EnqueueReadBuffer", I, P, P, U, Z, Z, P, U, P, P)
        bind("EnqueueNDRangeKernel", I, P, P, U, P, C.POINTER(Z), P, U, P, P)
        for obj in ("Context", "CommandQueue", "Program", "Kernel", "MemObject"):
            bind("Release"+obj, I, P)

        count = U()
        _check(self.GetPlatformIDs(0, None, C.byref(count)))
        platforms = (P*count.value)()
        _check(self.GetPlatformIDs(len(platforms), platforms, None))
        devices = []
        for platform in platforms:
            count = U()
            if self.GetDeviceIDs(platform, 4, 0, None, C.byref(count)) or not count.value:
                continue
            ds = (P*count.value)()
            _check(self.GetDeviceIDs(platform, 4, len(ds), ds, None))
            for device in ds:
                if not all(self.info(device, k, U) for k in (0x1026, 0x1027, 0x1028)):  # little endian, available, compiler
                    continue
                shared = self.info(device, 0x1035, U)
                memory = self.info(device, 0x101F, B)
                devices.append((not shared, memory, device))
        for discrete, memory, device in sorted(devices, reverse=True):
            try:
                self.dev = P(device)
                self.emulate_double = require_double and not self.info(self.dev, 0x1032, B)
                if self.emulate_double and double_fallback is None:
                    continue
                name = C.create_string_buffer(512)
                _check(self.GetDeviceInfo(device, 0x102B, len(name), name, None))
                self.name = "OpenCL / "+name.value.decode(errors="replace")
                self.batch = 32768 if discrete and memory >= 8*1024**3 else 8192
                self.parity = bool(discrete)
                self.ctx = self.create("Context", "Context", None, 1, C.byref(self.dev), None, None)
                self.queue = self.create("CommandQueue", "CommandQueue", self.ctx, self.dev, 0)
                code = C.c_char_p((double_fallback if self.emulate_double else source).encode())
                program = self.create("ProgramWithSource", "Program", self.ctx, 1, C.byref(code), None)
                _check(self.BuildProgram(program, 1, C.byref(self.dev), b"-cl-std=CL1.2", None, None))
                self.kernel = self.create("Kernel", "Kernel", program, kernel_name.encode("ascii"))
                return
            except RuntimeError:
                self.close()
        raise RuntimeError("No usable OpenCL GPU/compiler")

    def info(self, device, key, typ):
        value = typ()
        _check(self.GetDeviceInfo(device, key, C.sizeof(value), C.byref(value), None))
        return value.value

    def create(self, fn, kind, *args):
        err = I()
        obj = getattr(self, "Create"+fn)(*args, C.byref(err))
        _check(err.value)
        if not obj:
            raise RuntimeError("OpenCL allocation failed")
        self.owned.append((getattr(self, "Release"+kind), obj))
        return obj

    def prepare(self, nodes, vertices):
        buffers = [self.create("Buffer", "MemObject", self.ctx, 4|32, a.nbytes, a.ctypes.data)
                   for a in (nodes, vertices)]  # CL_MEM_READ_ONLY | COPY_HOST_PTR
        self.pin = self.create("Buffer", "MemObject", self.ctx, 4, self.batch*getattr(self, "query_bytes", 16), None)
        self.pout = self.create("Buffer", "MemObject", self.ctx, 2, self.batch*4, None)
        for i, buf in enumerate(buffers+[self.pin,self.pout]):
            _check(self.SetKernelArg(self.kernel, i, C.sizeof(P), C.byref(P(buf))))

    def run(self, queries, params):
        n = Z(len(queries))
        out = np.empty(n.value, np.int32)
        _check(self.EnqueueWriteBuffer(self.queue,self.pin,1,0,queries.nbytes,queries.ctypes.data,0,None,None))
        _check(self.SetKernelArg(self.kernel,4,params.nbytes,params.ctypes.data))
        _check(self.EnqueueNDRangeKernel(self.queue,self.kernel,1,None,C.byref(n),None,0,None,None))
        _check(self.EnqueueReadBuffer(self.queue,self.pout,1,0,out.nbytes,out.ctypes.data,0,None,None))
        return out

    def close(self):
        while self.owned:
            release, obj = self.owned.pop()
            release(obj)
