"""Small native Metal compute adapter. No PyObjC, compiler or binary wheel required."""

import ctypes as C
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

P, U = C.c_void_p, C.c_ulong


class Size(C.Structure):
    _fields_ = [(s, U) for s in ("width", "height", "depth")]


class Metal:
    def __init__(self, source):
        self.owned = []
        self.batch, self.parity = 16384, True
        self.objc = C.CDLL("/usr/lib/libobjc.A.dylib")
        self.lib = C.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        self.objc.sel_registerName.argtypes = self.objc.objc_getClass.argtypes = [C.c_char_p]
        self.objc.sel_registerName.restype = self.objc.objc_getClass.restype = P
        address = C.cast(self.objc.objc_msgSend, P).value

        @lru_cache(maxsize=48)
        def signature(selector, ret, types):
            return C.CFUNCTYPE(ret, P, P, *types)(address), self.objc.sel_registerName(selector.encode())
        self.signature = signature
        try:
            with self.pool():
                self.lib.MTLCreateSystemDefaultDevice.restype = P
                self.dev = self.own(self.lib.MTLCreateSystemDefaultDevice())
                name = self.send(self.send(self.dev, "name"), "UTF8String", C.c_char_p).decode()
                self.name = "Metal / " + name
                self.queue = self.own(self.send(self.dev, "newCommandQueue"))
                options = self.own(self.send(self.cls("MTLCompileOptions"), "new"))
                self.send(options, "setFastMathEnabled:", None, (C.c_bool,), False)
                lib = self.own(self.send(self.dev, "newLibraryWithSource:options:error:", P,
                                         (P,P,P), self.string("#define CB_METAL 1\n"+source), options, None))
                fn = self.own(self.send(lib, "newFunctionWithName:", P, (P,), self.string("contact")))
                self.pipeline = self.own(self.send(self.dev, "newComputePipelineStateWithFunction:error:",
                                                   P, (P,P), fn, None))
                self.width = min(128, self.send(self.pipeline, "maxTotalThreadsPerThreadgroup", U))
        except Exception:
            self.close()
            raise

    def cls(self, name):
        return self.objc.objc_getClass(name.encode())

    def send(self, target, selector, ret=P, types=(), *args):
        fn, sel = self.signature(selector, ret, types)
        return fn(target, sel, *args)

    @contextmanager
    def pool(self):
        pool = self.send(self.cls("NSAutoreleasePool"), "new")
        try:
            yield
        finally:
            self.send(pool, "drain", None)

    def string(self, value):
        return self.send(self.cls("NSString"), "stringWithUTF8String:", P, (C.c_char_p,), value.encode())

    def own(self, obj):
        if not obj:
            raise RuntimeError("Metal device, kernel or buffer unavailable")
        self.owned.append(obj)
        return obj

    def prepare(self, nodes, vertices):
        self.inputs = [self.own(self.send(self.dev, "newBufferWithBytes:length:options:", P,
                                         (P,U,U), arr.ctypes.data, arr.nbytes, 0)) for arr in (nodes, vertices)]
        for size in (getattr(self, "query_bytes", 16)*self.batch, 4*self.batch):
            self.inputs.append(self.own(self.send(self.dev, "newBufferWithLength:options:", P, (U,U), size, 0)))
        self.pin, self.pout = [self.send(b, "contents") for b in self.inputs[2:]]
        if not self.pin or not self.pout:
            raise RuntimeError("Metal shared buffers unavailable")

    def run(self, queries, params):
        n = len(queries)
        out = np.empty(n, np.int32)
        C.memmove(self.pin, queries.ctypes.data, queries.nbytes)
        with self.pool():
            cmd = self.send(self.queue, "commandBuffer")
            enc = self.send(cmd, "computeCommandEncoder")
            if not enc:
                raise RuntimeError("Metal command encoder unavailable")
            self.send(enc, "setComputePipelineState:", None, (P,), self.pipeline)
            for i, b in enumerate(self.inputs):
                self.send(enc, "setBuffer:offset:atIndex:", None, (P,U,U), b, 0, i)
            self.send(enc, "setBytes:length:atIndex:", None, (P,U,U), params.ctypes.data, params.nbytes, 4)
            self.send(enc, "dispatchThreadgroups:threadsPerThreadgroup:", None, (Size,Size),
                      Size((n+self.width-1)//self.width,1,1), Size(self.width,1,1))
            self.send(enc, "endEncoding", None)
            self.send(cmd, "commit", None)
            self.send(cmd, "waitUntilCompleted", None)
            if self.send(cmd, "status", U) != 4:
                raise RuntimeError("Metal command did not complete")
        C.memmove(out.ctypes.data, self.pout, out.nbytes)
        return out

    def close(self):
        while self.owned:
            self.send(self.owned.pop(), "release", None)
