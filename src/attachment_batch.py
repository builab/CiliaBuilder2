"""Build ChimeraX instance matrices in STAR order without one Python Place per row."""

import ctypes as C
import os
from pathlib import Path
from time import perf_counter

import numpy as np


MIN_BATCH = 32
GPU_MIN_BATCH = 4096
_auto_gpu = {}


def _unit(v):
    lengths = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(lengths < 1e-12, (0., 0., 1.), v / np.maximum(lengths, 1e-12))


def _inputs(rows, diameter, atomic, pixel_factor, calib_scale, line_deg, all_deg):
    n = len(rows)
    data = np.zeros((n, 18))
    basis = data[:, 4:13].reshape(n, 3, 3)
    angles, cached, eulers = [], [], []
    tubes, tracks = [], {}
    macro = abs(line_deg) > 1e-12 or abs(all_deg) > 1e-12
    for i, row in enumerate(rows):
        world = [row.get(k) for k in ("_cbWorldCoordinateX", "_cbWorldCoordinateY", "_cbWorldCoordinateZ")]
        if None not in world:
            data[i, :3] = world
        else:
            data[i, :3] = (float(row.get("rlnCoordinateX", 0))*diameter,
                           float(row.get("rlnCoordinateY", 0))*diameter, row.get("rlnCoordinateZ", 0))
        px = float(row.get("rlnImagePixelSize", 1)) if atomic else 1.
        px = 1. if px < 1e-12 else px
        effective = px * pixel_factor
        scale = calib_scale / (px if effective < 1e-12 else effective) if atomic else calib_scale
        data[i, 3] = 1. if scale < 1e-12 else scale
        axes = [row.get(k) for k in ("_cbAxisX", "_cbAxisY", "_cbAxisZ")]
        if all(a is not None for a in axes):
            basis[i] = axes  # Stored as rows until normalization below.
            cached.append(i)
        else:
            eulers.append(i)
            angles.append((row.get("rlnAngleRot", 0), row.get("rlnAngleTilt", 0), row.get("rlnAnglePsi", 0)))
        if macro:
            tube = int(float(row.get("rlnHelicalTubeID", 0)))
            tubes.append(tube)
            tracks.setdefault((str(row.get("rlnTomoName", "")), tube), []).append(i)

    if cached:
        basis[cached] = _unit(basis[cached]).transpose(0, 2, 1)
    if eulers:
        a = np.deg2rad(np.asarray(angles, dtype=float)).T
        cr, ct, cp = np.cos(a)
        sr, st, sp = np.sin(a)
        basis[eulers] = np.stack((cp*ct*cr-sp*sr, cp*ct*sr+sp*cr, -cp*st,
                                  -sp*ct*cr-cp*sr, -sp*ct*sr+cp*cr, sp*st,
                                  st*cr, st*sr, ct), axis=-1).reshape(-1, 3, 3)
    if macro:
        for ids in tracks.values():
            pts = data[ids, :3]
            # Adjacent rows in this filament, not adjacent rows in the entire STAR.
            d = pts[np.minimum(np.arange(len(ids))+1, len(ids)-1)] - pts[np.maximum(np.arange(len(ids))-1, 0)]
            ref = basis[ids, :, 2]
            d = np.where(np.linalg.norm(d, axis=1)[:, None] <= 1e-9, ref,
                         np.where((d*ref).sum(axis=1)[:, None] < 0, -d, d))
            data[ids, 13:16] = _unit(d)
        _, index = np.unique(tubes, return_inverse=True)
        deg = index * line_deg + all_deg
        angle = np.deg2rad(np.where(np.abs(deg) > 1e-12, deg, 0.))
        data[:, 16], data[:, 17] = np.cos(angle), np.sin(angle)
    else:
        data[:, 16] = 1.
    if not np.isfinite(data).all():
        raise ValueError("Use scalar STAR parsing for non-finite rows")
    return data


def _cpu(d, params):
    n = len(d)
    b = d[:, 4:13].reshape(n, 3, 3) @ params[:9].reshape(3, 3)
    b = (_unit(b.transpose(0, 2, 1)).transpose(0, 2, 1) * d[:, 3, None, None]) @ params[9:18].reshape(3, 3)
    if (d[:, 16] != 1).any() or d[:, 17].any():
        axis = d[:, 13:16, None]
        c, s = d[:, 16, None, None], d[:, 17, None, None]
        b = c*b + s*np.cross(axis, b, axis=1) + (1-c)*axis*(axis*b).sum(axis=1, keepdims=True)
    result = np.empty((n, 3, 4))
    result[:, :, :3] = b
    result[:, :, 3] = d[:, :3] - (b @ params[18:21])
    result[:, 0, 3] += params[21]
    if params[22]:
        result[:, :, 3] += _unit(b[:, :, 2])*params[22]
    return result


def _pairs(array):
    out = np.empty(array.shape + (2,), dtype=np.float32)
    out[..., 0] = array
    np.subtract(array, out[..., 0], out=out[..., 1])
    return out


def _opencl(data, params, precision="best"):
    # "single" is a benchmark control, never used to generate scene data.
    from .packing_opencl import OpenCL, P, Z, _check
    directory = Path(__file__).parent / "packing_kernels"
    source = (directory / "attachment.cl").read_text("ascii")
    single = precision == "single"
    driver = OpenCL(("#define CB_BENCH_FLOAT 1\n" if single else "") + source,
                    kernel_name="attachment", require_double=not single,
                    double_fallback=(directory / "attachment_pair.cl").read_text("ascii") if precision == "best" else None)
    try:
        if driver.emulate_double:
            if np.max(np.abs(data)) > 1e10 or np.max(np.abs(params)) > 1e5:
                raise RuntimeError("Coordinate range exceeds compensated GPU policy")
            data, params = _pairs(data), _pairs(params)
            result = np.empty((len(data), 3, 4, 2), dtype=np.float32)
        else:
            dtype = np.float32 if single else np.float64
            data, params = np.ascontiguousarray(data, dtype=dtype), np.ascontiguousarray(params, dtype=dtype)
            result = np.empty((len(data), 3, 4), dtype=dtype)
        for i, array in enumerate((data, params, result)):
            output = i == 2
            buf = driver.create("Buffer", "MemObject", driver.ctx, 2 if output else 4|32,
                                array.nbytes, None if output else array.ctypes.data)
            _check(driver.SetKernelArg(driver.kernel, i, C.sizeof(P), C.byref(P(buf))))
        count = Z(len(data))
        _check(driver.EnqueueNDRangeKernel(driver.queue, driver.kernel, 1, None, C.byref(count), None, 0, None, None))
        _check(driver.EnqueueReadBuffer(driver.queue, buf, 1, 0, result.nbytes, result.ctypes.data, 0, None, None))
        if driver.emulate_double:
            result = np.add(result[..., 0], result[..., 1], dtype=np.float64)
        return result, driver.name + (" (paired floats)" if driver.emulate_double else " (FP32)" if single else " (FP64)")
    finally:
        driver.close()


def matrices(rows, diameter, atomic, pixel_factor, calib_scale, line_deg, all_deg,
             calibration, post, anchor, x_shift, vertical_shift, report=None):
    mode = os.environ.get("CILIABUILDER_ATTACH_DEVICE", "auto").lower()
    if len(rows) < MIN_BATCH or mode == "scalar":
        return None
    try:
        data = _inputs(rows, diameter, atomic, pixel_factor, calib_scale, line_deg, all_deg)
    except (ValueError, TypeError, OverflowError):
        return None  # Preserve the existing per-row parser/skip rules.
    params = np.r_[calibration.ravel(), post.ravel(), anchor, x_shift, vertical_shift]
    bucket = (len(data).bit_length(), bool(line_deg or all_deg), bool(vertical_shift))
    auto = mode == "auto" and len(data) >= GPU_MIN_BATCH
    if mode == "opencl" or (auto and _auto_gpu.get(bucket, True)):
        reference = None
        try:
            start = perf_counter()
            result, device = _opencl(data, params)
            gpu_seconds = perf_counter()-start
            if auto and bucket not in _auto_gpu:
                start = perf_counter()
                reference = _cpu(data, params)
                # Include driver startup, transfers and readback in the comparison.
                _auto_gpu[bucket] = (gpu_seconds < .9*(perf_counter()-start)
                                     and np.allclose(result, reference, rtol=1e-13, atol=1e-10))
                if not _auto_gpu[bucket]:
                    return reference
            sample = np.linspace(0, len(data)-1, min(len(data), 32), dtype=int)
            if np.isfinite(result).all() and np.allclose(result[sample], _cpu(data[sample], params),
                                                         rtol=1e-13, atol=1e-10):
                if report:
                    report(f"Attachment transforms: {device}.")
                return result
            reason = "precision check failed"
        except (OSError, AttributeError, RuntimeError, MemoryError):
            reason = "no usable GPU or driver error"
        if auto:
            _auto_gpu[bucket] = False
        if report:
            report(f"Attachment transforms: CPU ({reason}).")
        if reference is not None:
            return reference
    return _cpu(data, params)
