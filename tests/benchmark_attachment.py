"""Run in a fresh GUI ChimeraX: runscript tests/benchmark_attachment.py"""
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from chimerax.core.commands import run
from chimerax.core.models import Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import attachment_batch as batch
from src.cmd import _add_to_cb_star_group
from src.draw import build_cilia_lines_star_rows
from src.source_paths import remember_glb_source
from src.tool import CiliaBuilder2Tool


def compute_probe(rows):
    args = batch._inputs(rows, 1., False, 1., 1., 0., 23.)
    params = np.r_[np.eye(3).ravel(), np.eye(3).ravel(), [100.23, -42.11, 6.17, 7., 3.]]
    expected = batch._cpu(args, params)
    for name, fn in (("CPU64", lambda: batch._cpu(args, params)),
                     ("GPU-best", lambda: batch._opencl(args, params)[0]),
                     ("GPU64", lambda: batch._opencl(args, params, "native")[0]),
                     ("GPU32-experiment", lambda: batch._opencl(args, params, "single")[0])):
        times = []
        try:
            for _ in range(6):
                t = perf_counter()
                actual = fn()
                times.append(1000*(perf_counter()-t))
        except (RuntimeError, OSError) as error:
            print(f"COMPUTE {len(rows)} {name} unavailable: {error}", file=sys.__stderr__, flush=True)
            continue
        delta = np.abs(expected-actual)
        np.testing.assert_allclose(expected, actual, atol=.02 if name.startswith("GPU32") else 1e-10,
                                   rtol=1e-6 if name.startswith("GPU32") else 1e-13)
        print(f"COMPUTE {len(rows)} {name}: {median(times[1:]):.3f} ms; "
              f"max_basis_error={delta[:,:,:3].max():.3g} max_origin_error={delta[:,:,3].max():.3g} A",
              file=sys.__stderr__, flush=True)


def benchmark(session):
    tool = CiliaBuilder2Tool(session, "CiliaBuilder2")
    star = Model("Attachment benchmark STAR", session)
    _add_to_cb_star_group(session, star)
    folder = ROOT / "example/2_chlamy_glb"
    try:
        for fname in ("ant_IFT_A_emd_15980.glb.gz", "emd_15980_zaligned.mrc"):
            path = folder / fname
            source, = run(session, f'open "{path}"')
            if ".glb" in fname:
                remember_glb_source(source, path)
            tool._archive_attach_source_model(source)
            for n in (90, 900, 9000):
                rows = build_cilia_lines_star_rows(9, (n//9-1)*3, 3., 960., "benchmark", 1., twist_per_layer_deg=2.)
                for i, row in enumerate(rows):
                    row["rlnAngleTilt"] = (i % 137)*.63
                assert len(rows) == n
                star._cb_star_rows = rows
                tool._select_star_model(star)
                tool._select_map_model(source)
                select = tool.attach_line_rotation.blockSignals(True)
                tool.attach_line_rotation.setValue(23)
                tool.attach_line_rotation.blockSignals(select)
                timings = {"scalar": [], "cpu": [], "opencl": [], "auto": []}
                used = {}
                ref = None
                # All reported samples replace a previous attachment, in alternating order.
                modes = list(timings)
                for mode in ["scalar"] + (modes + modes[::-1])*2:
                    info = session.logger.info
                    def record(message, *args, **kw):
                        if str(message).startswith("Attachment transforms:"):
                            used[mode] = message
                        return info(message, *args, **kw)
                    with patch.dict(os.environ, CILIABUILDER_ATTACH_DEVICE=mode), patch.object(session.logger, "info", record):
                        start = perf_counter()
                        tool.attach_selected_btn.click()
                        elapsed = 1000*(perf_counter()-start)
                    result = tool._last_attached_result
                    assert result is not None and result in session.models.list()
                    child, = result.child_models()
                    mats = child.positions.array()
                    assert len(mats) == n
                    if ref is None:
                        ref = mats.copy()
                    else:
                        np.testing.assert_allclose(mats, ref, rtol=1e-13, atol=1e-10)
                        timings[mode].append(elapsed)
                a, b, g, auto = (median(ts) for ts in timings.values())
                print(f"BUTTON {fname} {n}: scalar {a:.2f} ms, CPU {b:.2f} ms, OpenCL request {g:.2f} ms, "
                      f"auto {auto:.2f} ms ({a/auto:.2f}x). {used}",
                      file=sys.__stderr__, flush=True)
                if n == 9000 and ".glb" in fname:
                    compute_probe(rows)
            session.models.close([source])
    finally:
        tool.delete()


try:
    benchmark(session)
except Exception:
    import traceback
    traceback.print_exc(file=sys.__stderr__)
    raise
