"""ChimeraX runscript. Compare every stored matrix with the original attachment path."""
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from chimerax.core.models import Model, Surface
from chimerax.atomic import AtomicStructure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import attachment_batch as batch
from src import map as attach
from src.orientation import relion_rotation_matrix


def verify(session):
    star = Model("batch comparison STAR", session)
    surf = Surface("batch-test.stl", session)
    surf.set_geometry(np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32), np.array([[0,1,2]], np.int32))
    atomic = AtomicStructure(session, name="atomic source")
    residue = atomic.new_residue("GLY", "A", 1)
    atom = atomic.new_atom("CA", "C")
    residue.add_atom(atom)
    atom.coord = (0, 3, 7)
    session.models.add([star, surf, atomic])
    rows = []
    for i in range(120):
        angles = [i*1.1, i % 181, -i*4.3]
        r = dict(rlnCoordinateX=3.*np.sin(i), rlnCoordinateY=i+2, rlnCoordinateZ=i*i/7,
                 rlnHelicalTubeID=i%4, rlnTomoName=str(i%3), rlnImagePixelSize=1.5+i%4,
                 **dict(zip(("rlnAngleRot","rlnAngleTilt","rlnAnglePsi"), angles)))
        if i%2:
            r.update(zip(("_cbAxisX","_cbAxisY","_cbAxisZ"), 3*relion_rotation_matrix(*angles).T))
        if i%5 == 0:
            r.update(_cbWorldCoordinateX=4, _cbWorldCoordinateY=2, _cbWorldCoordinateZ=1)
        rows.append(r)
    star._cb_star_rows = rows
    options = dict(close_source=False, single_big_object=True, rotate_xy_90=True, attach_inout_flip=True,
                   attach_diameter_scale=1.3, attach_axis_rot_x_deg=-19, attach_axis_rot_y_deg=43,
                   attach_all_z_offset_deg=-21, attach_z_offset_deg=9, attach_vertical_shift=15,
                   attach_x_movement=-27, attach_fixed_anchor=[77, 13, 45],
                   attach_local_adjust_matrix=attach._rot_y(33))

    def run(mode, src):
        with patch.dict(os.environ, CILIABUILDER_ATTACH_DEVICE=mode):
            root = attach.cbsubmap_impl(session, star, src.id_string, **options)
        try:
            child, = root.child_models()
            return child.positions.array().copy()
        finally:
            session.models.close([root])

    try:
        for model in (surf, atomic):
            ref = run("scalar", model)
            assert len(ref) == len(rows)
            np.testing.assert_allclose(run("cpu", model), ref, rtol=1e-13, atol=1e-10)
            np.testing.assert_allclose(run("opencl", model), ref, rtol=1e-13, atol=1e-10)
            with patch.object(batch, "_opencl", side_effect=RuntimeError("lost device")) as device:
                np.testing.assert_allclose(run("opencl", model), ref, rtol=1e-13, atol=1e-10)
                device.assert_called_once()
            with patch.object(batch, "GPU_MIN_BATCH", 32), patch.dict(batch._auto_gpu, clear=True), \
                    patch.object(batch, "_opencl", side_effect=RuntimeError("no GPU")) as device:
                for _ in range(2):
                    np.testing.assert_allclose(run("auto", model), ref, rtol=1e-13, atol=1e-10)
                device.assert_called_once()
            with patch.object(batch, "_opencl", return_value=(ref + 1., "bad device")) as device:
                np.testing.assert_allclose(run("opencl", model), ref, rtol=1e-13, atol=1e-10)
                device.assert_called_once()
            with patch.object(batch, "GPU_MIN_BATCH", 32), patch.dict(batch._auto_gpu, clear=True), \
                    patch.object(batch, "perf_counter", side_effect=[0., .01, 1., 2., 3., 3.01]), \
                    patch.object(batch, "_opencl", side_effect=lambda d,p: (batch._cpu(d,p), "test GPU")) as device:
                for _ in range(2):
                    np.testing.assert_allclose(run("auto", model), ref, rtol=1e-13, atol=1e-10)
                assert list(batch._auto_gpu.values()) == [True] and device.call_count == 2
        rows[6]["rlnCoordinateY"] = "bad"
        ref = run("scalar", surf)
        assert len(ref) == len(rows)-1
        np.testing.assert_array_equal(run("cpu", surf), ref)
        print("PASS batch: mixed STAR axes, curves, tube/tomo order, atomic scale, offsets, anchors, device retry and malformed rows")
    finally:
        session.models.close([star, surf, atomic])


verify(session)
