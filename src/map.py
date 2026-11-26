# vim: set expandtab shiftwidth=4 softtabstop=4:

import math
import os
import tempfile
import numpy as np

from .orientation import (
    particle_axes_from_row as _particle_axes_from_row,
    particle_axes_from_star as _particle_axes_from_star,
    relion_rotation_matrix as _relion_rotation_matrix,
    rotation_align_vector_to_vector as _rotation_align_vector_to_vector,
)

from chimerax.core.models import Model
from chimerax.core.commands import run as _run
from chimerax.geometry import Place
try:
    from chimerax.geometry import Places
except Exception:
    Places = None


# ----------------------------------------------------------------------
# CALIBRATION
# ----------------------------------------------------------------------
# This is the deep fix.
# These constants define how the source map's local coordinates should be
# converted into the particle's local coordinates before placement.
#
# Tune these once, then all copies will place consistently.
#
# local translation, in source-map local units
CALIB_SHIFT_X = 0.0
CALIB_SHIFT_Y = 0.0
CALIB_SHIFT_Z = 0.0

# local extra rotation, degrees
CALIB_ROT_X_DEG = 0.0
CALIB_ROT_Y_DEG = 0.0
CALIB_ROT_Z_DEG = -90.0

# uniform extra scale
CALIB_SCALE = 1.0

# keep original source map for iterative tuning/debug
CLOSE_SOURCE_MAP = False

# map-fit scaling follows physical units directly (no hidden fudge factors)
PARTICLE_PIXEL_SIZE_SCALE_FOR_MAP = 1.0


def _get_model_by_ref(session, id1):
    want = str(id1)
    for m in session.models.list():
        if m.id_string == want:
            return m
    id1 = int(id1)
    for m in session.models.list():
        if getattr(m, "id", None) and len(m.id) == 1 and int(m.id[0]) == id1:
            return m
    return None


def _iter_model_tree(model_obj):
    yield model_obj
    try:
        children = list(model_obj.child_models())
    except Exception:
        children = []
    for child in children:
        yield from _iter_model_tree(child)


def _candidate_model_paths(model_obj):
    from .source_paths import original_glb_path

    paths = []
    seen = set()

    def add_path(value):
        if not value:
            return
        try:
            norm = os.path.abspath(os.path.expanduser(str(value)))
        except Exception:
            return
        if not norm or norm in seen:
            return
        seen.add(norm)
        paths.append(norm)

    for node in _iter_model_tree(model_obj):
        add_path(original_glb_path(node))
        for attr in ("path", "filename"):
            try:
                add_path(getattr(node, attr, None))
            except Exception:
                pass
        try:
            data = getattr(node, "data", None)
            add_path(getattr(data, "path", None))
        except Exception:
            pass
        try:
            grid = getattr(node, "grid_data", None)
            add_path(getattr(grid, "path", None))
        except Exception:
            pass
        try:
            for extra in getattr(node, "_cb_saved_session_paths", []) or []:
                add_path(extra)
        except Exception:
            pass
    return paths


def _model_source_path(model_obj):
    paths = _candidate_model_paths(model_obj)
    return paths[0] if paths else None


def _is_glb_like_model(model_obj):
    if model_obj is None:
        return False
    cls_name = model_obj.__class__.__name__.lower()
    if "gltf" in cls_name or "glb" in cls_name:
        return True
    model_name = str(getattr(model_obj, "name", "") or "").lower()
    return model_name.endswith((".glb", ".gltf", ".glb.gz", ".gltf.gz"))


def _looks_like_surface_leaf(model_obj):
    try:
        vertices = getattr(model_obj, "vertices", None)
        triangles = getattr(model_obj, "triangles", None)
        if vertices is not None and triangles is not None:
            return True
    except Exception:
        pass
    cls_name = model_obj.__class__.__name__.lower()
    if "surface" in cls_name or "stl" in cls_name or "mesh" in cls_name:
        return True
    model_name = str(getattr(model_obj, "name", "") or "").lower()
    return model_name.endswith((".stl",))


def _resolve_attach_source_model(model_obj):
    return model_obj


def _parse_star_rows_from_model(model_obj):
    rows = getattr(model_obj, "_cb_star_rows", None)
    if rows is None:
        raise RuntimeError("Need a star model created by cbstraight or buildcentralpair")
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        raise RuntimeError("Star model has no STAR rows")
    return rows


def _row_world_center(row):
    try:
        wx = row.get("_cbWorldCoordinateX", None)
        wy = row.get("_cbWorldCoordinateY", None)
        wz = row.get("_cbWorldCoordinateZ", None)
        if wx is not None and wy is not None and wz is not None:
            return np.array([float(wx), float(wy), float(wz)], dtype=float), True
    except Exception:
        pass
    return np.array(
        [
            float(row.get("rlnCoordinateX", 0.0)),
            float(row.get("rlnCoordinateY", 0.0)),
            float(row.get("rlnCoordinateZ", 0.0)),
        ],
        dtype=float,
    ), False


def _safe_unit(v):
    v = np.array(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return v / n


def _rot_x(deg):
    a = math.radians(float(deg))
    c = math.cos(a)
    s = math.sin(a)
    return np.array(
        [[1.0, 0.0, 0.0],
         [0.0, c, -s],
         [0.0, s,  c]],
        dtype=float,
    )


def _rot_y(deg):
    a = math.radians(float(deg))
    c = math.cos(a)
    s = math.sin(a)
    return np.array(
        [[ c, 0.0, s],
         [0.0, 1.0, 0.0],
         [-s, 0.0, c]],
        dtype=float,
    )


def _rot_z(deg):
    a = math.radians(float(deg))
    c = math.cos(a)
    s = math.sin(a)
    return np.array(
        [[c, -s, 0.0],
         [s,  c, 0.0],
         [0.0, 0.0, 1.0]],
        dtype=float,
    )


def _rotation_about_axis(axis, deg):
    axis = _safe_unit(axis)
    a = math.radians(float(deg))
    c = math.cos(a)
    s = math.sin(a)
    x, y, z = axis
    K = np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=float,
    )
    outer = np.outer(axis, axis)
    return c * np.eye(3, dtype=float) + s * K + (1.0 - c) * outer


def _star_filament_axes(rows, diameter_scale):
    """Local filament tangents indexed by STAR row, retaining within-tube order."""
    by_tube = {}
    for row_index, row in enumerate(rows):
        try:
            center, has_world_center = _row_world_center(row)
            if not has_world_center:
                center = np.array(
                    [center[0] * diameter_scale, center[1] * diameter_scale, center[2]],
                    dtype=float,
                )
            tube_id = int(float(row.get("rlnHelicalTubeID", 0)))
        except Exception:
            continue
        key = (str(row.get("rlnTomoName", "")), tube_id)
        by_tube.setdefault(key, []).append((center, row, row_index))

    axes = {}
    for points in by_tube.values():
        for i, (_center, row, row_index) in enumerate(points):
            reference_axis = _particle_axes_from_row(row)[2]
            # A single end-to-end chord is only correct for a straight filament.
            before = points[max(0, i - 1)][0]
            after = points[min(len(points) - 1, i + 1)][0]
            direction = after - before
            if float(np.linalg.norm(direction)) <= 1e-9:
                direction = reference_axis
            elif np.dot(direction, reference_axis) < 0:
                direction = -direction
            axes[row_index] = _safe_unit(direction)
    return axes


def _copy_source_instance(session, src):
    if _is_glb_like_model(src):
        cls_name = src.__class__.__name__.lower()
        if "gltf" in cls_name or "glb" in cls_name:
            path = _model_source_path(src)
            if path and os.path.exists(str(path)):
                try:
                    before = set(session.models.list())
                    _run(session, f'open "{path}"')
                    opened = [m for m in session.models.list() if m not in before]
                    top_level = [m for m in opened if getattr(m, "parent", None) is None]
                    for model in top_level:
                        if _is_glb_like_model(model):
                            return model
                    for model in opened:
                        if _is_glb_like_model(model):
                            return model
                except Exception:
                    pass
            try:
                from chimerax.gltf.gltf import write_gltf

                fd, temp_path = tempfile.mkstemp(prefix="cb_attach_glb_", suffix=".glb")
                os.close(fd)
                write_gltf(session, filename=temp_path, models=[src], center=False)
                from .glb_anchor import preserve_export_anchor
                preserve_export_anchor(session, temp_path, src)
                before = set(session.models.list())
                _run(session, f'open "{temp_path}"')
                opened = [m for m in session.models.list() if m not in before]
                top_level = [m for m in opened if getattr(m, "parent", None) is None]
                for model in top_level:
                    if _is_glb_like_model(model):
                        try:
                            model._cb_temp_copy_path = temp_path
                        except Exception:
                            pass
                        return model
                for model in opened:
                    if _is_glb_like_model(model):
                        try:
                            model._cb_temp_copy_path = temp_path
                        except Exception:
                            pass
                        return model
            except Exception:
                pass
        try:
            return _copy_gltf_tree(session, src)
        except Exception:
            pass

    # 1 direct copy
    try:
        if hasattr(src, "copy"):
            return src.copy()
    except Exception:
        pass

    # 1b direct surface geometry clone for STL / generic surfaces
    if _is_surface_like(src):
        try:
            surf_type = src.__class__
            clone = surf_type(str(getattr(src, "name", "surface copy")), session)
            va = getattr(src, "vertices", None)
            na = getattr(src, "normals", None)
            ta = getattr(src, "triangles", None)
            if va is not None and ta is not None:
                clone.set_geometry(va, na, ta)
                try:
                    clone.color = src.color
                except Exception:
                    pass
                return clone
        except Exception:
            pass

    # 2 rebuild from grid data if this is a volume-like model
    if _is_volume_like(src):
        grid = None
        for attr in ("data", "grid_data"):
            if hasattr(src, attr):
                try:
                    grid = getattr(src, attr)
                    break
                except Exception:
                    grid = None

        if grid is not None:
            try:
                try:
                    from chimerax.map import volume_from_grid_data
                except Exception:
                    from chimerax.map.volume import volume_from_grid_data
                return volume_from_grid_data(grid, session)
            except Exception:
                pass

    # 3 reopen from path
    path = _model_source_path(src)

    if path:
        try:
            _run(session, f'open "{path}"')
            return session.models.list()[-1]
        except Exception:
            return None

    return None


def _copy_gltf_tree(session, src):
    def copy_node_color(src_node, dst_node):
        for attr in ("color", "overall_color"):
            try:
                rgba = getattr(src_node, attr, None)
            except Exception:
                rgba = None
            if rgba is None:
                continue
            try:
                values = tuple(int(round(float(v))) for v in list(rgba)[:4])
            except Exception:
                continue
            try:
                dst_node.color = values
            except Exception:
                pass
            try:
                dst_node.overall_color = values
            except Exception:
                pass
            return

    def clone_node(node):
        try:
            if hasattr(node, "copy"):
                clone = node.copy()
                if clone is not None:
                    copy_node_color(node, clone)
                    return clone
        except Exception:
            pass

        try:
            children = list(node.child_models())
        except Exception:
            children = []

        if children:
            clone = Model(str(getattr(node, "name", "gltf node")), session)
            copy_node_color(node, clone)
            try:
                clone.position = node.position
            except Exception:
                pass
            try:
                clone.positions = node.positions
            except Exception:
                pass
            for child in children:
                child_clone = clone_node(child)
                if child_clone is not None:
                    clone.add([child_clone])
            return clone

        try:
            surf_type = node.__class__
            clone = surf_type(str(getattr(node, "name", "gltf mesh copy")), session)
            va = getattr(node, "vertices", None)
            na = getattr(node, "normals", None)
            ta = getattr(node, "triangles", None)
            if va is not None and ta is not None and hasattr(clone, "set_geometry"):
                clone.set_geometry(va, na, ta)
                copy_node_color(node, clone)
                try:
                    clone.position = node.position
                except Exception:
                    pass
                try:
                    clone.positions = node.positions
                except Exception:
                    pass
                return clone
        except Exception:
            pass

        return None

    root = clone_node(src)
    if root is not None:
        copy_node_color(src, root)
        return root

    root = Model(str(getattr(src, "name", "gltf root")), session)
    copy_node_color(src, root)
    try:
        root.position = src.position
    except Exception:
        pass
    try:
        root.positions = src.positions
    except Exception:
        pass
    try:
        children = list(src.child_models())
    except Exception:
        children = []
    for child in children:
        child_clone = clone_node(child)
        if child_clone is not None:
            root.add([child_clone])
    try:
        if len(list(root.child_models())) > 0:
            return root
    except Exception:
        pass
    return None


def _is_volume_like(model_obj):
    cls_name = model_obj.__class__.__name__.lower()
    if "volume" in cls_name or "map" in cls_name:
        return True
    try:
        d = getattr(model_obj, "data", None)
        if d is not None and hasattr(d, "matrix"):
            return True
    except Exception:
        pass
    try:
        gd = getattr(model_obj, "grid_data", None)
        if gd is not None:
            return True
    except Exception:
        pass
    model_name = str(getattr(model_obj, "name", "") or "").lower()
    return model_name.endswith((".mrc", ".map", ".ccp4", ".mrcs"))


def _is_surface_like(model_obj):
    cls_name = model_obj.__class__.__name__.lower()
    if "surface" in cls_name or "stl" in cls_name or "gltf" in cls_name or "glb" in cls_name or "mesh" in cls_name:
        return True
    try:
        vertices = getattr(model_obj, "vertices", None)
        triangles = getattr(model_obj, "triangles", None)
        if vertices is not None and triangles is not None:
            return True
    except Exception:
        pass
    model_name = str(getattr(model_obj, "name", "") or "").lower()
    return model_name.endswith((".stl", ".glb", ".gltf"))


def _is_atomic_like(model_obj):
    try:
        atoms = getattr(model_obj, "atoms", None)
        if atoms is not None and len(atoms) > 0:
            return True
    except Exception:
        pass
    cls_name = model_obj.__class__.__name__.lower()
    model_name = str(getattr(model_obj, "name", "") or "").lower()
    return (
        "structure" in cls_name
        or "atomic" in cls_name
        or model_name.endswith((".pdb", ".cif", ".mmcif"))
    )


def _matching_volume_for_surface(session, src_surface):
    names = []
    src_name = str(getattr(src_surface, "name", "") or "")
    if src_name:
        names.append(os.path.splitext(os.path.basename(src_name))[0].lower())
    src_path = getattr(src_surface, "path", None)
    if src_path:
        names.append(os.path.splitext(os.path.basename(str(src_path)))[0].lower())
    want = {n for n in names if n}
    if not want:
        return None
    for model in session.models.list():
        if model is src_surface or not _is_volume_like(model):
            continue
        candidates = []
        model_name = str(getattr(model, "name", "") or "")
        if model_name:
            candidates.append(os.path.splitext(os.path.basename(model_name))[0].lower())
        model_path = getattr(model, "path", None)
        if model_path:
            candidates.append(os.path.splitext(os.path.basename(str(model_path)))[0].lower())
        if any(c in want for c in candidates if c):
            return model
    return None


def _try_get_step(obj):
    try:
        st = obj.step
        if st is None:
            return None
        try:
            return (float(st[0]), float(st[1]), float(st[2]))
        except Exception:
            v = abs(float(st))
            return (v, v, v)
    except Exception:
        return None


def _voxel_step_scalar(step_xyz):
    try:
        vals = tuple(abs(float(v)) for v in step_xyz[:3])
    except Exception:
        return 1.0
    vals = tuple(v if v > 1e-12 else 0.0 for v in vals)
    nonzero = tuple(v for v in vals if v > 1e-12)
    if not nonzero:
        return 1.0
    if max(nonzero) - min(nonzero) < 1e-9:
        return float(nonzero[0])
    return float(sum(nonzero) / len(nonzero))


def _get_map_voxel_size_ang(vol):
    """
    Best effort read of voxel size in angstrom.
    """
    candidates = []

    try:
        if hasattr(vol, "data") and hasattr(vol.data, "grid_data") and vol.data.grid_data is not None:
            s = _try_get_step(vol.data.grid_data)
            if s:
                candidates.append(s)
    except Exception:
        pass

    try:
        if hasattr(vol, "grid_data") and vol.grid_data is not None:
            s = _try_get_step(vol.grid_data)
            if s:
                candidates.append(s)
    except Exception:
        pass

    try:
        if hasattr(vol, "data") and vol.data is not None:
            s = _try_get_step(vol.data)
            if s:
                candidates.append(s)
    except Exception:
        pass

    if not candidates:
        return 1.0

    return _voxel_step_scalar(candidates[0])


def _bounds_center_local(model_obj):
    """
    Only used as a fallback anchor.
    The deep fix is the explicit CALIB_SHIFT above.
    """
    try:
        model_obj.position = Place()
    except Exception:
        pass

    try:
        b = model_obj.bounds()
    except Exception:
        b = None

    if b is None:
        return np.array([0.0, 0.0, 0.0], dtype=float)

    try:
        c = b.center()
        return np.array([float(c[0]), float(c[1]), float(c[2])], dtype=float)
    except Exception:
        try:
            mn = b.xyz_min
            mx = b.xyz_max
            return np.array(
                [
                    0.5 * (mn[0] + mx[0]),
                    0.5 * (mn[1] + mx[1]),
                    0.5 * (mn[2] + mx[2]),
                ],
                dtype=float,
            )
        except Exception:
            return np.array([0.0, 0.0, 0.0], dtype=float)


def _bounds_size_local(model_obj):
    try:
        model_obj.position = Place()
    except Exception:
        pass
    try:
        b = model_obj.bounds()
    except Exception:
        b = None
    if b is None:
        return np.array([1.0, 1.0, 1.0], dtype=float)
    try:
        mn = np.array([float(v) for v in b.xyz_min], dtype=float)
        mx = np.array([float(v) for v in b.xyz_max], dtype=float)
        d = mx - mn
        if np.all(np.isfinite(d)):
            return np.abs(d)
    except Exception:
        pass
    return np.array([1.0, 1.0, 1.0], dtype=float)


def _long_axis_vector_local(model_obj):
    try:
        vertices = getattr(model_obj, "vertices", None)
        if vertices is not None and len(vertices) >= 3:
            va = np.array(vertices, dtype=float)
            center = va.mean(axis=0)
            dv = va - center
            cov = dv.T @ dv
            evals, evecs = np.linalg.eigh(cov)
            axis = evecs[:, int(np.argmax(evals))]
            return _safe_unit(axis)
    except Exception:
        pass

    size = _bounds_size_local(model_obj)
    axis = int(np.argmax(size))
    basis = np.eye(3, dtype=float)
    return basis[:, axis]


def _map_data_origin_local(vol):
    for owner in (getattr(vol, "data", None), getattr(vol, "grid_data", None)):
        if owner is None:
            continue
        o = getattr(owner, "origin", None)
        if o is None:
            continue
        try:
            return np.array([float(o[0]), float(o[1]), float(o[2])], dtype=float)
        except Exception:
            pass
    return None


def _zero_volume_origin(session, vol):
    if vol is None or not _is_volume_like(vol):
        return
    changed = False
    for owner in (getattr(vol, "data", None), getattr(vol, "grid_data", None)):
        if owner is None:
            continue
        try:
            if hasattr(owner, "set_origin"):
                owner.set_origin((0.0, 0.0, 0.0))
                changed = True
                continue
        except Exception:
            pass
        try:
            owner.origin = (0.0, 0.0, 0.0)
            changed = True
        except Exception:
            pass
    if changed:
        return
    ref = getattr(vol, "id_string", None)
    if ref:
        try:
            _run(session, f"volume #{ref} origin 0,0,0", log=False)
        except Exception:
            pass


def _shared_map_anchor_local(session, src_map):
    """
    Use the volume's geometric center in local coordinates for attachment.
    This keeps file-backed map placement consistent and avoids density-dependent
    anchor drift.
    """
    try:
        center = np.array(src_map.center(), dtype=float)
        if center.shape == (3,) and np.all(np.isfinite(center)):
            return center
    except Exception:
        pass

    probe = _copy_source_instance(session, src_map)
    if probe is None:
        return np.array([0.0, 0.0, 0.0], dtype=float)
    try:
        try:
            probe.position = Place()
        except Exception:
            pass

        return _bounds_center_local(probe)
    finally:
        try:
            session.models.close([probe])
        except Exception:
            pass


def _shared_source_anchor_local(session, src_model):
    if _is_volume_like(src_model):
        return _shared_map_anchor_local(session, src_model)

    if _is_glb_like_model(src_model):
        from .glb_anchor import volume_glb_anchor
        anchor = volume_glb_anchor(session, src_model)
        if anchor is not None:
            return anchor

    if _is_surface_like(src_model):
        probe = _copy_source_instance(session, src_model)
        if probe is not None:
            try:
                return _bounds_center_local(probe)
            finally:
                try:
                    session.models.close([probe])
                except Exception:
                    pass
        return _bounds_center_local(src_model)

    if _is_atomic_like(src_model):
        probe = _copy_source_instance(session, src_model)
        if probe is not None:
            try:
                return _bounds_center_local(probe)
            finally:
                try:
                    session.models.close([probe])
                except Exception:
                    pass
        return _bounds_center_local(src_model)

    return np.array([0.0, 0.0, 0.0], dtype=float)


def _parse_fixed_anchor(value):
    """
    Return a (3,) float array for a user-supplied fixed anchor, or None.

    The anchor is expressed in the source model's own local coordinates (the
    same frame the GLB file is stored in), not in STAR coordinates.
    """
    if value is None:
        return None
    try:
        anchor = np.array([float(v) for v in value], dtype=float).reshape((3,))
    except Exception:
        return None
    if not np.all(np.isfinite(anchor)):
        return None
    return anchor


def _calibration_rotation_matrix(rx_deg=CALIB_ROT_X_DEG, ry_deg=CALIB_ROT_Y_DEG, rz_deg=CALIB_ROT_Z_DEG):
    return (
        _rot_z(rz_deg)
        @ _rot_y(ry_deg)
        @ _rot_x(rx_deg)
    )


def _source_long_axis_local(session, src_model):
    probe = _copy_source_instance(session, src_model)
    if probe is None:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    try:
        axis = _long_axis_vector_local(probe)
    finally:
        try:
            session.models.close([probe])
        except Exception:
            pass
    return _safe_unit(axis)


def cbsubmap_impl(
    session,
    star_model_obj,
    map_model_id,
    close_source=True,
    show_result=True,
    rotate_xy_90=False,
    single_big_object=False,
    attach_diameter_scale=1.0,
    attach_pixel_scale=0.1,
    attach_z_offset_deg=0.0,
    attach_all_z_offset_deg=0.0,
    attach_vertical_shift=0.0,
    attach_x_movement=0.0,
    attach_auto_align_long_axis=False,
    attach_inout_flip=False,
    attach_updown_flip=False,
    attach_axis_rot_x_deg=CALIB_ROT_X_DEG,
    attach_axis_rot_y_deg=CALIB_ROT_Y_DEG,
    attach_axis_rot_z_deg=CALIB_ROT_Z_DEG,
    attach_local_adjust_matrix=None,
    attach_fixed_anchor=None,
):
    """
    Deep-fix placement pipeline

    T_world = T_particle × T_calibration

    T_particle comes from STAR row
    T_calibration is one fixed local correction for the source map
    """
    rows = _parse_star_rows_from_model(star_model_obj)

    src_map = _get_model_by_ref(session, map_model_id)
    if src_map is None:
        session.logger.error("cbsubmap cannot find map_model by that id")
        return None
    src_map = _resolve_attach_source_model(src_map)
    _zero_volume_origin(session, src_map)

    source_is_volume = _is_volume_like(src_map)
    source_is_atomic = _is_atomic_like(src_map)
    map_vox_ang = float(_get_map_voxel_size_ang(src_map)) if source_is_volume else 1.0
    if map_vox_ang < 1e-12:
        map_vox_ang = 1.0

    source_name = str(getattr(src_map, "name", "source")).strip() or "source"
    out_root = Model(f"{star_model_obj.name} <- {source_name}", session)
    out_root._cb_generated_attached = True
    out_root._cb_attach_source = False
    out_root._cb_attached_star_ref = getattr(star_model_obj, "id_string", None)
    out_root._cb_attached_source_ref = getattr(src_map, "id_string", None)
    try:
        from .cmd import _add_to_cb_map_group
        _add_to_cb_map_group(session, out_root)
    except Exception:
        session.models.add([out_root])

    # Keep the user-facing Y rotation separate from the fixed calibration.
    Rc = _calibration_rotation_matrix(
        rx_deg=float(attach_axis_rot_x_deg),
        ry_deg=0.0,
        rz_deg=float(attach_axis_rot_z_deg),
    )
    extra_local_y_deg = float(attach_axis_rot_y_deg)
    local_adjust = None
    if attach_local_adjust_matrix is not None:
        try:
            local_adjust = np.array(attach_local_adjust_matrix, dtype=float).reshape((3, 3))
        except Exception:
            local_adjust = None
    calib_shift = np.array([CALIB_SHIFT_X, CALIB_SHIFT_Y, CALIB_SHIFT_Z], dtype=float)
    # Optional user-chosen center (x, y, z in the source file's own coordinates:
    # the GLB/STL file's units, or Angstrom for a PDB/CIF). It replaces the
    # computed bounding-box center, and is the point that lands on each STAR
    # coordinate and the pivot for all rotations. It applies to every source
    # except maps (GLB, PDB/CIF, STL); maps keep their own grid center.
    fixed_anchor = _parse_fixed_anchor(attach_fixed_anchor)
    if fixed_anchor is not None and not source_is_volume:
        shared_anchor = fixed_anchor
        session.logger.info(
            f"cbsubmap using fixed center for {source_name} "
            f"({fixed_anchor[0]:.3f}, {fixed_anchor[1]:.3f}, {fixed_anchor[2]:.3f})"
        )
    else:
        if fixed_anchor is not None:
            session.logger.info("cbsubmap ignored the fixed center because the source is a map")
        shared_anchor = _shared_source_anchor_local(session, src_map)
    source_long_axis = _source_long_axis_local(session, src_map) if bool(attach_auto_align_long_axis) else None

    placed = 0
    places = []
    base_copy = None
    batch = None
    if single_big_object and Places is not None and source_long_axis is None:
        from .attachment_batch import matrices
        post = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) if rotate_xy_90 else np.eye(3)
        if attach_inout_flip:
            post = post @ np.diag([-1., -1., 1.])
        if abs(extra_local_y_deg) > 1e-12:
            post = post @ _rot_y(extra_local_y_deg)
        if local_adjust is not None:
            post = post @ local_adjust
        batch = matrices(rows, float(attach_diameter_scale), source_is_atomic and not source_is_volume,
                         PARTICLE_PIXEL_SIZE_SCALE_FOR_MAP, CALIB_SCALE, float(attach_z_offset_deg),
                         float(attach_all_z_offset_deg), Rc, post, shared_anchor + calib_shift,
                         float(attach_x_movement) if abs(float(attach_x_movement)) > 1e-12 else 0.,
                         float(attach_vertical_shift) if abs(float(attach_vertical_shift)) > 1e-12 else 0.,
                         report=session.logger.info)
    if batch is not None:
        base_copy = _copy_source_instance(session, src_map)
        if base_copy is None:
            raise RuntimeError("cbsubmap could not create an instance from the source model")
        _zero_volume_origin(session, base_copy)
        placed = len(batch)
    tube_ids = sorted({int(float(r.get("rlnHelicalTubeID", 0))) for r in rows})
    tube_index = {tid: i for i, tid in enumerate(tube_ids)}
    if batch is None and (abs(float(attach_z_offset_deg)) > 1e-12 or abs(float(attach_all_z_offset_deg)) > 1e-12):
        filament_axes = _star_filament_axes(rows, float(attach_diameter_scale))

    for i, r in enumerate(rows if batch is None else ()):
        try:
            particle_px_ang = float(r.get("rlnImagePixelSize", 1.0))
        except Exception:
            particle_px_ang = 1.0
        if particle_px_ang < 1e-12:
            particle_px_ang = 1.0

        try:
            center, has_world_center = _row_world_center(r)
        except Exception:
            continue

        if not has_world_center:
            center = np.array(
                [
                    center[0] * float(attach_diameter_scale),
                    center[1] * float(attach_diameter_scale),
                    center[2],
                ],
                dtype=float,
            )

        # Particle basis from STAR
        ex, ey, ez = _particle_axes_from_row(r)
        display_blue_axis = _safe_unit(ez)
        Rp = np.column_stack((ex, ey, ez))

        # Copy map
        if bool(single_big_object):
            if base_copy is None:
                base_copy = _copy_source_instance(session, src_map)
                if base_copy is None:
                    raise RuntimeError("cbsubmap could not create an instance from the source model")
                _zero_volume_origin(session, base_copy)
            mcopy = base_copy
        else:
            mcopy = _copy_source_instance(session, src_map)
            if mcopy is None:
                raise RuntimeError("cbsubmap could not create an instance from the source model")
            _zero_volume_origin(session, mcopy)

        # Place this source model's own geometric center on the STAR point.
        local_anchor = shared_anchor + calib_shift

        # Volume attachments should keep the same displayed size as the
        # original source map, so do not apply an extra scale factor here.
        effective_particle_px_ang = float(particle_px_ang) * float(PARTICLE_PIXEL_SIZE_SCALE_FOR_MAP)
        if effective_particle_px_ang < 1e-12:
            effective_particle_px_ang = float(particle_px_ang)
        if source_is_volume:
            base_scale = 1.0
        elif source_is_atomic:
            # Atomic structures are already in Angstrom coordinates.
            # STAR placement here is in STAR coordinate units (Angstrom / pixel_size),
            # so scale the atomic model into that same space.
            base_scale = 1.0 / float(effective_particle_px_ang)
        else:
            base_scale = 1.0
        scale = base_scale * float(CALIB_SCALE)
        if scale < 1e-12:
            scale = 1.0

        # Final world basis
        Rw = Rp @ Rc
        exw = _safe_unit(Rw[:, 0]) * scale
        eyw = _safe_unit(Rw[:, 1]) * scale
        ezw = _safe_unit(Rw[:, 2]) * scale
        if bool(rotate_xy_90):
            # +90 degrees in the local XY plane (about local Z).
            exw, eyw = eyw, -exw
        if bool(attach_inout_flip):
            exw, eyw = -exw, -eyw
        if abs(extra_local_y_deg) > 1e-12:
            By = np.column_stack((exw, eyw, ezw)) @ _rot_y(extra_local_y_deg)
            exw = By[:, 0]
            eyw = By[:, 1]
            ezw = By[:, 2]
        if local_adjust is not None:
            Ba = np.column_stack((exw, eyw, ezw)) @ local_adjust
            exw = Ba[:, 0]
            eyw = Ba[:, 1]
            ezw = Ba[:, 2]
        try:
            tid = int(float(r.get("rlnHelicalTubeID", 0)))
        except Exception:
            tid = 0
        line_idx = int(tube_index.get(tid, 0))
        per_line_z_offset = float(attach_z_offset_deg) * float(line_idx)
        all_z_offset = float(attach_all_z_offset_deg)
        total_z_offset = per_line_z_offset + all_z_offset
        if abs(total_z_offset) > 1e-12:
            Rmacro_z = _rotation_about_axis(filament_axes.get(i, display_blue_axis), total_z_offset)
            exw = Rmacro_z @ exw
            eyw = Rmacro_z @ eyw
            ezw = Rmacro_z @ ezw
        if source_long_axis is not None:
            current_long_world = _safe_unit(
                source_long_axis[0] * exw
                + source_long_axis[1] * eyw
                + source_long_axis[2] * ezw
            )
            target_long_world = -display_blue_axis if bool(attach_updown_flip) else display_blue_axis
            Ralign = _rotation_align_vector_to_vector(current_long_world, target_long_world)
            exw = Ralign @ exw
            eyw = Ralign @ eyw
            ezw = Ralign @ ezw

        # Make chosen local anchor land exactly on STAR point
        origin = (
            center
            - exw * float(local_anchor[0])
            - eyw * float(local_anchor[1])
            - ezw * float(local_anchor[2])
        )
        if abs(float(attach_x_movement)) > 1e-12:
            # Keep X movement on the fixed scene X axis so it stays horizontal
            # after view orient and is not affected by local Y/Z rotations.
            origin = origin + np.array([1.0, 0.0, 0.0], dtype=float) * float(attach_x_movement)
        if abs(float(attach_vertical_shift)) > 1e-12:
            origin = origin + _safe_unit(ezw) * float(attach_vertical_shift)

        place = Place(axes=(exw, eyw, ezw), origin=origin)

        if bool(single_big_object):
            places.append(place)
            placed += 1
            continue

        try:
            mcopy.name = f"Attached_t{tid}_{i}"
        except Exception:
            pass
        mcopy._cb_generated_attached = True
        mcopy._cb_attached_star_ref = getattr(star_model_obj, "id_string", None)
        mcopy._cb_attached_source_ref = getattr(src_map, "id_string", None)

        try:
            mcopy.position = place
        except Exception:
            try:
                mcopy.position = Place(origin=center)
            except Exception:
                pass

        session.models.add([mcopy], parent=out_root)
        placed += 1

    if bool(single_big_object) and base_copy is not None and placed:
        single_added = False
        if Places is not None:
            try:
                base_copy.positions = Places(places) if batch is None else Places(place_array=batch)
                base_copy.name = f"{source_name} placed on {star_model_obj.name}"
                base_copy._cb_generated_attached = True
                base_copy._cb_attached_star_ref = getattr(star_model_obj, "id_string", None)
                base_copy._cb_attached_source_ref = getattr(src_map, "id_string", None)
                session.models.add([base_copy], parent=out_root)
                single_added = True
            except Exception:
                single_added = False
        if not single_added:
            # Fallback if volume instancing is unavailable in current runtime.
            if batch is not None:
                places = (Place(matrix=m) for m in batch)
            session.models.close([out_root])
            out_root = Model(f"{star_model_obj.name} <- {source_name}", session)
            out_root._cb_generated_attached = True
            out_root._cb_attach_source = False
            try:
                from .cmd import _add_to_cb_map_group
                _add_to_cb_map_group(session, out_root)
            except Exception:
                session.models.add([out_root])
            for i, p in enumerate(places):
                mcopy = _copy_source_instance(session, src_map)
                if mcopy is None:
                    continue
                _zero_volume_origin(session, mcopy)
                try:
                    mcopy.name = f"Attached_fallback_{i}"
                except Exception:
                    pass
                mcopy._cb_generated_attached = True
                mcopy._cb_attached_star_ref = getattr(star_model_obj, "id_string", None)
                mcopy._cb_attached_source_ref = getattr(src_map, "id_string", None)
                try:
                    mcopy.position = p
                except Exception:
                    pass
                session.models.add([mcopy], parent=out_root)

    session.logger.info(
        f"cbsubmap placed {placed} maps under model {out_root.id_string}. "
        f"base calibration uses voxel match and explicit local calibration transform."
    )

    try:
        out_root.display = bool(show_result)
    except Exception:
        pass
    try:
        out_root.set_selected(True)
    except Exception:
        pass

    if close_source:
        try:
            session.models.close([star_model_obj])
        except Exception:
            pass

    if CLOSE_SOURCE_MAP:
        try:
            session.models.close([src_map])
        except Exception:
            pass

    return out_root
