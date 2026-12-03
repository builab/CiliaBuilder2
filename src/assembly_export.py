"""Export the displayed managed assembly, with all nested world-space instances."""

import os
import tempfile
import uuid
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .membrane_molstar import _write_ply
from .membrane_molstar_session import BLOCK_SIZE, InstanceMatrices, write_session_state


def _meshes(drawing, label):
    if not drawing.display or hasattr(drawing, "clip_cap_owner") or getattr(drawing, "_cb_attach_source", False):
        return
    label = f"{label} / {drawing.name}" if label else drawing.name
    if hasattr(drawing, "update_graphics_if_needed"):
        drawing.update_graphics_if_needed()
    if hasattr(drawing, "update_drawings") and hasattr(drawing, "image_shown"):
        drawing.update_drawings()
        if drawing.image_shown:
            raise ValueError(f"Switch {drawing.name} to a contour surface before exporting; "
                             "volume-rendered images are not triangle meshes.")
    faces = drawing.masked_triangles
    if faces is not None and len(faces):
        if faces.shape[1] != 3:
            raise ValueError(f"{label} is not a triangle mesh.")
        verts, normals = drawing.vertices, drawing.normals
        if normals is None:
            from chimerax.surface import calculate_vertex_normals
            normals = calculate_vertex_normals(verts, faces)
        transforms = drawing.get_scene_positions(displayed_only=True).array()
        colors = drawing.get_colors(displayed_only=True)
        vc = drawing.vertex_colors
        if len(transforms):
            if vc is not None or len(colors) == 1 or np.all(colors == colors[0]):
                yield label, (verts, normals, faces, vc), colors[0], transforms
            else:
                # Parent-major Cartesian product, local position varying fastest.
                palette, ids = np.unique(colors, axis=0, return_inverse=True)
                ids = np.tile(ids, len(transforms)//len(colors))
                for i, color in enumerate(palette):
                    yield label, (verts, normals, faces, vc), color, transforms[ids == i]
    for child in drawing.child_drawings():
        yield from _meshes(child, label)


def _blocks(poses):
    for start in range(0, len(poses), BLOCK_SIZE):
        block = poses[start:start+BLOCK_SIZE]
        if not np.isfinite(block).all() or np.any(abs(block) > np.finfo(np.float32).max):
            raise ValueError("Invalid world-space placement in assembly.")
        matrices = np.zeros((len(block), 4, 4))
        matrices[:, :3], matrices[:, 3, 3] = block, 1
        yield matrices.transpose(0, 2, 1).reshape((-1, 16))


def export_assembly(session, filename):
    path = Path(filename).expanduser().resolve()
    suffix = path.suffix.lower()
    if suffix not in (".glb", ".molx"):
        raise ValueError("Choose a .molx or .glb filename.")
    roots = [m for m in session.models.list() if getattr(m, "_cb_root", False)]
    drawings = (mesh for root in roots for mesh in _meshes(root, ""))
    entities = []
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".assembly-", delete=False) as f:
        temporary = Path(f.name)
    try:
        if suffix == ".glb":
            from .assembly_glb import write_glb
            total = write_glb(temporary, drawings, _blocks)
        else:
            with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
                for label, geometry, color, poses in drawings:
                    asset_id = uuid.uuid4().hex
                    _write_ply(archive, f"assets/{asset_id}", *geometry)
                    vc = geometry[3]
                    alpha = color[3] if vc is None else vc[0,3] if np.all(vc[:,3] == vc[0,3]) else 255
                    entities.append(dict(asset_id=asset_id, file=f"mesh_{len(entities)+1}.ply", label=label,
                                         color=color, alpha=float(alpha)/255, vertex_colors=vc is not None, count=len(poses),
                                         matrices=InstanceMatrices(_blocks(poses))))
                if not entities:
                    raise ValueError("No displayed CiliaBuilder2 assembly geometry to export.")
                write_session_state(archive, "CiliaBuilder2 assembly", entities, assembly=True)
                total = sum(e["count"] for e in entities)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return total


def choose_export(tool):
    from Qt.QtWidgets import QFileDialog, QMessageBox
    parent = tool.tool_window.ui_area
    path, selected = QFileDialog.getSaveFileName(parent, "Export displayed assembly", "cilia-assembly",
                                 "Mol* Viewer session (*.molx);;glTF binary assembly (*.glb)")
    if path:
        if not Path(path).suffix:
            path += ".glb" if "*.glb" in selected else ".molx"
        try:
            count = export_assembly(tool.session, path)
            tool.session.logger.info(f"Exported {count:,} mesh instances to {path}")
        except Exception as error:
            QMessageBox.warning(parent, "Assembly export", str(error))
