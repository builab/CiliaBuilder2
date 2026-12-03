"""Export saved membrane particles to native Mol* sessions or Mesoscale ZIPs."""

import io
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .membrane_cellpack import mesh_digest, validate_result
from .membrane_protein import instance_matrices

BLOCK_SIZE = 4096


def _write_ply(archive, name, vertices, normals, triangles, colors=None):
    # The Explorer's generic loader reads PLY as text, not binary PLY.
    with archive.open(name, "w") as raw, io.TextIOWrapper(raw, encoding="ascii", newline="\n") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(f"element vertex {len(vertices)}\n")
        for field in ("x", "y", "z", "nx", "ny", "nz"):
            stream.write(f"property float {field}\n")
        if colors is not None:
            for field in ("red", "green", "blue"):
                stream.write(f"property uchar {field}\n")
        stream.write(f"element face {len(triangles)}\n")
        stream.write("property list uchar int vertex_indices\nend_header\n")
        if colors is None:
            np.savetxt(stream, np.column_stack((vertices, normals)), fmt="%.9g")
        else:
            np.savetxt(stream, np.column_stack((vertices, normals, colors[:, :3])), fmt=["%.9g"]*6 + ["%d"]*3)
        np.savetxt(stream, np.column_stack((np.full(len(triangles), 3), triangles)), fmt="%d")


def _write_instances(archive, name, group, scene, molecular):
    from scipy.spatial.transform import Rotation

    count = len(group["positions"])
    with archive.open(name, "w") as stream:
        for start in range(0, count, BLOCK_SIZE):
            positions = np.asarray(group["positions"][start:start + BLOCK_SIZE], dtype=float)
            world = positions @ scene[:, :3].T + scene[:, 3]
            if not np.isfinite(world).all() or np.any(np.abs(world) > np.finfo(np.float32).max):
                raise ValueError("Packed coordinates exceed the Mol* Float32 export range.")
            stream.write(world.astype("<f4").tobytes())
        for start in range(0, count, BLOCK_SIZE):
            stop = min(count, start + BLOCK_SIZE)
            if molecular:
                spins = group.get("spins")
                matrices = instance_matrices(group["positions"][start:stop], group["normals"][start:stop],
                                             spins[start:stop] if spins is not None else None)
                rotations = scene[:, :3] @ matrices[:, :, :3]
            else:
                # Preview beads are translated spheres, not normal-oriented meshes.
                rotations = np.broadcast_to(scene[:, :3], (stop-start, 3, 3)).copy()
            quaternions = Rotation.from_matrix(rotations).as_quat()  # Mol* expects XYZW.
            stream.write(quaternions.astype("<f4").tobytes())
    return {
        "positions": {"data": {"file": name, "view": {"byteOffset": 0, "byteLength": count*12}},
                      "type": {"kind": "Array", "type": "Float32"}},
        "rotations": {"variant": "quaternion",
                      "data": {"file": name, "view": {"byteOffset": count*12, "byteLength": count*16}},
                      "type": {"kind": "Array", "type": "Float32"}},
    }


def export_membrane_molstar(tool, model, result, path):
    """Serialize the stored packing only; never repack, fetch sources or edit the scene."""
    from chimerax.surface import sphere_geometry
    from .membrane_molecule import validate_template
    from .membrane_recipe import drawing_template

    groups = validate_result(result)
    if model not in tool.session.models.list() or result.get("mesh_digest") != mesh_digest(model):
        raise ValueError("Membrane changed or closed. Pack it again before exporting.")
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() not in (".zip", ".molx"):
        raise ValueError("Choose .molx for Mol* Viewer or .zip for Mol* Mesoscale Explorer.")
    scene = np.asarray(model.scene_position.matrix, dtype=float)
    if (scene.shape != (3, 4) or not np.isfinite(scene).all()
            or not np.allclose(scene[:, :3].T @ scene[:, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(scene[:, :3]), 1., atol=1e-6, rtol=0)):
        raise ValueError("Mol* packing export requires a rigid membrane scene transform (no scale or reflection).")

    if path.suffix.lower() == ".molx":
        from .membrane_molstar_session import export_session
        return export_session(model, result, groups, scene, path)

    categories = {"lipid": "Lipids", "protein": "Proteins", "other": "Other particles"}
    manifest = {
        "label": str(model.name),
        "description": "CiliaBuilder2 saved membrane packing. Independent cellPACK-inspired implementation.",
        "roots": [{"id": "membrane", "label": str(model.name), "children": []}],
        "entities": [],
        "ciliabuilder": {"schema": "membrane_molstar_v1", "units": "angstrom",
                         "particle_count": result["placed_count"], "scene_transform": scene.tolist()},
    }
    used_categories = set()
    vertices, normals, triangles = sphere_geometry(80)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".molstar-", suffix=".zip", dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for index, group in enumerate(groups):
                if not group["positions"]:
                    continue
                name = f"ingredient_{index + 1}"
                mesh_path, data_path = f"meshes/{name}.ply", f"placements/{name}.bin"
                template = drawing_template(result, group)
                geometry = (validate_template(template) if template is not None else
                            (vertices * group["radius"], normals, triangles))
                _write_ply(archive, mesh_path, *geometry)
                instances = _write_instances(archive, data_path, group, scene, template is not None)
                category = group["role"] if group["role"] in categories else "other"
                used_categories.add(category)
                manifest["entities"].append({
                    "file": mesh_path, "label": group["label"], "color": group["color"][:3],
                    "description": f"{len(group['positions']):,} saved particles; surface mesh, not atomic coordinates.",
                    "groups": [{"id": category, "root": "membrane"}], "instances": instances,
                    "sizeFactor": 1,
                })
            manifest["roots"][0]["children"] = [
                {"id": key, "root": "membrane", "label": label, "children": []}
                for key, label in categories.items() if key in used_categories]
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=True, allow_nan=False))
            archive.writestr("README.txt", (
                "Open this ZIP using Open > File(s) > Load at https://molstar.org/me/viewer/\n"
                "This is a Mol* Mesoscale Explorer manifest package, not APR/CPR or a .molx session.\n"
                "Each ingredient mesh is stored once; coordinates are Angstroms, rotations are XYZW quaternions.\n"
                "Protein, molecular-lipid and bead shapes come from the saved packing; no sources are fetched.\n"
                "Only particles are exported, not the smooth membrane guide or other scene models.\n"
                "RGB ingredient colors are preserved; opacity, camera, lighting, visibility and clipping are not.\n"
                "This is surface geometry, not an atom-selectable molecular structure or simulation input.\n"
                "The packing is unchanged. Rendering speed still depends on instance/triangle counts.\n"
                "After importing, use the Explorer's Session Download to save a native .molx session.\n"
                "Independent cellPACK-inspired implementation; Johnson et al. (2015), doi:10.1038/nmeth.3204.\n"
            ))
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return {"path": str(path), "particle_count": result["placed_count"],
            "ingredient_count": len(manifest["entities"])}
