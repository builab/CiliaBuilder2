"""Flatten one local STL/GLB ingredient, keeping the complete instanced mesh."""

from pathlib import Path

import numpy as np

from .orientation import rotation_align_vector_to_vector


def mesh_path(path):
    return str(path).lower().removesuffix(".gz").endswith((".stl", ".glb"))


def load_mesh(session, entry):
    from chimerax.surface import calculate_vertex_normals
    path = Path(entry["file_path"]).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Ingredient mesh not found: {path}")
    models, _ = session.open_command.open_data(str(path))
    try:
        roots = [m for m in models if m.parent not in models]
        vertices, faces, nv, nt = [], [], 0, 0
        for root in roots:
            for draw in root.all_drawings():
                v, t = draw.vertices, draw.triangles
                if v is None or t is None or not len(t) or t.shape[1] != 3:
                    continue
                poses = draw.get_scene_positions()
                if nv+len(poses)*len(v) > 50000 or nt+len(poses)*len(t) > 100000:
                    raise ValueError("Simplify the whole ingredient to at most 50,000 vertices and 100,000 triangles.")
                for pose in poses:
                    vertices.append(pose.transform_points(v.astype(float)))
                    faces.append((t[:, ::-1] if np.linalg.det(pose.matrix[:, :3]) < 0 else t) + nv)
                    nv += len(v)
                    nt += len(t)
        if not vertices:
            raise ValueError(f"No triangles in ingredient mesh: {path.name}")
        v, t = np.concatenate(vertices), np.ascontiguousarray(np.concatenate(faces), np.int32)
        if not np.isfinite(v).all() or np.ptp(v, axis=0).max() > 600:
            raise ValueError("Invalid mesh coordinates or ingredient larger than 600 Angstroms.")
        axis = entry["axis"]
        direction = np.eye(3)["XYZ".index(axis[-1])] * (-1 if axis.startswith("-") else 1)
        v = v @ rotation_align_vector_to_vector(direction, (0,0,1)).T
        center = (v.min(0)+v.max(0))*.5
        if entry["kind"] == "lipid":
            center[2] = v[:,2].max()
        v = np.ascontiguousarray(v-center, np.float32)
        from .membrane_protein import validate_protein
        template = dict(template_kind="ingredient-mesh", kind=entry["kind"], source="file",
                    file_path=entry["file_path"], residue_name=entry.get("residue_name", ""), pdb_id="", axis=axis,
                    representation="local triangle mesh; complete ingredient",
                    vertices=v.tolist(), normals=calculate_vertex_normals(v,t).tolist(), triangles=t.tolist(),
                    radius=float(np.linalg.norm(v.astype(float), axis=1).max()),
                    footprint_radius=float(np.linalg.norm(v[:,:2].astype(float), axis=1).max()))
        validate_protein(template)
        return template
    finally:
        for model in models:
            if not model.deleted:
                model.delete()
