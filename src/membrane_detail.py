"""Fit shared protein drawing detail to a triangle budget without resizing proteins."""

import numpy as np


def reduced_mesh(template, target, displacement=None):
    """Cluster nearby vertices, retaining winding and averaged surface normals."""
    v, n, t = (np.asarray(template[k]) for k in ("vertices", "normals", "triangles"))
    if len(t) <= target:
        return None
    origin = v.min(axis=0)
    step = max(np.ptp(v, axis=0)) / np.sqrt(target)
    for _ in range(36):
        _, ids = np.unique(np.floor((v-origin)/step).astype(int), axis=0, return_inverse=True)
        ids = ids.reshape(-1)
        faces = ids[t]
        a, b, c = faces.T
        faces = faces[(a != b) & (b != c) & (a != c)]
        if len(faces):
            _, keep = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
            faces = faces[np.sort(keep)]
        if 4 <= len(faces) <= target:
            count = np.bincount(ids)
            vertices = np.column_stack([np.bincount(ids, x) for x in v.T]) / count[:, None]
            if displacement is not None:
                # Every reduced triangle comes from an original face. Its points
                # move at most the largest displacement of a clustered vertex.
                displacement.append(float(np.linalg.norm(vertices[ids]-v, axis=1).max()))
            normals = np.column_stack([np.bincount(ids, x) for x in n.T])
            normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-20)
            return dict(vertices=vertices.tolist(), normals=normals.tolist(), triangles=faces.tolist())
        if len(faces) < 4:
            break
        step *= 1.2
    return None


def budget_meshes(groups, templates, quotas, budget, padding=None):
    protein = {}
    for i, _, q in quotas:
        key = groups[i]["template_key"]
        if groups[i]["role"] == "protein":
            protein[key] = protein.get(key, 0) + q
    full = sum(q * len(templates[k]["triangles"]) for k, q in protein.items())
    meshes = {}
    if full and full > budget:
        share = budget / full
        for k, q in protein.items():
            if q:
                moved = []
                mesh = reduced_mesh(templates[k], max(128, int(share * len(templates[k]["triangles"]))), moved)
                if mesh is not None:
                    meshes[k] = mesh
                    if padding is not None:
                        padding[k] = moved[0]
    total = sum(q * len(meshes.get(k, templates[k])["triangles"]) for k, q in protein.items())
    return meshes, total
