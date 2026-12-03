"""Conservative per-instance 3-D exclusion for existing CiliaBuilder assembly bodies."""

import hashlib

import numpy as np
from scipy.spatial import cKDTree


def _bounds(drawing):
    from chimerax.geometry import Bounds
    if hasattr(drawing, "atoms"):
        # One envelope per placed structure, not one scene-wide atom tree.
        from chimerax.geometry.bounds import union_bounds, copies_bounding_box
        from chimerax.atomic import AtomicStructure
        if isinstance(drawing, AtomicStructure):
            drawing.update_graphics_if_needed()
        atoms = drawing.atoms
        coords, radii = atoms.coords, np.maximum(atoms.radii, atoms.default_radii)[:, None]
        boxes = [Bounds((coords-radii).min(0), (coords+radii).max(0))] if len(coords) else []

        def descendants(parent, frame):
            for child in parent.child_drawings():
                if hasattr(child, "clip_cap_owner"):
                    continue
                positions = frame * child.positions
                box = child.geometry_bounds()
                if box is not None and len(positions):
                    boxes.append(copies_bounding_box(box, positions))
                descendants(child, positions)

        from chimerax.geometry import Places
        descendants(drawing, Places())
        if boxes:
            yield drawing, union_bounds(boxes)
        return
    if hasattr(drawing, "xyz_bounds") and hasattr(drawing, "update_drawings"):
        drawing.update_drawings()
        if not any(s.vertices is not None and len(s.vertices) for s in drawing.surfaces):
            yield drawing, Bounds(*drawing.xyz_bounds())
            return
    v = drawing.vertices
    if v is not None and len(v):
        yield drawing, Bounds(v.min(0), v.max(0))
    for child in drawing.child_drawings():
        if not hasattr(child, "clip_cap_owner"):
            yield from _bounds(child)


class SceneObstacles:
    def __init__(self, model, *, index=True):
        self.groups = []
        self.signature = hashlib.sha256()
        models = model.session.models.list()
        roots = {m for m in models if getattr(m, "_cb_generated_attached", False)
                 or (m.parent is not model and (getattr(m, "_cb_membrane_cellpack", False)
                                                or getattr(m, "_cb_annular_packing", False)))}
        if len(model.get_scene_positions()) != 1:
            raise ValueError("Choose a single membrane placement for packing, not an instanced membrane.")
        inverse = model.scene_position.inverse()
        for root in models:
            if root not in roots or any(p in roots for p in root.drawing_lineage[:-1]):
                continue
            found = False
            for drawing, box in _bounds(root):
                matrix = (inverse * drawing.get_scene_positions(displayed_only=False)).array()
                if not len(matrix):
                    continue
                mid = (box.xyz_min + box.xyz_max)*.5
                half = (box.xyz_max - box.xyz_min)*.5
                centers = matrix[:, :, :3] @ mid + matrix[:, :, 3]
                halves = abs(matrix[:, :, :3]) @ half
                if not np.isfinite(centers).all() or not np.isfinite(halves).all():
                    raise ValueError(f"Invalid collision bounds for {root.name}.")
                found = True
                self.signature.update(centers.tobytes())
                self.signature.update(halves.tobytes())
                if index:
                    self.groups.append((cKDTree(centers), halves, np.linalg.norm(halves, axis=1).max()))
            if not found and getattr(root, "_cb_generated_attached", False):
                raise ValueError(f"No collision geometry for attachment {root.name}; packing was not applied.")

    def clear(self, points, radius):
        keep = np.ones(len(points), bool)
        reach = radius + .001
        for tree, halves, extent in self.groups:
            ids = np.flatnonzero(keep)
            for start in range(0, len(ids), 128):
                block = ids[start:start+128]
                counts = tree.query_ball_point(points[block], extent + reach, return_length=True)
                # Bound memory for extremely crowded scenes; when in doubt skip
                # the proposed site rather than dropping any obstacle.
                keep[block[counts > 256]] = False
                hit = (counts > 0) & (counts <= 256)
                block = block[hit]
                if len(block):
                    near = np.concatenate(tree.query_ball_point(points[block], extent + reach)).astype(int)
                    ids_near = np.repeat(block, counts[hit])
                    outside = np.maximum(abs(points[ids_near]-tree.data[near])-halves[near], 0)
                    keep[ids_near[np.einsum("ij,ij->i", outside, outside) <= reach*reach]] = False
        return keep

    def check_current(self, model):
        if SceneObstacles(model, index=False).signature.digest() != self.signature.digest():
            raise ValueError("Assembly obstacles changed during packing. Pack again to use their current positions.")
