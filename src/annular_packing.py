"""Independent cellPACK-inspired volume packing outside a filament envelope."""

import copy
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .membrane_cellpack import mesh_digest, MAX_PROTEIN_TRIANGLES
from .membrane_collision import ProteinMesh
from .membrane_protein import fetch_protein, load_protein_file, protein_identity, validate_protein, instance_matrices
from .membrane_recipe import GrowingSites, group_protein

PACKING_KEY = "annular_packing"
MAX_PARTICLES = 100000
SCHEMA = "ciliabuilder_annular_packing_v1"


def rigid_scene(model):
    matrix = np.asarray(model.scene_position.matrix, float)
    rotation = matrix[:, :3]
    if (not np.isfinite(matrix).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        raise ValueError("Annular packing requires rigid membrane/STAR transforms (no scaling).")
    return matrix


def cavity_mesh(model):
    """Close the real inner leaflet at its open end rings, not the shell volume."""
    mask = getattr(model, "_cb_membrane_inner_faces", None)
    if mask is None or not np.any(mask):
        raise ValueError("Rebuild/reload the membrane to initialize its inner surface.")
    faces = np.asarray(model.triangles[mask], np.int32)[:, ::-1].copy()
    used, inverse = np.unique(faces, return_inverse=True)
    vertices = np.array(model.vertices[used], np.float32)
    faces = inverse.reshape((-1, 3))
    edges = faces[:, ((0, 1), (1, 2), (2, 0))].reshape((-1, 2))
    _, ids, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    boundary = edges[counts[ids] == 1]
    links = dict(boundary.tolist())
    if len(links) != len(boundary):
        raise ValueError("The inner membrane has a branched boundary; rebuild it before filling.")
    caps = []
    while links:
        first = next(iter(links))
        loop, point = [], first
        while point in links:
            loop.append(point)
            point = links.pop(point)
        if point != first or len(loop) < 3:
            raise ValueError("The inner membrane has an open boundary chain.")
        center = len(vertices)
        vertices = np.vstack((vertices, vertices[loop].mean(0)))
        caps.extend((loop[(i+1) % len(loop)], a, center) for i, a in enumerate(loop))
    if caps:
        faces = np.vstack((faces, caps))
    return ProteinMesh(vertices, faces)


def filament_envelope(model, star, filament_radius):
    """Conservative coaxial cylinder enclosing STAR tubes and all their attachments.

    STAR glyphs are deliberately excluded. Attachment drawing boxes are evaluated
    per instance (including hidden copies), never as one large scene-wide box.
    """
    from .cmd import _row_world_center
    radius = float(filament_radius)
    rows = getattr(star, "_cb_star_rows", None)
    if not rows or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Select an outer-filament STAR and a positive filament radius.")
    rigid_scene(model)
    rigid_scene(star)
    inverse = model.scene_position.inverse()
    state = model._cb_membrane_state
    center = np.asarray(state["center"], float)
    axis = np.asarray(state["axis"], float)
    axis /= np.linalg.norm(axis)

    def radial(points):
        delta = np.asarray(points) - center
        return np.linalg.norm(delta - np.outer(delta @ axis, axis), axis=1)

    points = np.asarray([_row_world_center(row) for row in rows], float)
    points = (inverse * star.scene_position).transform_points(points)
    if not np.isfinite(points).all():
        raise ValueError("Invalid filament coordinates.")
    extent = float(radial(points).max()) + radius
    roots = [m for m in model.session.models.list()
             if getattr(m, "_cb_generated_attached", False)
             and (getattr(m, "_cb_attachment_star_ref", None)
                  or getattr(m, "_cb_attached_star_ref", None)) == star.id_string]
    signature = []
    for root in roots:
        stack, seen = [root], set()
        while stack:
            drawing = stack.pop()
            if id(drawing) in seen:
                continue
            seen.add(id(drawing))
            stack.extend(drawing.child_drawings())
            vertices = drawing.vertices
            if vertices is None or not len(vertices):
                continue
            lo, hi = vertices.min(0), vertices.max(0)
            corners = np.asarray([[x, y, z] for x in (lo[0], hi[0])
                                  for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            positions = drawing.get_scene_positions(displayed_only=False)
            for place in positions:
                local = (inverse * place).transform_points(corners)
                extent = max(extent, float(radial(local).max()))
            signature.append((str(root.id_string), len(positions)))
    return {"radius": extent, "filament_radius": radius, "star_name": str(star.name),
            "attachment_instances": sum(n for _, n in signature),
            "method": "coaxial envelope of STAR lines plus per-instance attachment boxes"}


def validate_recipe(recipe):
    if not isinstance(recipe, list) or not 1 <= len(recipe) <= 20:
        raise ValueError("Choose 1-20 filler ingredients.")
    result = copy.deepcopy(recipe)
    total = 0
    for row in result:
        if row.get("kind") not in ("bead", "protein"):
            raise ValueError("Filler type must be bead or protein.")
        count = int(row["count"])
        radius = float(row["radius"])
        if count != row["count"] or not 0 <= count <= MAX_PARTICLES:
            raise ValueError("Filler counts must be integers between 0 and 100,000.")
        if not math.isfinite(radius) or not 0 < radius <= 10000:
            raise ValueError("Bead radius must be positive and at most 10,000 A.")
        if row["kind"] == "protein" and count:
            identity = protein_identity(row)
            if row.get("source") != "file":
                row["pdb_id"] = identity
        row["label"] = str(row.get("label", row["kind"]))
        total += count
    if not 1 <= total <= MAX_PARTICLES:
        raise ValueError("Request 1-100,000 filler particles in total.")
    return result


def prepare_templates(session, recipe, saved=None):
    templates = {}
    for row in validate_recipe(recipe):
        if row["kind"] != "protein" or not row["count"]:
            continue
        key = protein_identity(row)
        if key not in templates:
            template = (saved or {}).get(key)
            if template is None:
                template = (load_protein_file(session, dict(row, axis="Z")) if row.get("source") == "file"
                            else fetch_protein(session, key))
            validate_protein(template)
            if protein_identity(template) != key:
                raise ValueError("PDB template does not match the requested ID.")
            templates[key] = copy.deepcopy(template)
    return templates


class AnnularPacker:
    """Seeded 3-D rejection/contact-front packing, with conservative sphere exclusion."""

    def __init__(self, model, star, recipe, templates=None, filament_radius=125., seed=1):
        self.recipe = validate_recipe(recipe)
        self.seed = int(seed)
        if not 0 <= self.seed <= 2147483647:
            raise ValueError("Seed must be between 0 and 2147483647.")
        self.model, self.star = model, star
        self.envelope = filament_envelope(model, star, filament_radius)
        self.mesh = cavity_mesh(model)
        self.digest = mesh_digest(model)
        self.scene = rigid_scene(model).copy()
        self.star_scene = rigid_scene(star).copy()
        self.star_rows = copy.deepcopy(star._cb_star_rows)
        self.surface_packing = model._cb_membrane_state.get("cellpack_packing")
        from .packing_obstacles import SceneObstacles
        self.assembly_obstacles = SceneObstacles(model)
        state = model._cb_membrane_state
        self.center = np.asarray(state["center"], float)
        self.axis = np.asarray(state["axis"], float)
        self.axis /= np.linalg.norm(self.axis)
        self.rng = np.random.default_rng(self.seed)
        self.templates = copy.deepcopy(templates or {})
        self.groups, self.sites = [], []
        triangles = 0
        for i, row in enumerate(self.recipe):
            if not row["count"]:
                continue
            key = protein_identity(row) if row["kind"] == "protein" else None
            template = self.templates.get(key)
            if row["kind"] == "protein":
                validate_protein(template)
                if protein_identity(template) != key:
                    raise ValueError("PDB template ID mismatch.")
                triangles += row["count"] * len(template["triangles"])
            radius = float(template["radius"]) if template else row["radius"]
            self.groups.append(dict(label=row["label"], suffix=f"filler_{i}", role=row["kind"],
                                    radius=radius, requested_count=row["count"], positions=[], normals=[], spins=[],
                                    template_key=key,
                                    color=[70, 165, 235, 255] if template else [235, 196, 98, 255]))
            self.sites.append(GrowingSites(row["count"]))
        if triangles > MAX_PROTEIN_TRIANGLES:
            raise ValueError("Requested protein copies exceed 10 million rendered triangles; reduce their counts.")
        self.templates = {g["template_key"]: self.templates[g["template_key"]]
                          for g in self.groups if g["template_key"]}
        self.obstacles = []
        for group in (self.surface_packing or {}).get("groups", []):
            if group["positions"]:
                template = group_protein(self.surface_packing, group)
                # Molecular lipids may be anchored at one end. Measure the full
                # displayed template around that origin rather than its footprint.
                r = (float(np.linalg.norm(template["vertices"], axis=1).max())
                     if template else float(group["radius"]))
                self.obstacles.append((cKDTree(group["positions"]), r))
        self.count = sum(g["requested_count"] for g in self.groups)
        self.placed_count = 0
        self.cancelled = self.done = False
        self._iterator = self._pack()

    def boundary_clear(self, points, radius):
        delta = points - self.center
        radial = np.linalg.norm(delta - np.outer(delta @ self.axis, self.axis), axis=1)
        keep = radial >= self.envelope["radius"] + radius + self.mesh.tolerance
        ids = np.flatnonzero(keep)
        keep[ids] &= self.mesh.inside(points[ids])
        ids = np.flatnonzero(keep)
        if len(ids):
            keep[ids] &= self.mesh.distances(points[ids])[:, 0] >= radius + self.mesh.tolerance
        keep[keep] &= self.assembly_obstacles.clear(points[keep], radius)
        return keep

    def _pack(self):
        low, high = self.mesh.bounds
        # Place larger ingredients first, leaving small ones to fill residual gaps.
        order = sorted(range(len(self.groups)), key=lambda i: -self.groups[i]["radius"])
        for index in order:
            group, sites = self.groups[index], self.sites[index]
            radius, target = group["radius"], group["requested_count"]
            empty = 0
            for _ in range(max(64, min(1600, target * 2))):
                if sites.count >= target or empty >= 32:
                    break
                points = self.rng.uniform(low, high, (256, 3))
                if sites.count:
                    n = 192
                    anchors = self.rng.integers(sites.count, size=n)
                    directions = self.rng.normal(size=(n, 3))
                    directions /= np.linalg.norm(directions, axis=1)[:, None]
                    points[:n] = sites.points[anchors] + directions * (2.001 * radius)
                points = points[self.boundary_clear(points, radius)]
                for tree, other_radius in self.obstacles:
                    points = points[tree.query(points)[0] >= radius + other_radius + .001]
                for other, spec in zip(self.sites, self.groups):
                    if other.count:
                        points = points[other.query(points)[0] >= radius + spec["radius"] + .001]
                accepted = []
                for point in points:
                    if accepted and np.any(np.linalg.norm(np.asarray(accepted)-point, axis=1) < 2*radius+.001):
                        continue
                    accepted.append(point)
                    if sites.count + len(accepted) >= target:
                        break
                if accepted:
                    sites.add(accepted, np.zeros((len(accepted), 3)))
                    self.placed_count += len(accepted)
                    empty = 0
                else:
                    empty += 1
                yield
            positions = sites.points[:sites.count]
            directions = self.rng.normal(size=(sites.count, 3))
            directions /= np.linalg.norm(directions, axis=1)[:, None]
            group.update(positions=positions.tolist(), normals=directions.tolist(),
                         spins=self.rng.uniform(-np.pi, np.pi, sites.count).tolist())

    def step(self):
        if self.cancelled:
            raise ValueError("Packing was cancelled.")
        if not self.done:
            try:
                next(self._iterator)
            except StopIteration:
                self.done = True
        return self.done

    def cancel(self):
        self.cancelled = True
        self._iterator.close()

    def check_targets(self):
        live = self.model.session.models.list()
        if self.model not in live or self.star not in live:
            raise ValueError("Membrane or filament STAR was closed; packing was not applied.")
        if (mesh_digest(self.model) != self.digest
                or not np.array_equal(rigid_scene(self.model), self.scene)
                or not np.array_equal(rigid_scene(self.star), self.star_scene)
                or self.star._cb_star_rows != self.star_rows
                or self.model._cb_membrane_state.get("cellpack_packing") is not self.surface_packing
                or filament_envelope(self.model, self.star, self.envelope["filament_radius"]) != self.envelope):
            raise ValueError("Packing boundaries changed; run filling again.")

    def result(self):
        if not self.done or self.cancelled:
            raise ValueError("Packing is incomplete or cancelled.")
        self.assembly_obstacles.check_current(self.model)
        if not self.placed_count:
            raise ValueError("No filler fits. Check the chosen STAR, filament radius, membrane radius and particle size.")
        result = dict(schema=SCHEMA, mesh_digest=self.digest, seed=self.seed, recipe=self.recipe,
                      templates=self.templates, groups=self.groups, envelope=self.envelope,
                      requested_count=self.count, placed_count=self.placed_count,
                      collision_method="enclosing spheres; real inner-leaflet boundary; coaxial filament envelope")
        validate_result(result)
        return copy.deepcopy(result)


def validate_result(result):
    if not isinstance(result, dict) or result.get("schema") != SCHEMA:
        raise ValueError("Invalid annular packing result.")
    recipe = [r for r in validate_recipe(result.get("recipe")) if r["count"]]
    groups = result.get("groups", [])
    if len(groups) != len(recipe):
        raise ValueError("Filler groups do not match the recipe.")
    envelope = result.get("envelope", {})
    if (not 0 <= int(result.get("seed", -1)) <= 2147483647
            or not isinstance(result.get("mesh_digest"), str)
            or any(not math.isfinite(float(envelope.get(k, 0))) or float(envelope.get(k, 0)) <= 0
                   for k in ("radius", "filament_radius"))):
        raise ValueError("Invalid filler seed, membrane digest or filament envelope.")
    count = requested = triangles = 0
    for row, group in zip(recipe, groups):
        points = np.asarray(group["positions"], float)
        normals = np.asarray(group["normals"], float)
        if points.shape == (0,):
            points = points.reshape((0, 3))
        if normals.shape == (0,):
            normals = normals.reshape((0, 3))
        spins = np.asarray(group["spins"], float)
        radius = float(group["radius"])
        if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                or normals.shape != points.shape or not np.isfinite(normals).all()
                or spins.shape != (len(points),) or not np.isfinite(spins).all()
                or not np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-6)
                or not 0 <= len(points) <= row["count"] or group["requested_count"] != row["count"]
                or not math.isfinite(radius) or radius <= 0):
            raise ValueError("Invalid filler coordinates/counts/rotations.")
        color = group.get("color", [])
        if len(color) != 4 or any(not isinstance(c, int) or not 0 <= c <= 255 for c in color):
            raise ValueError("Invalid filler color.")
        key = group.get("template_key")
        if row["kind"] == "protein":
            template = result["templates"].get(key)
            validate_protein(template)
            if key != protein_identity(row) or protein_identity(template) != key or radius != template["radius"]:
                raise ValueError("Filler PDB template/radius mismatch.")
            triangles += len(points) * len(template["triangles"])
        elif key is not None or radius != row["radius"]:
            raise ValueError("Filler bead radius mismatch.")
        count += len(points)
        requested += row["count"]
    if (not 1 <= count <= requested <= MAX_PARTICLES or count != result["placed_count"]
            or requested != result["requested_count"] or triangles > MAX_PROTEIN_TRIANGLES):
        raise ValueError("Invalid filler total or rendering budget.")
    return groups


def clear_packing(model):
    children = [c for c in model.child_models() if getattr(c, "_cb_annular_packing", False)]
    model.session.models.close(children)
    model._cb_membrane_state.pop(PACKING_KEY, None)


def restore_packing(model, result):
    from chimerax.core.models import Model, Surface
    from chimerax.geometry import Places
    from chimerax.surface import sphere_geometry
    groups = validate_result(result)
    if result["mesh_digest"] != mesh_digest(model):
        raise ValueError("Membrane changed. Repack its annular filler.")
    root = Model("cellPACK-style annular filler", model.session)
    root._cb_annular_packing = True
    root._cb_attach_source = False
    try:
        geometry = sphere_geometry(80)
        for group in groups:
            if not group["positions"]:
                continue
            surface = Surface(group["label"], model.session)
            root.add([surface])
            surface._cb_attach_source = False
            key = group["template_key"]
            if key:
                surface.set_geometry(*validate_protein(result["templates"][key]))
                surface.positions = Places(place_array=instance_matrices(
                    group["positions"], group["normals"], group["spins"]))
            else:
                surface.set_geometry(geometry[0]*group["radius"], *geometry[1:])
                surface.positions = Places(shift_and_scale=np.column_stack(
                    (group["positions"], np.ones(len(group["positions"])))).astype(np.float32))
            surface.color = tuple(group["color"])
            surface.allow_clipping = model.allow_clipping
        model.add([root])
        old = [c for c in model.child_models() if c is not root and getattr(c, "_cb_annular_packing", False)]
        model.session.models.close(old)
        model._cb_membrane_state[PACKING_KEY] = copy.deepcopy(result)
    except Exception:
        root.delete()
        raise
    return root


def apply_result(tool, model, result):
    if model not in tool.session.models.list():
        raise ValueError("The target membrane was closed.")
    before = tool._begin_history_action()
    restore_packing(model, result)
    tool._commit_history_action(before)


def export_molstar(model, result, path):
    from .membrane_molstar_session import export_session
    groups = validate_result(result)
    if model not in model.session.models.list() or result["mesh_digest"] != mesh_digest(model):
        raise ValueError("Membrane changed or closed. Repack before exporting.")
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".molx":
        raise ValueError("Use a .molx filename for Mol* Viewer.")
    # The existing writer accepts shared templates plus normal/spin placements.
    # Adapt only at the export boundary; never change surface-packing validation.
    adapter = dict(result, algorithm_version=4)
    return export_session(model, adapter, groups, rigid_scene(model), path)
