"""Native, instanced Mol* Viewer sessions using only core state transforms."""

import io
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .membrane_protein import instance_matrices

BLOCK_SIZE = 4096


class InstanceMatrices:
    """Stream matrix blocks into JSON instead of retaining every matrix twice."""

    def __init__(self, blocks):
        self.blocks = blocks


def _write_json(stream, value):
    if isinstance(value, InstanceMatrices):
        stream.write("[")
        first = True
        for block in value.blocks:
            if not len(block):
                continue
            if not first:
                stream.write(",")
            stream.write(json.dumps(block.tolist(), separators=(",", ":"), allow_nan=False)[1:-1])
            first = False
        stream.write("]")
    elif isinstance(value, dict):
        stream.write("{")
        for index, (key, item) in enumerate(value.items()):
            if index:
                stream.write(",")
            stream.write(json.dumps(key) + ":")
            _write_json(stream, item)
        stream.write("}")
    elif isinstance(value, list):
        stream.write("[")
        for index, item in enumerate(value):
            if index:
                stream.write(",")
            _write_json(stream, item)
        stream.write("]")
    else:
        stream.write(json.dumps(value, ensure_ascii=True, allow_nan=False))


def _matrix_blocks(group, scene, molecular):
    for start in range(0, len(group["positions"]), BLOCK_SIZE):
        stop = start + BLOCK_SIZE
        positions = np.asarray(group["positions"][start:stop], dtype=float)
        world = positions @ scene[:, :3].T + scene[:, 3]
        if not np.isfinite(world).all() or np.any(np.abs(world) > np.finfo(np.float32).max):
            raise ValueError("Packed coordinates exceed the Mol* Float32 rendering range.")
        matrices = np.zeros((len(positions), 4, 4))
        if molecular:
            spins = group.get("spins")
            local = instance_matrices(positions, group["normals"][start:stop],
                                      spins[start:stop] if spins is not None else None)
            matrices[:, :3, :3] = scene[:, :3] @ local[:, :, :3]
        else:
            matrices[:, :3, :3] = scene[:, :3]
        matrices[:, :3, 3], matrices[:, 3, 3] = world, 1
        # Mol* Mat4 arrays are column-major, unlike ChimeraX's 3x4 matrices.
        yield matrices.transpose(0, 2, 1).reshape((-1, 16))


def write_session_state(archive, label, entities, *, assembly=False):
    """Write Mol*'s native state/asset index; entity meshes are already embedded."""
    def node(parent, transformer, params, ref, **extra):
        return dict(parent=parent, transformer=transformer, params=params, ref=ref,
                    version=uuid.uuid4().hex, **extra)

    root = "-=root=-"
    nodes = [node(root, "build-in.root", {}, root)]
    assets = []
    total = 0
    for entity in entities:
        # ReadFile.update ignores changed files; new assets MUST have new state refs.
        prefix = f"ingredient-{entity['asset_id']}"
        asset = dict(kind="file", id=entity["asset_id"], name=entity["file"])
        assets.append([asset["id"], asset])
        nodes.extend([
            node(root, "ms-plugin.read-file", dict(file=asset, label=entity["label"], isBinary=False), prefix),
            node(prefix, "ms-plugin.parse-ply", {}, prefix + "-ply", state=dict(isGhost=True)),
            node(prefix + "-ply", "ms-plugin.shape-from-ply",
                 dict(label=f"{entity['label']} ({entity['count']:,} copies)", transforms=entity["matrices"]),
                 prefix + "-shape"),
            node(prefix + "-shape", "ms-plugin.shape-representation-3d", {
                "quality": "custom", "instanceGranularity": True, "renderMerged": False,
                "doubleSided": True, "ignoreLight": False, "alpha": entity.get("alpha", 1),
                "clip": {"variant": "instance", "objects": []},
                "coloring": ({"name": "vertex", "params": {k: k for k in ("red", "green", "blue")}}
                             if entity.get("vertex_colors") else {"name": "uniform", "params": {"color":
                    int(entity["color"][0]) << 16 | int(entity["color"][1]) << 8 | int(entity["color"][2])}}),
                "grouping": {"name": "none", "params": {}},
            }, prefix + "-repr"),
        ])
        total += entity["count"]
    snapshot_id, timestamp = uuid.uuid4().hex, int(time.time() * 1000)
    state = dict(timestamp=timestamp, version="5.13.0", name=label, current=snapshot_id,
                 playback=dict(isPlaying=False, nextSnapshotDelayInMs=1500), entries=[dict(
                     timestamp=timestamp, name=label, snapshot=dict(
                         id=snapshot_id, data=dict(tree=dict(transforms=nodes)),
                         camera=dict(focus=dict(targets=[{}]), transitionStyle="instant")))],
                 ciliabuilder=dict(schema="membrane_molx_v1", particle_count=total,
                                   ingredient_count=len(entities), units="angstrom"))
    if assembly:
        state["ciliabuilder"] = dict(schema="assembly_molx_v1", instance_count=total,
                                     mesh_groups=len(entities), units="angstrom")
    with archive.open("state.json", "w") as raw, io.TextIOWrapper(raw, encoding="ascii", newline="\n") as stream:
        _write_json(stream, state)
    archive.writestr("assets.json", json.dumps(assets, ensure_ascii=True, allow_nan=False))
    archive.writestr("README.txt", (
        "Native Mol* Viewer session. Open https://molstar.org/viewer/ and drop this .molx onto the viewer,\n"
        "or use Plugin State > Open. Do not unzip or import individual asset meshes.\n"
        + (f"Contains {total:,} displayed mesh instances in {len(entities)} groups.\n" if assembly else
           f"Contains {total:,} particles in {len(entities)} ingredient groups.\n") +
        "Each mesh is embedded once, with all world-space Mat4 instance transforms in state.json.\n"
        "Surface meshes, not atom-selectable structures. No source fetching or repacking.\n"
        + ("Scene clipping, per-vertex opacity and the ChimeraX camera are not transferred; the scene is fitted on load.\n"
           if assembly else "Scene clipping, transparency and the ChimeraX camera are not transferred; the scene is fitted on load.\n") +
        "Uses Mol* 5.13 core session transforms; future viewer session formats may change.\n"
        "Independent cellPACK-inspired implementation; Johnson et al. (2015), doi:10.1038/nmeth.3204.\n"
    ))


def export_session(model, result, groups, scene, path):
    from chimerax.surface import sphere_geometry
    from .membrane_molecule import validate_template
    from .membrane_molstar import _write_ply
    from .membrane_recipe import drawing_template
    vertices, normals, triangles = sphere_geometry(80)
    temporary = None
    entities = []
    try:
        with tempfile.NamedTemporaryFile(prefix=".molstar-", suffix=".molx", dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for index, group in enumerate(groups):
                if not group["positions"]:
                    continue
                asset_id = uuid.uuid4().hex
                template = drawing_template(result, group)
                geometry = (validate_template(template) if template is not None else
                            (vertices * group["radius"], normals, triangles))
                _write_ply(archive, f"assets/{asset_id}", *geometry)
                entities.append(dict(asset_id=asset_id, file=f"ingredient_{index + 1}.ply",
                                     label=group["label"], color=group["color"][:3], count=len(group["positions"]),
                                     matrices=InstanceMatrices(_matrix_blocks(group, scene, template is not None))))
            write_session_state(archive, str(model.name), entities)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return dict(path=str(path), particle_count=sum(e["count"] for e in entities), ingredient_count=len(entities))
