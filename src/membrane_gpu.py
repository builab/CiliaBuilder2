"""Per-packing collision accelerator. Device failure is a CPU retry, not a lost placement."""

from pathlib import Path
import os
import platform
import sys

import numpy as np

from .membrane_collision import outside_protein_meshes, protein_candidates


def _arena(meshes):
    roots, n, f = {}, 0, 0
    nodes = np.zeros((sum(len(m.nodes) for m in meshes), 12), np.float32)
    vertices = np.zeros((3*sum(len(m.triangles) for m in meshes), 4), np.float32)
    ids = nodes.view(np.int32)
    for mesh in meshes:
        roots[mesh] = n
        def copy(i, escape):
            nonlocal f
            lo, hi, left, right, faces = mesh.nodes[i]
            row = n+i
            nodes[row,:3], nodes[row,4:7], ids[row,10] = lo, hi, escape
            if faces is None:
                copy(left, n+right)
                copy(right, escape)
            else:
                end = f+len(faces)
                vertices[3*f:3*end,:3] = mesh.vertices[mesh.triangles[faces]].reshape(-1,3)
                ids[row,8:10] = f, len(faces)
                f = end
        copy(0, -1)
        nodes[n,3] = mesh.tolerance
        n += len(mesh.nodes)
    return nodes, vertices, roots


def _drivers(mode):
    if mode in ("auto", "metal") and sys.platform == "darwin" and platform.machine() == "arm64":
        from .packing_metal import Metal
        yield Metal
    if mode in ("auto", "opencl"):
        from .packing_opencl import OpenCL
        yield OpenCL


class CollisionDevice:
    def __init__(self):
        self.mode = os.environ.get("CILIABUILDER_PACKING_DEVICE", "auto").lower()
        self.attempted = False
        self.driver = None
        self.roots = {}
        self.checked = set()
        self.name = "CPU"
        self.label = "CPU"
        self.dispatches = self.queries = self.cpu_checks = 0

    def open(self, meshes):
        if self.attempted or self.mode == "cpu":
            return
        self.attempted = True
        try:
            source = (Path(__file__).parent/"packing_kernels"/"contact.cl").read_text("ascii")
            geometry = None
            for factory in _drivers(self.mode):
                driver = None
                try:
                    driver = factory(source)
                    if geometry is None:
                        geometry = _arena(meshes)
                    nodes, vertices, roots = geometry
                    driver.prepare(nodes, vertices)
                    self.driver, self.roots = driver, roots
                    self.name = driver.name + (" (distance + inside)" if driver.parity else " (distance; CPU inside)")
                    return
                except (OSError, RuntimeError, MemoryError, AttributeError):
                    if driver is not None:
                        driver.close()
            self.name = "CPU (no usable GPU)"
        except (OSError, RuntimeError, MemoryError):
            self.name = "CPU (GPU setup unavailable)"

    def close(self):
        if self.driver is not None:
            self.driver.close()
            self.driver = None
        self.roots.clear()
        self.checked.clear()

    def clear(self, points, groups, radius):
        gap = .001*radius
        self.open(list(dict.fromkeys(g[2] for g in groups)))
        if self.driver is not None:
            try:
                return self._batched(points, groups, radius, gap)
            except (OSError, RuntimeError, MemoryError):
                self.close()
                self.name = "CPU (GPU failed; batch retried)"
                self.label = "CPU"
        keep = np.ones(len(points), bool)
        for tree, rotations, mesh, other_radius in groups:
            keep[keep] &= outside_protein_meshes(points[keep], tree, rotations, mesh, other_radius, radius, gap)
        return keep

    def _batched(self, points, groups, radius, gap):
        driver = self.driver
        batch = driver.batch
        keep = np.ones(len(points), bool)
        pending = []
        count = 0
        def flush():
            nonlocal count
            queries = np.empty((count,4), np.float32)
            params = np.array([0,count,int(driver.parity)], np.uint32)
            params.view(np.float32)[0] = radius+gap
            start = 0
            for mesh, sites, local in pending:
                end = start+len(sites)
                queries[start:end,:3], queries[start:end,3] = local, self.roots[mesh]
                start = end
            answer = driver.run(queries, params)
            if answer.shape != (count,) or not np.isin(answer, [-1,0,1,2]).all():
                raise RuntimeError("Invalid GPU collision response")
            self.dispatches += 1
            self.label = "GPU"
            self.queries += count
            start = 0
            for mesh, sites, local in pending:
                state = answer[start:start+len(sites)]
                start += len(sites)
                if mesh not in self.checked:
                    # Check actual inputs on a new driver/template before trusting
                    # definite classifications. Inconclusive cases are retried below.
                    sample = np.flatnonzero(np.abs(state) == 1)
                    if len(sample):
                        sample = sample[np.linspace(0, len(sample)-1, min(16,len(sample)), dtype=int)]
                        if not np.array_equal(mesh.clear(local[sample], radius, gap), state[sample] == 1):
                            raise RuntimeError("GPU classifications disagree with CPU")
                        self.checked.add(mesh)
                keep[sites[state == -1]] = False
                for code in (0,2):
                    mask = state == code
                    if mask.any():
                        self.cpu_checks += int(mask.sum())
                        clash = (~mesh.clear(local[mask], radius, gap) if code == 0 else mesh.inside(local[mask]))
                        keep[sites[mask][clash]] = False
            count = 0
            pending.clear()

        for tree, rotations, mesh, other_radius in groups:
            for sites, local in protein_candidates(points, tree, rotations, mesh, other_radius, radius, gap):
                lo = 0
                while lo < len(sites):
                    hi = min(len(sites), lo+batch-count)
                    pending.append((mesh, sites[lo:hi], local[lo:hi]))
                    count += hi-lo
                    lo = hi
                    if count == batch:
                        flush()
        if count:
            flush()
        return keep
