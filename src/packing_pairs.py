"""Whole-ingredient sphere-union contacts, shared by proposal and gap passes."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .membrane_lattice import conflict_graph
from .membrane_molecule import AtomSpheres
from .membrane_protein import instance_matrices


def spheres(group, template):
    if template.get("template_kind") == "lipid-molecule":
        return np.column_stack((template["atom_coords"], template["atom_radii"]))
    if template.get("template_kind") == "ingredient-mesh" and group["role"] == "lipid":
        # The anchor is at the head, not the middle. Enclose the entire mesh
        # around its actual center, including open or disconnected components.
        v = np.asarray(template["vertices"])
        center = (v.max(0)+v.min(0))/2
        return np.array([[*center, np.linalg.norm(v-center, axis=1).max()]])
    return np.array([[0., 0., 0., group["radius"]]])


class PairContacts:
    def __init__(self, device, groups, templates):
        self.device = device
        self.driver = None
        self.attempted = False
        self.checked = set()
        self.shapes = {g["suffix"]: spheres(g, templates.get(g["template_key"], {})) for g in groups}
        self.ranges, self.cpu, self.saved = {}, {}, {}
        self.bounds = {}
        offset = 0
        for key, shape in self.shapes.items():
            center = shape[:,:3].mean(axis=0)
            self.bounds[key] = center, np.max(np.linalg.norm(shape[:,:3]-center,axis=1)+shape[:,3])
            self.ranges[key] = (offset, offset+len(shape))
            offset += len(shape)

    def register_hull(self, vertices):
        key = id(vertices)
        start = sum(map(len,self.shapes.values()))
        self.shapes[key] = np.column_stack((vertices,-np.ones(len(vertices))))
        self.ranges[key] = start,start+len(vertices)

    def separated(self, a,b,da,db,distance,gap):
        # Negative radii identify support vertices rather than atom spheres.
        query = np.zeros((len(da),3,4))
        query[:,0,:3],query[:,1,:3] = da,db
        query[:,2,0],query[:,2,1] = distance,gap
        return self._clear(id(a),id(b),query)

    def open(self):
        from .membrane_gpu import _drivers
        if self.attempted or self.device.mode == "cpu":
            return
        self.attempted = True
        try:
            source = (Path(__file__).parent/"packing_kernels"/"pairs.cl").read_text("ascii")
            atoms = np.concatenate(list(self.shapes.values())).astype(np.float32)
            for factory in _drivers(self.device.mode):
                try:
                    self.driver = factory(source)
                    self.driver.query_bytes = 64
                    self.driver.prepare(atoms, np.zeros(4, np.float32))
                    return
                except (OSError, RuntimeError, MemoryError, AttributeError) as error:
                    self.close()
                    if not self.device.dispatches:
                        self.device.name = f"CPU (GPU contact setup failed: {error})"
        except (OSError, RuntimeError, MemoryError) as error:
            if not self.device.dispatches:
                self.device.name = f"CPU (GPU contact setup unavailable: {error})"

    def close(self):
        if self.driver is not None:
            self.driver.close()
            self.driver = None

    def _cpu(self, a, b, poses):
        shape, other = self.shapes[a], self.shapes[b]
        if shape[0,3] < 0:
            block = max(1, 262144 // max(len(shape), len(other)))
            keep = np.empty(len(poses), bool)
            for start in range(0, len(poses), block):
                m = poses[start:start+block]
                high = np.einsum("ij,kj->ik", m[:,0,:3], shape[:,:3]).max(axis=1)
                low = np.einsum("ij,kj->ik", m[:,1,:3], other[:,:3]).max(axis=1)
                keep[start:start+len(m)] = m[:,2,0] > high+low+m[:,2,1]
            return keep
        if len(shape) == len(other) == 1:
            d = poses[:,:,:3] @ shape[0,:3] + poses[:,:,3] - other[0,:3]
            r,s = shape[0,3], other[0,3]
            return np.linalg.norm(d,axis=1) >= r+s+.001*min(r,s)
        if b not in self.cpu:
            self.cpu[b] = AtomSpheres(other[:,:3], other[:,3])
        keep = np.empty(len(poses), bool)
        block = max(1, 32768//len(shape))
        for start in range(0,len(poses),block):
            m = poses[start:start+block]
            p = shape[:,:3] @ m[:,:,:3].transpose(0,2,1) + m[:,None,:,3]
            ok = self.cpu[b].clear(p.reshape(-1,3), np.tile(shape[:,3],len(m)))
            keep[start:start+len(m)] = ok.reshape(len(m),-1).all(1)
        return keep

    def _clear(self, a, b, poses):
        self.open()
        if self.driver is None:
            return self._cpu(a,b,poses)
        try:
            keep = np.empty(len(poses), bool)
            for start in range(0,len(poses),self.driver.batch):
                m = poses[start:start+self.driver.batch]
                q = np.empty((len(m),4,4),np.float32)
                q[:,:3] = m
                q[:,3] = (*self.ranges[a],*self.ranges[b])
                ans = self.driver.run(q,np.array([len(m)],np.uint32))
                if ans.shape != (len(m),) or not np.isin(ans,[-1,0,1]).all():
                    raise RuntimeError("Invalid GPU pair result")
                clear = ans > 0
                uncertain = ans == 0
                if uncertain.any():
                    clear[uncertain] = self._cpu(a,b,m[uncertain])
                    self.device.cpu_checks += int(uncertain.sum())
                if (a,b) not in self.checked:
                    sample = np.linspace(0,len(m)-1,min(16,len(m)),dtype=int)
                    if not np.array_equal(clear[sample],self._cpu(a,b,m[sample])):
                        raise RuntimeError("GPU pair decisions disagree with CPU")
                    self.checked.add((a,b))
                keep[start:start+len(m)] = clear
                self.device.dispatches += 1
                self.device.queries += len(m)
                self.device.label = "GPU"
                self.device.name = self.driver.name + " (packing contacts)"
            return keep
        except (OSError, RuntimeError, MemoryError) as error:
            self.close()
            self.device.label = "CPU"
            self.device.name = f"CPU (pair batch retried: {error})"
            return self._cpu(a,b,poses)

    def frames(self, group, points, normals, spins):
        shape = self.shapes[group["suffix"]]
        if len(shape) == 1 and not shape[0,:3].any():
            return np.broadcast_to(np.eye(3),(len(points),3,3))
        return instance_matrices(points,normals,spins)[:,:,:3]

    def clashes(self, a,b,points,frames,other,rotations,i,j):
        hit = np.empty(len(i),bool)
        for start in range(0,len(i),32768):
            sl = slice(start,start+32768)
            u,v = i[sl],j[sl]
            inv = rotations[v].transpose(0,2,1)
            m = np.empty((len(u),3,4))
            m[:,:,:3] = inv @ frames[u]
            m[:,:,3] = np.einsum("nij,nj->ni",inv,points[u]-other[v])
            hit[sl] = ~self._clear(a,b,m)
        return hit

    def graph(self, group, points, normals, spins):
        key = group["suffix"]
        offsets,j = conflict_graph(points,2.01*group["radius"])
        if not len(j):
            return offsets,j
        i = np.repeat(np.arange(len(points)),np.diff(offsets))
        frames = self.frames(group,points,normals,spins)
        hit = self.clashes(key,key,points,frames,points,frames,i,j)
        return np.r_[0,np.cumsum(np.bincount(i[hit],minlength=len(points)))],j[hit]

    def against(self, group, points, frames, other, sites):
        # Index enclosing centers, not millions of transformed atoms. Append rotations
        # only for new copies and search both the stable tree and its short tail.
        a,b = group["suffix"],other["suffix"]
        ca,ra = self.bounds[a]
        cb,rb = self.bounds[b]
        centers = points+frames@ca
        n, indexed, tree, rotations, old = self.saved.get(b,(0,0,None,None,None))
        if n != sites.count:
            if rotations is None or len(rotations) < sites.count:
                grown = np.empty((max(sites.count,2*n),3,3))
                more = np.empty((len(grown),3))
                if n:
                    grown[:n] = rotations[:n]
                    more[:n] = old[:n]
                rotations = grown
                old = more
            rotations[n:sites.count] = self.frames(other,sites.points[n:sites.count],
                                                  other["normals"][n:],other["spins"][n:])
            old[n:sites.count] = sites.points[n:sites.count]+rotations[n:sites.count]@cb
            n = sites.count
            if tree is None or n-indexed >= max(256,min(4096,indexed//5)):
                tree, indexed = cKDTree(old[:n]),n
            self.saved[b] = n,indexed,tree,rotations,old
        reach = 1.001*(ra+rb)
        keep = np.ones(len(points),bool)
        trees = [(tree,0)]
        if indexed<n:
            trees.append((cKDTree(old[indexed:n]),indexed))
        for spatial,base in trees:
            # Test nearest first: most dense proposals fail immediately.
            ids = np.flatnonzero(keep)
            distance,nearest = spatial.query(centers[ids],distance_upper_bound=reach)
            near = np.isfinite(distance)
            ids,nearest = ids[near],nearest[near]
            hit = self.clashes(a,b,points,frames,sites.points,rotations,ids,base+nearest)
            keep[ids[hit]] = False
            if len(self.shapes[a]) == len(self.shapes[b]) == 1:
                continue
            remaining = np.flatnonzero(~hit)
            for start in range(0,len(remaining),512):
                ix = remaining[start:start+512]
                neighbors = spatial.query_ball_point(centers[ids[ix]],reach)
                counts = [len(row) for row in neighbors]
                i = np.repeat(ids[ix],counts)
                j = np.concatenate(neighbors).astype(int)
                rest = j != np.repeat(nearest[ix],counts)
                i,j = i[rest],j[rest]
                hit = self.clashes(a,b,points,frames,sites.points,rotations,i,base+j)
                keep[i[hit]] = False
        return keep
