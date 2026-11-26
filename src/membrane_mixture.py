"""Quota-balanced, orientation-aware placement of mixed membrane proteins."""

import math

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .membrane_protein import instance_matrices


def _support_vertices(template):
    vertices = np.asarray(template["vertices"], float)
    try:
        return vertices[ConvexHull(vertices).vertices]
    except QhullError:
        return vertices


def _conflicts(pa, ra, hull_a, pb, rb, hull_b, pairs, gap):
    # Disjoint projections on even one axis prove separation of the full
    # meshes. A failed separation test is treated conservatively as a clash.
    clash = np.ones(len(pairs), bool)
    chunk = max(1, min(512, 262144 // max(len(hull_a), len(hull_b))))
    for lo in range(0, len(pairs), chunk):
        a, b = pairs[lo:lo+chunk].T
        delta = pb[b] - pa[a]
        length = np.linalg.norm(delta, axis=1)
        axis = delta / np.maximum(length[:, None], 1e-30)
        for attempt in range(2):
            da = np.einsum("ni,nij->nj", axis, ra[a])
            db = np.einsum("ni,nij->nj", -axis, rb[b])
            high = np.einsum("ij,kj->ik", da, hull_a).max(axis=1)
            low = np.einsum("ij,kj->ik", db, hull_b).max(axis=1)
            separated = np.sum(delta*axis, axis=1) > high + low + gap
            clash[lo:lo+len(a)] &= ~separated
            if attempt == 0:
                # A tall protein can separate tangentially even when its tips
                # project across the center-to-center line on a curved leaflet.
                normal = ra[a, :, 2] + rb[b, :, 2]
                norm2 = np.sum(normal*normal, axis=1)
                tangent = delta - normal*(np.sum(delta*normal, axis=1)/np.maximum(norm2, 1e-30))[:, None]
                axis = tangent / np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-30)
    return pairs[clash]


def pack_proteins(packer, tasks):
    leaflet = packer.leaflets["outer"]
    frames = instance_matrices(np.zeros_like(leaflet.normals), leaflet.normals)[:, :, :3]
    hulls, states = {}, {}
    for i, _, quota in tasks:
        group = packer.groups[i]
        key = group["template_key"]
        if key not in hulls:
            hulls[key] = _support_vertices(packer.templates[key])
        states[i] = dict(q=quota, radius=group["radius"], hull=hulls[key],
                         footprint=packer.templates[key]["footprint_radius"],
                         rotations=np.empty((quota, 3, 3)), tree=None, stale=0)

    while True:
        active = [i for i, s in states.items() if packer._sites[i].count < s["q"] and s["stale"] < 16]
        if not active:
            return
        # Equal fractions of each species' target get a turn, even for very
        # different footprint sizes. Don't reserve a whole empty membrane for one.
        for i in sorted(packer.rng.permutation(active), key=lambda k: packer._sites[k].count/states[k]["q"]):
            state, sites, group = states[i], packer._sites[i], packer.groups[i]
            quota = state["q"]
            # Small copies can use residual pockets; large ones cannot. Give
            # substantially wider species a head start, not permanent priority.
            progress = min((packer._sites[j].count / states[j]["q"] for j in active
                            if states[j]["footprint"] > 1.5*state["footprint"]
                            and states[j]["stale"] < 4), default=1.)
            available = min(quota, math.ceil(quota * max(0., 1. - (1. - progress)*16.)))
            take = min(available-sites.count, max(1, math.ceil(quota/12)), 256)
            if take <= 0:
                continue
            size = min(1024, max(128, take*4, (state["stale"]+1)*64))
            points, normals, face = leaflet.sample(packer.rng, size, return_faces=True)
            points += normals * (packer._protein_offsets[group["suffix"]] - packer.thickness/2)
            spins = packer.rng.uniform(0, 2*np.pi, size)
            co, si = np.cos(spins)[:, None], np.sin(spins)[:, None]
            base = frames[face]
            rotations = base.copy()
            rotations[:, :, 0] = co*base[:, :, 0] + si*base[:, :, 1]
            rotations[:, :, 1] = -si*base[:, :, 0] + co*base[:, :, 1]
            packer.candidate_count += size
            valid = np.ones(size, bool)
            for j, other in states.items():
                tree = other["tree"]
                if tree is None or not valid.any():
                    continue
                gap = .001*min(state["radius"], other["radius"])
                idx = np.flatnonzero(valid)
                reach = state["radius"] + other["radius"] + gap
                # Avoid materializing enormous pair tables for extreme radius
                # ratios; an overcrowded proposal can safely be skipped.
                counts = tree.query_ball_point(points[idx], reach, return_length=True)
                valid[idx[counts > 256]] = False
                idx = idx[(counts > 0) & (counts <= 256)]
                if not len(idx):
                    continue
                lists = tree.query_ball_point(points[idx], reach)
                pairs = np.column_stack((np.repeat(idx, [len(x) for x in lists]), np.concatenate(lists)))
                clashes = _conflicts(points, rotations, state["hull"], packer._sites[j].points,
                                     other["rotations"], other["hull"], pairs, gap)
                valid[clashes[:, 0]] = False
            idx = np.flatnonzero(valid)
            pairs = cKDTree(points[idx]).query_pairs(2.001*state["radius"], output_type="ndarray")
            clashes = _conflicts(points, rotations, state["hull"], points, rotations,
                                 state["hull"], idx[pairs], .001*state["radius"])
            later = {}
            for a, b in clashes:
                later.setdefault(a, []).append(b)
            chosen = []
            for a in idx:
                if valid[a]:
                    chosen.append(a)
                    valid[later.get(a, [])] = False
                    if len(chosen) == take:
                        break
            if chosen:
                count = sites.count
                state["rotations"][count:count+len(chosen)] = rotations[chosen]
                sites.add(points[chosen], normals[chosen])
                state["tree"] = cKDTree(sites.points[:sites.count])
                group["positions"].extend(points[chosen].tolist())
                group["normals"].extend(normals[chosen].tolist())
                group["spins"].extend(spins[chosen].tolist())
                packer.placed += len(chosen)
                state["stale"] = 0
            else:
                state["stale"] += 1
            yield
