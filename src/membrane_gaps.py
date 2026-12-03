"""Bounded, collision-tested lipid repair on actual leaflet triangles."""

import numpy as np

from .membrane_cellpack import MAX_RECIPE_PARTICLES


def projected_area(template, radius):
    # Budget only: an irregular molecule leaves usable space inside its
    # enclosing disk. Actual acceptance always tests rotated 3-D contacts.
    if not template:
        return np.pi*radius**2
    r = template["footprint_radius"]
    if template.get("template_kind") != "lipid-molecule":
        return np.pi*r*r
    step = 2*r/96
    grid = (np.arange(96)+.5)*step-r
    occupied = np.zeros((96,96),bool)
    for (x,y,_),a in zip(template["atom_coords"],template["atom_radii"]):
        occupied |= (grid[:,None]-x)**2+(grid-y)**2 <= a*a
    return min(np.pi*r*r, max(1,occupied.sum())*step**2)


def _poses(packer, task, seed, count):
    index, side = task
    rng = np.random.default_rng(np.random.SeedSequence([packer.seed, 0x474150, index, int(side == "inner"), seed]))
    points, normals = packer.leaflets[side].sample(rng, count, stratified=True)
    return points, normals, rng.uniform(0, 2*np.pi, count)


def _free(packer, index, points, normals, spins):
    group = packer.groups[index]
    return packer._clear(points, group["radius"], group, normals, spins)


def _append_sites(sites, points, normals):
    end = sites.count + len(points)
    if end > len(sites.points):
        for name in ("points", "normals"):
            old = getattr(sites, name)
            new = np.empty((max(end,2*sites.count),3))
            new[:sites.count] = old[:sites.count]
            setattr(sites, name, new)
        sites.tree = None
    sites.add(points, normals)


def repair_lipid_gaps(packer):
    from .membrane_recipe import GrowingSites
    if not packer.lipid_tasks:
        return
    quotas = {(i, side): q for i, side, q in packer.tasks}
    scores, before, added, empty_rounds = {}, {}, {}, {}
    for task, maximum in packer.lipid_tasks.items():
        i, side = task
        template = packer.templates.get(packer.groups[i]["template_key"], {})
        atom_count = len(template.get("atom_radii", ()))
        scores[task] = min(max(512, maximum), 4096 if not atom_count else max(128, 4096//atom_count))
        before[task] = int(_free(packer, i, *_poses(packer, task, 0, scores[task])).sum())
        added[task] = 0
        empty_rounds[task] = 0
        yield

    # An admissible probe carries one unit of penalty. Prefer placements that
    # remove the most such witnesses; never change radii to lower the score.
    rounds = {task: max(24, (32*count+8191)//8192)
              if packer.groups[task[0]]["template_key"] else 24
              for task,count in packer.lipid_tasks.items()}
    for sweep in range(max(rounds.values())):
        active = False
        for task, maximum in packer.lipid_tasks.items():
            i, side = task
            g = packer.groups[i]
            mol = packer.templates.get(g["template_key"])
            if empty_rounds[task] >= 3 or sweep >= rounds[task]:
                continue
            radius = mol["footprint_radius"] if mol else g["radius"]
            if task not in packer._bead_sites:
                packer._bead_sites[task] = GrowingSites(0), radius
            sites, _ = packer._bead_sites[task]
            q = quotas.get(task,0)
            allowance = max(0,q-sites.count)
            if packer.automatic_budget:
                extra = min(maximum-max(q,sites.count), MAX_RECIPE_PARTICLES-packer.count)
                allowance += max(0,extra)
            if not allowance:
                continue
            size = min(8192, 2*scores[task])
            active = True
            if mol:
                size = min(8192, max(128, 2*maximum))
            p,n,s = _poses(packer, task, 1+sweep, size)
            if not mol and sites.count:
                cp,cn = packer._contacts(sites.points[:sites.count], sites.normals[:sites.count],
                                         radius, packer.leaflets[side], np.zeros(sites.count,int), tree=sites)
                p,n = np.concatenate((p,cp)), np.concatenate((n,cn))
                s = np.concatenate((s,packer.rng.uniform(0,2*np.pi,len(cp))))
            packer.candidate_count += len(p)
            ok = _free(packer,i,p,n,s)
            p,n,s = p[ok],n[ok],s[ok]
            if len(p):
                offsets, neighbors = packer.pairs.graph(g,p,n,s)
                # conflict_graph stores forward edges; account for both ends
                # before reordering candidates by the number of uncovered probes.
                owners = np.repeat(np.arange(len(p)),np.diff(offsets))
                dest = np.r_[neighbors,owners]
                src = np.r_[owners,neighbors]
                degree = np.bincount(src,minlength=len(p))
                adj = dest[np.argsort(src,kind="stable")]
                starts = np.r_[0,np.cumsum(degree)]
                blocked = np.zeros(len(p),bool)
                chosen = []
                for j in np.argsort(-degree,kind="stable"):
                    if not blocked[j]:
                        chosen.append(j)
                        blocked[adj[starts[j]:starts[j+1]]] = True
                        if len(chosen) == allowance:
                            break
                select = len(chosen)
                extra = max(0,select-max(0,q-sites.count))
                g["requested_count"] += extra
                packer.count += extra
                packer.area_target += extra
                packer.limit = max(packer.limit,packer.count)
                _append_sites(sites,p[chosen],n[chosen])
                _append_sites(packer._sites[i],p[chosen],n[chosen])
                g["positions"].extend(p[chosen].tolist())
                g["normals"].extend(n[chosen].tolist())
                g["spins"].extend(s[chosen].tolist())
                packer.placed += select
                added[task] += select
                empty_rounds[task] = 0
            else:
                empty_rounds[task] += 1
            yield

        if not active:
            break

    # Reuse an independent, fixed set of area probes for before/after scores;
    # none of these exact probe positions is used as a repair candidate.
    for (i,side), total in scores.items():
        task = i, side
        free = int(_free(packer,i,*_poses(packer, task, 0, total)).sum())
        packer.gap_scores.append(dict(ingredient=packer.groups[i]["suffix"], leaflet=side, probes=total,
                                      free_before=before[task], free_after=free, added=added[task]))
        yield
