"""Post-packing translations of membrane protein instances along their local Z."""

import numpy as np

MAX_HEIGHT_OFFSET = 10000.


def shifted_group(group, old_height, height):
    if not np.isfinite(height) or abs(height) > MAX_HEIGHT_OFFSET:
        raise ValueError("Invalid membrane protein height.")
    if not group["positions"] or old_height == height:
        return group
    normals = np.asarray(group["normals"], dtype=float)
    base = group.get("midwall_positions")
    if base is None:
        # Older recipes already saved final positions, including their offset.
        base = ((np.asarray(group["positions"]) - old_height * normals).tolist()
                if old_height else group["positions"])
    new = dict(group)
    if height:
        new["midwall_positions"] = base
        new["positions"] = (np.asarray(base) + height * normals).tolist()
    else:
        new.pop("midwall_positions", None)
        new["positions"] = base
    return new


def edit_height(tool, model, key, height):
    """Replace only this row's instance transforms, never its mesh or neighbors."""
    from chimerax.geometry import Places
    from .membrane_cellpack import PACKING_KEY
    from .membrane_protein import instance_matrices

    result = model._cb_membrane_state.get(PACKING_KEY)
    if not result or model not in tool.session.models.list():
        return False
    group = next((g for g in result["groups"] if g["suffix"] == key and g["role"] == "protein"), None)
    if group is None:
        return False
    entry = next((e for e in result.get("recipe", []) if e["key"] == key), None)
    if entry is None and not (result.get("protein") and key == "protein"):
        return False
    old = (entry or result).get("height_offset", 0.)
    if old == height:
        return False
    shifted = shifted_group(group, old, height)
    drawing = None
    if group["positions"]:
        root = next((r for r in model.child_models() if getattr(r, "_cb_membrane_cellpack", False)), None)
        children = root.child_models() if root is not None else []
        drawing = next((s for s in children if getattr(s, "_cb_ingredient_key", None) == key), None)
        if drawing is None and children and not any(hasattr(s, "_cb_ingredient_key") for s in children):
            # Pre-update live previews lack row keys. Verify the complete old
            # layout, not just a possibly duplicated ingredient label.
            packed = [g for g in result["groups"] if g["positions"]]
            if len(children) == len(packed) and all(
                    s.name == g["label"] and len(s.positions) == len(g["positions"])
                    and np.allclose(s.positions.array()[:, :, 3], g["positions"], rtol=1e-7, atol=1e-5)
                    for s, g in zip(children, packed)):
                for child, spec in zip(children, packed):
                    child._cb_ingredient_key = spec["suffix"]
                    if spec is group:
                        drawing = child
        if drawing is None:
            raise ValueError("The packed protein drawing is missing. Restore the session or pack again.")
        matrices = instance_matrices(shifted["positions"], group["normals"], group.get("spins"))
        places = Places(place_array=matrices)
    updated = dict(result, groups=[shifted if g is group else g for g in result["groups"]])
    settings = dict(entry) if entry is not None else updated
    if height:
        settings["height_offset"] = height
    else:
        settings.pop("height_offset", None)
    if entry is not None:
        updated["recipe"] = [settings if e is entry else e for e in result["recipe"]]
    before = tool._begin_history_action()
    if drawing is not None:
        drawing.positions = places
    model._cb_membrane_state[PACKING_KEY] = updated
    tool._commit_history_action(before)
    return True
