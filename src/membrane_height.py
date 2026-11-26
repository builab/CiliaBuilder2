"""Repack saved membrane ingredients at a changed protein pose; never translate a live drawing."""

import math

MAX_HEIGHT_OFFSET = 10000.


def saved_recipe(saved, thickness):
    from .membrane_recipe import default_recipe
    if "recipe" in saved:
        return saved["recipe"]
    recipe = default_recipe(saved.get("lipid_radius") or max(.1, thickness/2))
    protein = saved.get("protein")
    if protein:
        recipe[1].update(enabled=saved.get("protein_percent", 0)>0, amount=saved.get("protein_percent",0),
                         pdb_id=protein["pdb_id"], axis=protein["axis"])
        if saved.get("height_offset"):
            recipe[1]["height_offset"] = saved["height_offset"]
    return recipe


def pose_recipe(saved, thickness, key, field, value):
    if field == "height_offset" and (not math.isfinite(value) or abs(value)>MAX_HEIGHT_OFFSET):
        raise ValueError("Invalid membrane protein height.")
    recipe = saved_recipe(saved, thickness)
    entry = next((e for e in recipe if e["kind"] == "protein" and e["key"] == key and e["enabled"]
                  and e["amount"] > 0), None)
    if entry is None or entry.get(field, 0.) == value:
        return None
    changed = dict(entry)
    if field == "height_offset" and not value:
        changed.pop(field, None)
    else:
        changed[field] = value
    return [changed if e is entry else e for e in recipe]


def edit_height(tool, model, key, height):
    """Synchronous script equivalent of the dialog's cancellable repacking."""
    from .membrane_cellpack import PACKING_KEY, apply_result
    from .membrane_recipe import RecipePacker, template_key
    saved = model._cb_membrane_state.get(PACKING_KEY)
    if not saved or model not in tool.session.models.list():
        return False
    recipe = pose_recipe(saved, model._cb_membrane_state["thickness"], key, "height_offset", height)
    if recipe is None:
        return False
    templates = dict(saved.get("templates", {}))
    if saved.get("protein"):
        templates[template_key(saved["protein"])] = saved["protein"]
    limit = None if saved.get("automatic_particle_budget", False) else saved["particle_limit"]
    packer = RecipePacker(model, recipe, templates, limit, saved["seed"])
    while not packer.step():
        pass
    apply_result(tool, model, packer.result())
    return True
