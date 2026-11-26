"""ChimeraX runscript benchmark_membrane_gpu.py (first run needs three cached PDBs or internet)."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cmd import buildmembrane_surface
from src.membrane_cellpack import validate_result
from src.membrane_protein import fetch_protein
from src.membrane_recipe import RecipePacker, default_recipe


def benchmark(session):
    ids = ("6du8", "5fil", "1ubq")
    templates = {p+":Z": fetch_protein(session, p) for p in ids}
    recipe = default_recipe(20)[:1] + [
        dict(key=p, label=p, kind="protein", enabled=True, amount=20, radius=20.,
             region="outer", pdb_id=p, axis="Z") for p in ids]
    model = buildmembrane_surface(session, "GPU timing fixture", (0,0,0), (0,0,1), 3000,2700,40,
                                  distortion_level=.6, distortion_seed=1, tip_dome_enabled=True)
    reference = None
    mode = os.environ.get("CILIABUILDER_PACKING_DEVICE", "auto")
    try:
        for selected in ("cpu", mode, mode, "cpu"):
            with patch.dict(os.environ, CILIABUILDER_PACKING_DEVICE=selected):
                start = time.perf_counter()
                packer = RecipePacker(model, recipe, templates, seed=1)
                while not packer.step():
                    pass
                result = packer.result()
                validate_result(result)
                elapsed = time.perf_counter()-start
            digest = hashlib.sha256(json.dumps(result["groups"], sort_keys=True).encode()).hexdigest()
            layout = (digest, result["achieved_protein_percent"], result["candidate_count"])
            if reference is None:
                reference = layout
            elif layout != reference:
                raise AssertionError(f"Placement mismatch: {layout} vs {reference}")
            print(f"{packer.device.name}: {elapsed:.3f}s; copies={result['placed_count']}; "
                  f"coverage={layout[1]:.8f}%; dispatches={packer.device.dispatches}; layout={digest}", flush=True)
    finally:
        session.models.close([model])


benchmark(session)
