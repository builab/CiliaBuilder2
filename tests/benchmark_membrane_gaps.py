"""ChimeraX runscript: three fixed seeds, true PDBs, before/after independent gap probes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cmd import buildmembrane_surface
from src.membrane_cellpack import validate_result
from src.membrane_protein import fetch_protein
from src.membrane_recipe import RecipePacker, default_recipe


def benchmark(session):
    pdbs = ("6du8","5fil","1ubq")
    templates = {p+":Z": fetch_protein(session,p) for p in pdbs}
    rec = default_recipe(20)[:1] + [
        dict(key=p,label=p,kind="protein",enabled=True,amount=20,radius=20.,region="outer",
             pdb_id=p,axis=axis,height_offset=h) for p,axis,h in zip(pdbs,("-Z","Z","Z"),(12.,-8.,0.))]
    model = buildmembrane_surface(session, "gap benchmark", (0,0,0), (0,0,1), 3000,2700,40,
                                  distortion_level=.6, distortion_seed=1, tip_dome_enabled=True)
    try:
        for seed in (1,7,19):
            packer = RecipePacker(model,rec,templates,seed=seed)
            while not packer.step():
                pass
            result = packer.result()
            validate_result(result)
            for s in result["lipid_gap_scores"]:
                assert s["free_after"] <= s["free_before"], s
            print("GAP", seed, [len(g["positions"]) for g in result["groups"]],
                  result["achieved_protein_percent"],result["lipid_gap_scores"], flush=True)
    finally:
        session.models.close([model])


benchmark(session)
