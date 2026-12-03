"""ChimeraX: runscript /path/to/example/annular_packing_demo.py beads|protein|mixed.

Creates NEW models only. Use a fresh test session for a clear view. Cylinders and
1UBQ are geometric test fixtures, not an asserted ciliary molecular composition.
"""

from pathlib import Path
import sys
import time

from chimerax.core.commands import run
from chimerax.core.models import Surface
from chimerax.shape.shape import cylinder_geometry
from chimerax.surface import calculate_vertex_normals

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cmd import cbstraight, buildmembrane_surface, _add_to_cb_map_group
from src.annular_packing import AnnularPacker, prepare_templates, restore_packing

mode = sys.argv[1] if len(sys.argv) > 1 else "beads"
if mode not in ("beads", "protein", "mixed"):
    raise ValueError("Choose beads, protein, or mixed.")

star = cbstraight(session, length=400, radius=150, spacing=100, show_arrows=False)
source = Surface("Example filament segment (geometric proxy)", session)
v, t = cylinder_geometry(15, 100, 2, 32, caps=True)
source.set_geometry(v, calculate_vertex_normals(v, t), t)
source.color = (125, 190, 145, 255)
source._cb_attach_source = True
_add_to_cb_map_group(session, source)
tool = None
if session.ui.is_gui:
    from src.tool import CiliaBuilder2Tool
    tool = CiliaBuilder2Tool(session, "CiliaBuilder2 annular example")
    tool._perform_attachment(star_id=star.id_string, map_id=source.id_string)
else:
    from src.map import cbsubmap_impl
    cbsubmap_impl(session, star, source.id_string, close_source=False, single_big_object=True)
    source.display = star.display = False

model = buildmembrane_surface(session, f"Annular {mode} example", (0, 0, 200), (0, 0, 1),
                             500, 600, 20, distortion_level=.6, distortion_seed=1,
                             tip_dome_enabled=True, color=(175, 185, 200, 45))
model._cb_membrane_state["source_star_name"] = star.name
beads = dict(kind="bead", label="Test beads", radius=12., count=5000)
protein = dict(kind="protein", label="Test 1UBQ protein", pdb_id="1UBQ", radius=1., count=150)
recipe = [beads] if mode == "beads" else [protein] if mode == "protein" else [beads, protein]
start = time.monotonic()
templates = prepare_templates(session, recipe)
packer = AnnularPacker(model, star, recipe, templates, filament_radius=15, seed=1)
while not packer.step():
    pass
packer.check_targets()
result = packer.result()
restore_packing(model, result)
if tool is not None:
    tool._last_membrane_model = model
    tool._refresh_model_selectors()
    from src.annular_packing_ui import show_annular_packing
    show_annular_packing(tool)
run(session, "view orient")
summary = "; ".join(f"{g['label']}: {len(g['positions'])}/{g['requested_count']}" for g in result["groups"])
session.logger.info(f"Annular {mode}: {summary}; envelope radius {result['envelope']['radius']:.2f} A; "
                    f"{time.monotonic()-start:.2f} s including template preparation. "
                    "Cylinders and PDB 1UBQ are test fixtures, not a biological recipe.")
