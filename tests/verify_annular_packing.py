"""Run in a separate ChimeraX: runscript tests/verify_annular_packing.py."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import weakref
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from chimerax.geometry import rotation, translation, Places
from chimerax.core.models import Model, Surface
from chimerax.surface import sphere_geometry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cmd import buildmembrane_surface, cbstraight
from src.annular_packing import (PACKING_KEY, AnnularPacker, cavity_mesh, filament_envelope,
                                restore_packing, apply_result, export_molstar, prepare_templates, validate_result)
from src.tool import CiliaBuilder2Tool


class Control:
    def value(self):
        return .6

    def setValue(self, value):
        pass


class AnnularTests(unittest.TestCase):
    def setUp(self):
        self.before = set(session.models.list())
        session.selection.clear()
        self.star = cbstraight(session, length=300, radius=85, spacing=75)
        self.model = buildmembrane_surface(session, "annular test", (0, 0, 0), (0, 0, 1),
                        300, 400, 20, distortion_level=.6, distortion_seed=1, tip_dome_enabled=True)
        self.recipe = [dict(kind="bead", label="Filler", radius=10., count=400)]
        self.tool = object.__new__(CiliaBuilder2Tool)
        self.tool._session = weakref.ref(session)
        self.tool._attached_results = {}
        self.tool._last_attached_result = None
        self.tool._history_replaying = False
        self.tool._reset_history()
        self.tool.membrane_distortion = Control()
        self.tool._last_membrane_model = self.model
        self.tool._refresh_model_selectors = lambda: None
        self.tool._keep_tool_visible = lambda: None
        self.tool._cancel_active_tool_interactions_for_history = lambda: None

    def tearDown(self):
        created = set(session.models.list()) - self.before
        session.models.close([m for m in created if m.parent not in created])

    def pack(self, **kwargs):
        packer = AnnularPacker(self.model, self.star, kwargs.pop("recipe", self.recipe),
                              filament_radius=15, **kwargs)
        while not packer.step():
            pass
        packer.check_targets()
        return packer, packer.result()

    def test_real_cavity_annulus_clearance_and_collisions(self):
        packer, result = self.pack()
        points = np.asarray(result["groups"][0]["positions"])
        self.assertEqual(len(points), 400)
        self.assertTrue(packer.boundary_clear(points, 10).all())
        self.assertGreaterEqual(np.linalg.norm(points[:, :2], axis=1).min(), 110)
        self.assertGreaterEqual(cKDTree(points).query(points, k=2)[0][:, 1].min(), 20)
        self.assertGreater(np.ptp(np.linalg.norm(points[:, :2], axis=1)), 40)
        self.assertGreater(np.std(result["groups"][0]["spins"]), 1)

    def test_seed_and_no_mutation_cancellation(self):
        old = copy.deepcopy(self.model._cb_membrane_state)
        first = self.pack()[1]
        self.assertEqual(first, self.pack()[1])
        self.assertNotEqual(first["groups"], self.pack(seed=2)[1]["groups"])
        pending = AnnularPacker(self.model, self.star, self.recipe, filament_radius=15)
        pending.step()
        pending.cancel()
        with self.assertRaises(ValueError):
            pending.result()
        with self.assertRaises(ValueError):
            pending.step()
        self.assertEqual(old, self.model._cb_membrane_state)

    def test_flat_ends_distorted_and_tilted_membrane(self):
        for dome in (False, True):
            self.model = buildmembrane_surface(session, "tilted", (20, 30, 40), (1, 2, 3), 300, 400, 20,
                              distortion_level=2, distortion_seed=4, tip_dome_enabled=dome)
            from src.orientation import rotation_align_vector_to_vector
            from chimerax.geometry import Place
            r = rotation_align_vector_to_vector((0, 0, 1), (1, 2, 3))
            self.star.position = Place(matrix=np.column_stack((r, (20, 30, 40))))
            cavity = cavity_mesh(self.model)
            self.assertTrue(cavity.inside(np.array([[20., 30., 40.]])).all())
            p, result = self.pack()
            self.assertTrue(p.boundary_clear(np.array(result["groups"][0]["positions"]), 10).all())

    def test_scene_coordinates_and_all_attachment_instances(self):
        self.model.position = self.star.position = translation((40, -20, 80)) * rotation((1, 1, 0), 50)
        info = filament_envelope(self.model, self.star, 15)
        self.assertAlmostEqual(info["radius"], 100., places=4)
        root = Model("attached", session)
        root._cb_generated_attached = True
        root._cb_attached_star_ref = "old-id"
        root._cb_attachment_star_ref = self.star.id_string
        root.position = self.model.position
        mesh = Surface("hidden instances", session)
        v, n, t = sphere_geometry(80)
        mesh.set_geometry(v*25, n, t)
        mesh.positions = Places(shift_and_scale=np.array([[0, 0, 0, 1], [100, 0, 50, 1]], np.float32))
        root.add([mesh])
        session.models.add([root])
        root.display = False
        info = filament_envelope(self.model, self.star, 15)
        self.assertGreater(info["radius"], 124)
        self.assertEqual(info["attachment_instances"], 2)
        self.pack()

    def test_shared_mesh_pdb_and_cross_species_collision(self):
        v, n, t = sphere_geometry(80)
        template = dict(pdb_id="1UBQ", axis="Z", radius=16., footprint_radius=16.,
                        vertices=(v*[12, 16, 10]).tolist(), normals=n.tolist(), triangles=t.tolist())
        recipe = self.recipe + [dict(kind="protein", label="protein", pdb_id="1UBQ", radius=1., count=80)]
        packer, result = self.pack(recipe=recipe, templates={"1ubq": template})
        points = [np.asarray(g["positions"]) for g in result["groups"]]
        self.assertGreaterEqual(cKDTree(points[0]).query(points[1])[0].min(), 26)
        root = restore_packing(self.model, result)
        self.assertEqual(len(root.child_models()), 2)
        self.assertEqual(sum(len(c.positions) for c in root.child_models()), result["placed_count"])
        self.assertEqual(len(root.child_models()[1].vertices), len(v))
        self.assertIsNone(self.model.triangle_mask)

    def test_persistence_history_offline_and_distortion_invalidates(self):
        result = self.pack()[1]
        apply_result(self.tool, self.model, result)
        self.tool._undo_last_action()
        self.assertNotIn(PACKING_KEY, self.model._cb_membrane_state)
        self.tool._redo_last_action()
        self.assertEqual(self.model._cb_membrane_state[PACKING_KEY], result)
        state = json.loads(json.dumps(self.tool._generated_membrane_models()))
        self.model.session.models.close([self.model])
        with patch("src.annular_packing.fetch_protein", side_effect=AssertionError("must restore offline")):
            self.tool._restore_generated_membranes(state)
        restored = next(m for m in session.models.list() if getattr(m, "_cb_membrane_state", {}).get(PACKING_KEY))
        self.assertEqual(restored._cb_membrane_state[PACKING_KEY], result)
        buildmembrane_surface(session, restored.name, (0, 0, 0), (0, 0, 1), 300, 400, 20,
                              distortion_level=1.2, distortion_seed=1, tip_dome_enabled=True, existing_surface=restored)
        self.assertNotIn(PACKING_KEY, restored._cb_membrane_state)
        self.assertFalse(any(getattr(c, "_cb_annular_packing", False) for c in restored.child_models()))

    def test_surface_packing_coexists_and_repack_invalidates_filler(self):
        from src.membrane_recipe import RecipePacker, default_recipe
        from src.membrane_cellpack import restore_packing as restore_surface
        p = RecipePacker(self.model, default_recipe(10), max_particles=100)
        while not p.step():
            pass
        surface = p.result()
        restore_surface(self.model, surface)
        packer, result = self.pack()
        restore_packing(self.model, result)
        self.assertIn("cellpack_packing", self.model._cb_membrane_state)
        points = np.asarray(result["groups"][0]["positions"])
        obstacle = np.asarray(surface["groups"][0]["positions"])
        self.assertGreaterEqual(cKDTree(obstacle).query(points)[0].min(), 20)
        saved = json.loads(json.dumps(self.tool._generated_membrane_models()))
        self.tool._restore_generated_membranes(saved)
        self.assertEqual(self.model._cb_membrane_state[PACKING_KEY], result)
        self.assertIn("cellpack_packing", self.model._cb_membrane_state)
        self.assertEqual(len(self.model.child_models()), 2)
        restore_surface(self.model, surface)
        self.assertNotIn(PACKING_KEY, self.model._cb_membrane_state)

    def test_target_changes_limits_and_corrupt_results(self):
        packer, result = self.pack()
        self.star.position = translation((30, 0, 0))
        with self.assertRaisesRegex(ValueError, "boundaries changed"):
            packer.check_targets()
        with self.assertRaises(ValueError):
            AnnularPacker(self.model, self.star, [dict(self.recipe[0], count=100001)])
        bad = copy.deepcopy(result)
        bad["groups"][0]["radius"] *= 2
        with self.assertRaises(ValueError):
            validate_result(bad)
        self.assertNotIn(PACKING_KEY, self.model._cb_membrane_state)

    def test_native_export_keeps_all_instances(self):
        from zipfile import ZipFile
        result = self.pack()[1]
        self.model.position = translation((40, 30, 20)) * rotation((1, 0, 0), 30)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fill.molx"
            info = export_molstar(self.model, result, path)
            self.assertEqual(info["particle_count"], 400)
            with ZipFile(path) as archive:
                state = json.loads(archive.read("state.json"))
            transforms = state["entries"][0]["snapshot"]["data"]["tree"]["transforms"]
            shapes = [entry for entry in transforms if entry["transformer"] == "ms-plugin.shape-from-ply"]
            self.assertEqual(len(shapes), 1)
            matrices = shapes[0]["params"]["transforms"]
            self.assertEqual(len(matrices), 400)

    def test_real_pdb_first_template_only(self):
        recipe = [dict(kind="protein", label="Ubiquitin", pdb_id="1UBQ", radius=1., count=25)]
        templates = prepare_templates(session, recipe)
        packer, result = self.pack(recipe=recipe, templates=templates)
        root = restore_packing(self.model, result)
        self.assertEqual(len(root.child_models()), 1)
        self.assertEqual(result["placed_count"], 25)
        with patch("src.annular_packing.fetch_protein", side_effect=AssertionError("cached")):
            self.assertEqual(prepare_templates(session, recipe, templates), templates)

    @unittest.skipUnless(session.ui.is_gui, "GUI required")
    def test_dialog_targets_recipe_and_escape(self):
        from src.annular_packing_ui import AnnularPackingDialog
        tool = CiliaBuilder2Tool(session, "CiliaBuilder2")
        dialog = AnnularPackingDialog(tool)
        try:
            dialog.show()
            dialog.membrane.setCurrentIndex(dialog.model_index(dialog.membrane, self.model))
            dialog.star.setCurrentIndex(dialog.model_index(dialog.star, self.star))
            dialog.filament_radius.setValue(15)
            dialog.table.cellWidget(0, 4).setValue(50)
            dialog.add_row(kind="protein")
            self.assertEqual(dialog.recipe()[1]["kind"], "protein")
            dialog.remove_row(dialog.table.cellWidget(1, 5))
            dialog.start()
            while dialog.packer is not None:
                dialog.tick()
            self.assertIn(PACKING_KEY, self.model._cb_membrane_state, dialog.status.text())
            second = buildmembrane_surface(session, "second target", (0, 0, 0), (0, 0, 1),
                                          300, 400, 20, distortion_level=0, distortion_seed=1)
            dialog.refresh()
            dialog.membrane.setCurrentIndex(dialog.model_index(dialog.membrane, second))
            dialog.table.cellWidget(0, 4).setValue(30)
            dialog.start()
            while dialog.packer is not None:
                dialog.tick()
            self.assertEqual(second._cb_membrane_state[PACKING_KEY]["placed_count"], 30)
            self.assertEqual(self.model._cb_membrane_state[PACKING_KEY]["placed_count"], 50)
            session.models.close([second])
            dialog.refresh()
            self.assertIs(dialog.membrane.currentData(), self.model)
            self.assertIn("50/50", dialog.status.text())
            dialog.start()
            dialog.reject()
            self.assertIsNone(dialog.packer)
            self.assertFalse(dialog.refresh_timer.isActive())
            self.assertFalse(dialog.pack_button.autoDefault())
        finally:
            dialog.reject()
            tool.delete()


result = unittest.TextTestRunner(stream=sys.__stderr__, verbosity=2).run(
    unittest.defaultTestLoader.loadTestsFromTestCase(AnnularTests))
if not result.wasSuccessful():
    raise RuntimeError("Annular packing regression checks failed")
