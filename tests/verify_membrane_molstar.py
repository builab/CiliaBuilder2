"""ChimeraX: runscript tests/verify_membrane_molstar.py (one test needs GUI)."""

import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from chimerax.geometry import Place, rotation, translation
from chimerax.surface import sphere_geometry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cmd import buildmembrane_surface
from src.membrane_cellpack import PACKING_KEY, SurfacePacker, restore_packing
from src.membrane_molecule import load_lipid
from src.membrane_molstar import export_membrane_molstar
from src.membrane_recipe import RecipePacker, default_recipe, template_key


def read_ply(data):
    header, body = data.decode("ascii").split("end_header\n", 1)
    nv = int(next(s for s in header.splitlines() if s.startswith("element vertex ")).split()[-1])
    nf = int(next(s for s in header.splitlines() if s.startswith("element face ")).split()[-1])
    lines = body.splitlines()
    vertices = np.loadtxt(io.StringIO("\n".join(lines[:nv])))
    faces = np.loadtxt(io.StringIO("\n".join(lines[nv:])), dtype=int)
    assert len(faces) == nf and np.all(faces[:, 0] == 3)
    return vertices[:, :3], vertices[:, 3:], faces[:, 1:]


def read_instances(archive, entity):
    values = []
    for key, width in (("positions", 3), ("rotations", 4)):
        ref = entity["instances"][key]["data"]
        view = ref["view"]
        raw = archive.read(ref["file"])
        data = raw[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]
        values.append(np.frombuffer(data, dtype="<f4").reshape((-1, width)))
    return values


def rotate_quaternion(points, q):
    # Independent XYZW check, not the SciPy conversion used by the exporter.
    xyz, w = q[:3].astype(float), float(q[3])
    return points + 2*np.cross(xyz, np.cross(xyz, points) + w*points)


class MolstarTests(unittest.TestCase):
    def setUp(self):
        self.before = set(session.models.list())
        session.selection.clear()
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.model = buildmembrane_surface(session, "Mixed membrane", (12, 34, 56), (1, 2, 3),
                        120, 120, 24, distortion_level=.6, distortion_seed=1, tip_dome_enabled=True)
        self.tool = SimpleNamespace(session=session)
        source = self.folder / "lipid.pdb"
        source.write_text("HETATM    1  C1  LIP A   1       0.000   0.000   0.000  1.00  0.00           C\n"
                          "HETATM    2  C2  LIP A   1       1.000   0.000  -3.000  1.00  0.00           C\n"
                          "HETATM    3  O3  LIP A   1       0.000   1.000  -6.000  1.00  0.00           O\nEND\n")
        self.recipe = default_recipe(5)
        self.recipe[0].update(source="file", file_path=str(source), residue_name="", amount=60.,
                              label="Lipid \u03b1 / ../not-a-filename")
        self.recipe[1].update(enabled=True, pdb_id="1AFO", amount=20.)
        self.recipe.append(dict(key="beads", label="Bead", kind="other", enabled=True,
                                amount=40., radius=4., region="both", axis="Z", pdb_id=""))
        lipid = load_lipid(session, self.recipe[0])
        v, n, t = sphere_geometry(80)
        v = v * [6, 8, 14] + [1, 2, -1]
        protein = dict(pdb_id="1AFO", axis="Z", vertices=v.tolist(), normals=n.tolist(), triangles=t.tolist(),
                       radius=float(np.linalg.norm(v, axis=1).max()),
                       footprint_radius=float(np.linalg.norm(v[:, :2], axis=1).max()))
        self.templates = {template_key(self.recipe[0]): lipid, template_key(self.recipe[1]): protein}
        source.unlink()  # Export must work offline, without the original lipid file.

    def tearDown(self):
        created = set(session.models.list()) - self.before
        session.models.close([m for m in created if m.parent not in created])
        self.temp.cleanup()

    def pack(self, limit=150):
        packer = RecipePacker(self.model, self.recipe, self.templates, limit, 17)
        while not packer.step():
            pass
        return packer.result()

    def test_mixed_meshes_world_placements_colors_and_scene_unchanged(self):
        result = self.pack()
        root = restore_packing(self.model, result)
        self.model.position = translation((123, -234, 345)) * rotation((1, 2, -3), 67)
        before = copy.deepcopy(result)
        models = list(session.models.list())
        mask = self.model.triangle_mask.copy()
        with patch("src.membrane_recipe.RecipePacker", side_effect=AssertionError("No repacking")), \
             patch.object(session.open_command, "open_data", side_effect=AssertionError("No fetching")):
            path = self.folder / "mixed.zip"
            exported = export_membrane_molstar(self.tool, self.model, result, path)
        self.assertEqual(result, before)
        self.assertEqual(list(session.models.list()), models)
        np.testing.assert_array_equal(mask, self.model.triangle_mask)
        self.assertEqual(exported["particle_count"], result["placed_count"])
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(len(manifest["entities"]), 3)
            count = 0
            for entity, group, drawing in zip(manifest["entities"], result["groups"], root.child_models()):
                self.assertTrue(group["positions"])
                self.assertEqual(entity["color"], group["color"][:3])
                self.assertEqual(entity["label"], group["label"])
                self.assertEqual(entity["sizeFactor"], 1)
                v, n, t = read_ply(archive.read(entity["file"]))
                np.testing.assert_allclose(v, drawing.vertices, atol=1e-6)
                np.testing.assert_allclose(n, drawing.normals, atol=1e-6)
                np.testing.assert_array_equal(t, drawing.triangles)
                positions, quaternions = read_instances(archive, entity)
                self.assertEqual(len(positions), len(group["positions"]))
                np.testing.assert_allclose(np.linalg.norm(quaternions, axis=1), 1., atol=1e-6)
                for i in range(len(positions)):
                    expected = (self.model.scene_position * drawing.positions[i]).transform_points(v)
                    actual = rotate_quaternion(v, quaternions[i]) + positions[i]
                    np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)
                count += len(positions)
            self.assertEqual(count, manifest["ciliabuilder"]["particle_count"])
            self.assertTrue(all(not name.startswith("/") and ".." not in name for name in archive.namelist()))
            self.assertEqual(sum(name.endswith(".ply") for name in archive.namelist()), 3)
        fixture = os.environ.get("CB_MOLSTAR_FIXTURE_DIR")
        if fixture:
            folder = Path(fixture)
            folder.mkdir(parents=True, exist_ok=True)
            export_membrane_molstar(self.tool, self.model, result, folder / "mixed_membrane.zip")

    def test_chunked_binary_is_identical(self):
        result = self.pack()
        a, b = self.folder / "a.zip", self.folder / "b.zip"
        export_membrane_molstar(self.tool, self.model, result, a)
        with patch("src.membrane_molstar.BLOCK_SIZE", 7):
            export_membrane_molstar(self.tool, self.model, result, b)
        with ZipFile(a) as left, ZipFile(b) as right:
            self.assertEqual(left.namelist(), right.namelist())
            for name in left.namelist():
                self.assertEqual(left.read(name), right.read(name))

    def test_native_session_contains_all_world_copies_and_assets(self):
        self.recipe[1]["height_offset"] = -6.5
        result = self.pack()
        root = restore_packing(self.model, result)
        self.model.position = translation((123, -234, 345)) * rotation((1, 2, -3), 67)
        before, models = copy.deepcopy(result), list(session.models.list())
        path = self.folder / "mixed.molx"
        with patch("src.membrane_recipe.RecipePacker", side_effect=AssertionError("No repacking")), \
             patch.object(session.open_command, "open_data", side_effect=AssertionError("No fetching")):
            saved = export_membrane_molstar(self.tool, self.model, result, path)
        self.assertEqual(result, before)
        self.assertEqual(list(session.models.list()), models)
        self.assertEqual(saved["particle_count"], result["placed_count"])
        with ZipFile(path) as archive:
            state = json.loads(archive.read("state.json"))
            assets = dict(json.loads(archive.read("assets.json")))
            self.assertNotIn("manifest.json", archive.namelist())
            snapshot = state["entries"][0]["snapshot"]
            self.assertEqual(state["current"], snapshot["id"])
            self.assertEqual(snapshot["camera"]["focus"]["targets"], [{}])
            nodes = snapshot["data"]["tree"]["transforms"]
            refs = set()
            for node in nodes:
                self.assertTrue(node["ref"] == "-=root=-" or node["parent"] in refs)
                refs.add(node["ref"])
                self.assertNotIn("mesoscale", node["transformer"])
            total = 0
            for index, drawing in enumerate(root.child_models()):
                read, ply, shape, representation = nodes[1+4*index:5+4*index]
                asset = read["params"]["file"]
                self.assertEqual(assets[asset["id"]], asset)
                v, n, t = read_ply(archive.read("assets/" + asset["id"]))
                np.testing.assert_allclose(v, drawing.vertices, atol=1e-6)
                np.testing.assert_array_equal(t, drawing.triangles)
                transforms = np.asarray(shape["params"]["transforms"]).reshape((-1, 4, 4)).transpose(0, 2, 1)
                self.assertEqual(len(transforms), len(drawing.positions))
                for matrix, place in zip(transforms, drawing.positions):
                    expected = (self.model.scene_position * place).transform_points(v)
                    np.testing.assert_allclose(v @ matrix[:3, :3].T + matrix[:3, 3], expected, atol=1e-6)
                    np.testing.assert_array_equal(matrix[3], [0, 0, 0, 1])
                color = result["groups"][index]["color"]
                self.assertEqual(representation["params"]["coloring"]["params"]["color"],
                                 color[0] << 16 | color[1] << 8 | color[2])
                self.assertFalse(representation["params"]["renderMerged"])
                total += len(transforms)
            self.assertEqual(total, result["placed_count"])
            self.assertEqual(len(assets), len(result["groups"]))
        fixture = os.environ.get("CB_MOLSTAR_FIXTURE_DIR")
        if fixture:
            export_membrane_molstar(self.tool, self.model, result, Path(fixture) / "mixed_membrane.molx")

    def test_native_matrix_chunking_empty_groups_and_atomic_failure(self):
        result = self.pack(limit=1)
        path = self.folder / "single.molx"
        with patch("src.membrane_molstar_session.BLOCK_SIZE", 1):
            export_membrane_molstar(self.tool, self.model, result, path)
        with ZipFile(path) as archive:
            state = json.loads(archive.read("state.json"))
            self.assertEqual(state["ciliabuilder"]["particle_count"], 1)
            self.assertEqual(state["ciliabuilder"]["ingredient_count"], 1)
            self.assertEqual(len(json.loads(archive.read("assets.json"))), 1)
        original = path.read_bytes()
        with patch("src.membrane_molstar_session._matrix_blocks", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                export_membrane_molstar(self.tool, self.model, result, path)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(list(self.folder.glob(".molstar-*")))

        result = self.pack()
        export_membrane_molstar(self.tool, self.model, result, path)
        chunked = self.folder / "chunked.molx"
        with patch("src.membrane_molstar_session.BLOCK_SIZE", 7):
            export_membrane_molstar(self.tool, self.model, result, chunked)
        matrices, refs = [], []
        for filename in (path, chunked):
            with ZipFile(filename) as archive:
                state = json.loads(archive.read("state.json"))
                refs.append({n["ref"] for n in state["entries"][0]["snapshot"]["data"]["tree"]["transforms"]
                             if n["ref"] != "-=root=-"})
                matrices.append([n["params"]["transforms"]
                    for n in state["entries"][0]["snapshot"]["data"]["tree"]["transforms"]
                    if n["transformer"] == "ms-plugin.shape-from-ply"])
        self.assertEqual(matrices[0], matrices[1])
        self.assertFalse(refs[0] & refs[1], "Successive sessions must not reuse cached mesh state nodes")

    def test_empty_groups_are_omitted(self):
        result = self.pack(limit=1)
        path = self.folder / "one.zip"
        export_membrane_molstar(self.tool, self.model, result, path)
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(len(manifest["entities"]), 1)
            self.assertEqual(manifest["ciliabuilder"]["particle_count"], 1)

    def test_legacy_beads_and_half_turn(self):
        classes = [dict(suffix="lipids", label="Legacy", role="lipid", particle_radius=3.,
                        abundance_weight=1., target_percentage=100.,
                        color=(214, 196, 128, 255))]
        packer = SurfacePacker(self.model, classes, 20, 1)
        while not packer.step():
            pass
        result = packer.result()
        self.model.position = rotation((0, 1, 0), 180)
        path = self.folder / "legacy.zip"
        export_membrane_molstar(self.tool, self.model, result, path)
        with ZipFile(path) as archive:
            entity = json.loads(archive.read("manifest.json"))["entities"][0]
            positions, quaternions = read_instances(archive, entity)
            expected = self.model.scene_position.transform_points(np.array(result["groups"][0]["positions"]))
            np.testing.assert_allclose(positions, expected, atol=1e-5)
            np.testing.assert_allclose(rotate_quaternion(np.eye(3), quaternions[0]),
                                       self.model.scene_position.transform_vectors(np.eye(3)), atol=1e-6)

    def test_invalid_stale_closed_and_scaled_inputs_do_not_write(self):
        result = self.pack()
        path = self.folder / "invalid.zip"
        for key, value in (("mesh_digest", "stale"), ("placed_count", 999999)):
            with self.assertRaises(ValueError):
                export_membrane_molstar(self.tool, self.model, dict(result, **{key: value}), path)
            self.assertFalse(path.exists())
        with self.assertRaises(ValueError):
            export_membrane_molstar(self.tool, self.model, result, self.folder / "not-a-zip.cif")
        self.model.position = Place(matrix=((2, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0)))
        with self.assertRaisesRegex(ValueError, "rigid"):
            export_membrane_molstar(self.tool, self.model, result, path)
        session.models.close([self.model])
        with self.assertRaises(ValueError):
            export_membrane_molstar(self.tool, self.model, result, path)
        self.assertFalse(path.exists())

    def test_failed_write_is_atomic_and_leaves_no_temporary_archive(self):
        result = self.pack()
        path = self.folder / "existing.zip"
        path.write_bytes(b"existing user file")
        with patch("src.membrane_molstar._write_instances", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                export_membrane_molstar(self.tool, self.model, result, path)
        self.assertEqual(path.read_bytes(), b"existing user file")
        self.assertFalse(list(self.folder.glob(".molstar-*")))

    @unittest.skipUnless(session.ui.is_gui, "GUI required")
    def test_gui_target_cancel_running_and_stale_export(self):
        from Qt.QtWidgets import QApplication
        from src.tool import CiliaBuilder2Tool
        from src.membrane_cellpack_ui import MembraneCellpackDialog
        tool = CiliaBuilder2Tool(session, "CiliaBuilder2")
        dialog = MembraneCellpackDialog(tool, self.model)
        try:
            self.assertFalse(dialog.molstar_button.isEnabled())
            self.assertFalse(dialog.molstar_button.autoDefault())
            restore_packing(self.model, self.pack())
            dialog._refresh_targets()
            self.assertTrue(dialog.molstar_button.isEnabled())
            path = str(self.folder / "gui.zip")
            with patch("Qt.QtWidgets.QFileDialog.getSaveFileName", return_value=("", "")):
                dialog.export_molstar()
            self.assertFalse(Path(path).exists())
            other = buildmembrane_surface(session, "Unpacked target", (0, 0, 0), (0, 0, 1), 40, 60, 10)
            QApplication.processEvents()
            dialog.target.setCurrentIndex(dialog.target.findData(other))
            self.assertFalse(dialog.molstar_button.isEnabled())
            dialog.target.setCurrentIndex(dialog.target.findData(self.model))
            dialog._set_running(True)
            self.assertFalse(dialog.molstar_button.isEnabled())
            with patch("Qt.QtWidgets.QFileDialog.getSaveFileName") as prompt:
                dialog.export_molstar()
                prompt.assert_not_called()
            dialog._set_running(False)

            def choose_file(*args):
                dialog.target.setCurrentIndex(dialog.target.findData(other))
                return path, ""

            with patch("Qt.QtWidgets.QFileDialog.getSaveFileName", side_effect=choose_file):
                dialog.export_molstar()
            with ZipFile(path) as archive:
                self.assertEqual(json.loads(archive.read("manifest.json"))["label"], self.model.name)
            self.assertEqual(len(tool._history_undo_stack), 0)
            dialog.target.setCurrentIndex(dialog.target.findData(self.model))

            original = Path(path).read_bytes()
            with patch("Qt.QtWidgets.QFileDialog.getSaveFileName", return_value=(path[:-4], "Mesoscale Explorer package (*.zip)")), \
                 patch.object(session.logger, "error"):
                dialog.export_molstar()
            self.assertIn("already exists", dialog.status.text())
            self.assertEqual(Path(path).read_bytes(), original)

            native = str(self.folder / "native")
            with patch("Qt.QtWidgets.QFileDialog.getSaveFileName", return_value=(native, "")) as prompt:
                dialog.export_molstar()
            self.assertEqual(prompt.call_args.args[2], "membrane_molstar.molx")
            with ZipFile(native + ".molx") as archive:
                self.assertIn("state.json", archive.namelist())
            self.assertIn("Mol* Viewer (.molx)", dialog.status.text())

            def replace_packing(*args):
                self.model._cb_membrane_state[PACKING_KEY] = copy.deepcopy(
                    self.model._cb_membrane_state[PACKING_KEY])
                return path, ""

            with patch("Qt.QtWidgets.QFileDialog.getSaveFileName", side_effect=replace_packing), \
                 patch.object(session.logger, "error"):
                dialog.export_molstar()
            self.assertIn("Packing changed", dialog.status.text())
            self.assertEqual(Path(path).read_bytes(), original)

            def delete_target(*args):
                session.models.close([self.model])
                return path, ""

            original = Path(path).read_bytes()
            with patch("Qt.QtWidgets.QFileDialog.getSaveFileName", side_effect=delete_target), \
                 patch.object(session.logger, "error"):
                dialog.export_molstar()
            self.assertIn("closed", dialog.status.text())
            self.assertEqual(Path(path).read_bytes(), original)
        finally:
            dialog.reject()
            tool.delete()


result = unittest.TextTestRunner(stream=sys.__stderr__, verbosity=2).run(
    unittest.defaultTestLoader.loadTestsFromTestCase(MolstarTests))
if not result.wasSuccessful():
    raise RuntimeError("Mol* membrane export checks failed")
