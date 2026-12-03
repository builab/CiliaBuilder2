"""ChimeraX: runscript tests/verify_assembly_packing.py. No network required."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from chimerax.core.models import Model, Surface
from chimerax.geometry import Places, rotation, translation
from chimerax.surface import sphere_geometry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.assembly_export import export_assembly
from src.cmd import _ensure_cb_map_group, buildmembrane_surface
from src.membrane_cellpack import restore_packing, validate_result
from src.membrane_protein import load_protein_file
from src.membrane_recipe import RecipePacker, default_recipe, template_key
from src.packing_obstacles import SceneObstacles


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        self.before = set(session.models.list())
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.model = buildmembrane_surface(session, "wall", (0,0,0), (0,0,1), 120, 120, 20,
                                           distortion_level=0, distortion_seed=1)
        self.maps = _ensure_cb_map_group(session)
        self.root = Model("attachment", session)
        self.root._cb_generated_attached = True
        self.maps.add([self.root])
        self.root.positions = Places([translation((48,0,0)), translation((-48,0,0))])
        self.body = Surface("nested body", session)
        v,n,t = sphere_geometry(80)
        self.body.set_geometry(v*25,n,t)
        self.root.add([self.body])
        self.poses = [translation((0,0,z)) for z in (-30,30)]
        self.body.positions = Places(self.poses)
        self.body.colors = np.array([[220,0,0,255],[0,220,0,255]], np.uint8)
        self.maps.parent.position = translation((170,-20,50)) * rotation((1,2,3), 57)

    def tearDown(self):
        created = set(session.models.list())-self.before
        session.models.close([m for m in created if m.parent not in created])
        self.temp.cleanup()

    def pack(self, recipe=None, templates=None):
        p = RecipePacker(self.model, recipe or default_recipe(5), templates, 140, 3)
        while not p.step():
            pass
        return p

    def test_world_instances_export_and_atomic_replace(self):
        archive = Surface("archived original", session)
        archive.set_geometry(*sphere_geometry(80))
        archive._cb_attach_source = True
        self.maps.add([archive])
        path = self.path/"mixed.molx"
        self.assertEqual(export_assembly(session, path), 5)  # guide and four mesh instances
        packed = self.pack().result()
        restore_packing(self.model, packed)
        self.assertEqual(export_assembly(session, path), packed["placed_count"]+4)
        with ZipFile(path) as z:
            state = json.loads(z.read("state.json"))
            nodes = state["entries"][0]["snapshot"]["data"]["tree"]["transforms"]
            shapes = [n["params"] for n in nodes if n["transformer"].endswith("shape-from-ply")]
            self.assertFalse(any("archived original" in n["label"] for n in shapes))
            actual = [np.array(pose).reshape(4,4).T[:3] for n in shapes if "nested body" in n["label"]
                      for pose in n["transforms"]]
            expected = [(self.maps.parent.position * p * q).matrix for p in self.root.positions for q in self.poses]
            self.assertEqual(len(actual), len(expected))
            for matrix in expected:
                self.assertEqual(sum(np.allclose(x,matrix) for x in actual), 1)
            self.assertEqual(state["ciliabuilder"]["instance_count"], packed["placed_count"]+4)
        original = path.read_bytes()
        self.maps.parent.display = False
        with self.assertRaisesRegex(ValueError, "No displayed"):
            export_assembly(session, path)
        self.assertEqual(original, path.read_bytes())

    def test_hidden_bodies_and_stale_layout(self):
        self.root.display = False
        obstacles = SceneObstacles(self.model)
        self.assertEqual(obstacles.clear(np.array([[48,0,30],[48,0,-30],[-48,0,30],[0,0,0]]), 3).tolist(),
                         [False,False,False,True])
        p = self.pack()
        points = np.array(p.result()["groups"][0]["positions"])
        # Independent sphere/sphere check on the complete four-copy geometry.
        for x in (-48,48):
            for z in (-30,30):
                self.assertGreater(np.linalg.norm(points-[x,0,z], axis=1).min(), 25+5)
        self.root.position = translation((0,0,0))
        with self.assertRaisesRegex(ValueError, "changed during packing"):
            p.result()

    def test_glb_round_trip_nested_world_placements_and_both_mesh_ingredient_types(self):
        import struct
        from src.membrane_molecule import load_lipid
        path = self.path/"nested.glb"
        self.model.display = False
        self.assertEqual(export_assembly(session,path), 4)
        self.model.display = True
        raw = path.read_bytes()
        magic, version, length, chunk, tag = struct.unpack("<4sIII4s",raw[:20])
        self.assertEqual((magic,version,length,tag),(b"glTF",2,len(raw),b"JSON"))
        spec = json.loads(raw[20:20+chunk])
        self.assertEqual(len(spec["meshes"]),2)
        poses = [(self.maps.parent.position*p*q).matrix for p in self.root.positions for q in self.poses]
        for node in (n for n in spec["nodes"] if "mesh" in n):
            matrix = np.array(node["matrix"]).reshape(4,4).T[:3]
            self.assertTrue(any(np.allclose(matrix,p) for p in poses))
        stl = self.path/"local.stl"
        stl.write_text("solid lipid\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 6 0 0\n"
                       "vertex 0 4 1\nendloop\nendfacet\nendsolid lipid\n")
        before = set(session.models.list())
        for source in (stl,path):
            recipe = default_recipe(5)
            templates = {}
            for e in recipe:
                e.update(source="file", file_path=str(source), enabled=True)
                template = (load_lipid if e["kind"]=="lipid" else load_protein_file)(session,e)
                self.assertEqual(template["template_kind"], "ingredient-mesh")
                self.assertEqual(len(template["triangles"]), 1 if source == stl else 4*len(self.body.triangles))
                if source == path:
                    v = np.asarray(template["vertices"])
                    actual = np.concatenate([self.body.vertices @ p[:,:3].T+p[:,3] for p in poses])
                    np.testing.assert_allclose(np.ptp(v,axis=0),np.ptp(actual,axis=0),atol=2e-4)
                templates[template_key(e)] = template
            if source == stl:
                pack = self.pack(recipe, templates).result()
                validate_result(pack)
                for g in pack["groups"]:
                    self.assertTrue(g["positions"])
                restore_packing(self.model,pack)
                self.assertEqual(export_assembly(session,self.path/"packed.glb"),pack["placed_count"]+4)
                source.unlink()
                validate_result(json.loads(json.dumps(pack)))
                from src.membrane_cellpack import clear_packing
                clear_packing(self.model)
        self.assertEqual(set(session.models.list()),before)

    def test_real_star_instanced_volume_and_unrelated_scene_exclusion(self):
        from chimerax.map import volume_from_grid_data
        from chimerax.map_data import ArrayGridData
        from src.cmd import cbstraight
        from src.map import cbsubmap_impl
        values = np.zeros((12,12,12), np.float32)
        values[3:9,3:9,3:9] = 1
        volume = volume_from_grid_data(ArrayGridData(values, name="density"), session, show_dialog=False)
        volume.set_parameters(surface_levels=[.5])
        star = cbstraight(session, length=100, radius=45, spacing=50, show_arrows=False)
        cbsubmap_impl(session, star, volume.id_string, close_source=False, single_big_object=True)
        star.display = False
        p = self.pack()
        self.assertGreater(len(p.obstacles.groups), 1)
        packed = p.result()
        restore_packing(self.model, packed)
        n = len(star._cb_star_rows)
        self.assertEqual(export_assembly(session, self.path/"density.molx"), n+4+packed["placed_count"])

    @unittest.skipUnless(session.ui.is_gui, "GUI required")
    def test_protein_file_button_and_saved_recipe(self):
        from src.membrane_cellpack_ui import MembraneCellpackDialog
        from src.tool import CiliaBuilder2Tool
        tool = CiliaBuilder2Tool(session, "CiliaBuilder2")
        dialog = MembraneCellpackDialog(tool, self.model)
        try:
            row = dialog.rows[1]
            row["source"].setCurrentIndex(row["source"].findData("file"))
            with patch("Qt.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(self.path/"file.pdb"), "")):
                row["browse"].click()
            saved = dialog.recipe()[1]
            self.assertEqual((saved["source"],saved["file_path"],saved["pdb_id"]), ("file",str(self.path.resolve()/"file.pdb"),""))
            row["source"].setCurrentIndex(row["source"].findData("pdb"))
            self.assertNotIn("file_path",dialog.recipe()[1])
        finally:
            dialog.reject()
            tool.delete()

    def test_local_protein_and_lipid_offline_and_mixed(self):
        path = self.path/"local.pdb"
        records = []
        for i in range(9):
            for name, off in (("N",(0,0,0)),("CA",(1.3,.6,0)),("C",(2.5,0,0)),("O",(2.8,-1,0))):
                x,y,z = np.array(off) + [3.7*i, np.sin(i), np.cos(i)]
                records.append(f"ATOM  {len(records)+1:5d} {name:4s} ALA A{i+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 10.00           {name[0]}\n")
        path.write_text("".join(records)+"END\n")
        recipe = default_recipe(6)
        protein = recipe[1]
        protein.update(source="file", file_path=str(path), enabled=True, amount=25., height_offset=8)
        templates = {template_key(protein): load_protein_file(session, protein)}
        structures, _ = session.open_command.open_data(str(path))
        atom_copy = structures[0]
        self.maps.add([atom_copy])
        atom_copy._cb_generated_attached = True
        atom_copy.position = translation((0,200,0))
        obstacles = SceneObstacles(self.model)
        self.assertFalse(obstacles.clear(np.array([atom_copy.atoms.coords[0]+[0,200,0]]), 1)[0])
        self.assertGreater(export_assembly(session,self.path/"atoms.glb"),5)
        recipe.append(dict(protein, key="flipped", axis="-Z", height_offset=-9))
        lipid = self.path/"lipid.pdb"
        lipid.write_text("HETATM    1  C1  LIP A   1       0.000   0.000   0.000  1.00  0.00           C\n"
                         "HETATM    2  C2  LIP A   1       1.000   0.000  -3.000  1.00  0.00           C\n"
                         "HETATM    3  O3  LIP A   1       0.000   1.000  -6.000  1.00  0.00           O\nEND\n")
        from src.membrane_molecule import load_lipid, atom_positions
        recipe[0].update(source="file", file_path=str(lipid))
        templates[template_key(recipe[0])] = load_lipid(session, recipe[0])
        path.unlink()
        lipid.unlink()
        with patch.object(session.open_command, "open_data", side_effect=AssertionError("unexpected open")):
            result = json.loads(json.dumps(self.pack(recipe,templates).result()))
            validate_result(result)
            restore_packing(self.model, result)
            export_assembly(session, self.path/"offline.molx")
        for group in result["groups"]:
            self.assertTrue(group["positions"])
            if group["role"] == "lipid":
                tmp = templates[group["template_key"]]
                points = atom_positions(tmp, group["positions"], group["normals"], group["spins"])
                radii = np.asarray(tmp["atom_radii"])
            else:
                points = np.array(group["positions"])
                radii = group["radius"]
            for x in (-48,48):
                for z in (-30,30):
                    self.assertTrue(np.all(np.linalg.norm(points-[x,0,z],axis=-1) > 25+radii))


result = unittest.TextTestRunner(stream=sys.__stderr__, verbosity=2).run(
    unittest.defaultTestLoader.loadTestsFromTestCase(AssemblyTests))
if not result.wasSuccessful():
    raise RuntimeError("Assembly packing/export checks failed")
