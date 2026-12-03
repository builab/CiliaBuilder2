"""ChimeraX runscript: collision masks, device policies, no-device and mid-batch fallback."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from chimerax.surface import sphere_geometry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.membrane_collision import ProteinMesh, outside_protein_meshes
from src.membrane_gpu import CollisionDevice
from src.packing_pairs import PairContacts


class DeviceTests(unittest.TestCase):
    def setUp(self):
        v, _, t = sphere_geometry(320)
        rng = np.random.default_rng(420)
        self.points = list(rng.uniform(-25, 25, (6000,3)))
        self.groups = []
        for scales, centers in [([8,19,10], [[0.,0.,0.],[21.,2.,0.]]), ([10,8,14], [[-12.,0.,0.]])]:
            mesh = ProteinMesh(v*scales, t)
            self.groups.append((cKDTree(centers), np.tile(np.eye(3), (len(centers),1,1)), mesh, max(scales)))
            # Tangencies and near-edge ray hits must not be rounded into free space.
            a,b,c = mesh.vertices[t[0]].astype(float)
            n = np.cross(b-a,c-a); n /= np.linalg.norm(n)
            self.points.extend(np.asarray(centers[0]) + (a+b+c)/3 +
                               (2.002+mesh.tolerance+np.array([-1e-5,0,1e-5]))[:,None]*n)
            self.points.extend(np.asarray(centers[0]) + mesh.vertices[:20] - [1.,.37139067,.69473891])
        self.points = np.asarray(self.points)
        self.expected = np.ones(len(self.points), bool)
        for tree, rotations, mesh, radius in self.groups:
            self.expected &= outside_protein_meshes(self.points, tree, rotations, mesh, radius, 2., .002)

    def check_real(self, mode):
        device = CollisionDevice()
        device.mode = mode
        try:
            device.open([g[2] for g in self.groups])
            if device.driver is None:
                self.skipTest(mode+" GPU unavailable")
            pairs = PairContacts(device, [dict(suffix="a", template_key=None, radius=1.)], {})
            hull = np.array([[1.,0.,0.],[-1.,0.,0.]])
            pairs.register_hull(hull)
            try:
                poses = np.zeros((3,3,4))
                poses[:,:,:3] = np.eye(3)
                poses[:,0,3] = [1.,2.001,3.]
                np.testing.assert_array_equal(pairs._clear("a","a",poses), [False,True,True])
                axis = np.repeat(hull[:1],3,axis=0)
                np.testing.assert_array_equal(
                    pairs.separated(hull,hull,axis,-axis,poses[:,0,3],.001), [False,False,True])
                self.assertIsNotNone(pairs.driver)
                self.assertGreaterEqual(device.cpu_checks,2)
            finally:
                pairs.close()
            for parity in (False, True):
                device.driver.parity = parity
                device.driver.batch = 257
                np.testing.assert_array_equal(device.clear(self.points, self.groups, 2.), self.expected)
                self.assertIsNotNone(device.driver, "Unexpected runtime fallback")
                self.assertGreater(device.dispatches, 1)
                self.assertEqual(device.label, "GPU")
        finally:
            device.close()
        self.assertIsNone(device.driver)
        self.assertFalse(device.roots)

    def test_metal_both_work_splits(self):
        self.check_real("metal")

    def test_opencl_both_work_splits(self):
        self.check_real("opencl")

    def test_pair_device_loss_replays_complete_batch(self):
        from unittest.mock import Mock
        device = CollisionDevice()
        device.mode = "auto"
        pairs = PairContacts(device, [dict(suffix="a", template_key=None, radius=1.)], {})
        driver = Mock(batch=2)
        driver.name = "test"
        driver.run.side_effect = [np.array([-1,1]), RuntimeError("device lost")]
        poses = np.zeros((4,3,4))
        poses[:,:,:3] = np.eye(3)
        poses[:,0,3] = [1.,3.,4.,0.]
        with patch("src.membrane_gpu._drivers", return_value=[lambda source: driver]):
            actual = pairs._clear("a","a",poses)
        np.testing.assert_array_equal(actual, [False,True,True,False])
        driver.close.assert_called_once()
        self.assertIsNone(pairs.driver)
        self.assertEqual(device.label, "CPU")
        self.assertIn("retried",device.name)

    def test_missing_device(self):
        device = CollisionDevice()
        device.mode = "auto"
        with patch("src.membrane_gpu._drivers", return_value=[]) as probe:
            for _ in range(2):
                np.testing.assert_array_equal(device.clear(self.points, self.groups, 2.), self.expected)
            probe.assert_called_once()
        self.assertIn("CPU", device.name)
        self.assertEqual(device.label, "CPU")

    def test_device_loss_after_partial_batch_retries_all_points(self):
        class Failing:
            name, parity, batch = "test", True, 31
            def __init__(self, source):
                self.called = self.closed = 0
            def prepare(self, nodes, vertices):
                pass
            def run(self, queries, params):
                self.called += 1
                if self.called > 1:
                    raise RuntimeError("device lost")
                return np.zeros(len(queries), dtype=np.int32)
            def close(self):
                self.closed += 1
        fake = Failing("")
        device = CollisionDevice()
        device.mode = "auto"
        with patch("src.membrane_gpu._drivers", return_value=[lambda source: fake]):
            np.testing.assert_array_equal(device.clear(self.points, self.groups, 2.), self.expected)
            self.assertEqual((fake.called, fake.closed), (2,1))
            self.assertIn("retried", device.name)
            self.assertEqual(device.label, "CPU")
            self.assertIsNone(device.driver)
        device.close()
        self.assertEqual(fake.closed, 1)

    def test_incorrect_driver_decision_falls_back(self):
        class Wrong:
            name, parity, batch = "test", True, 128
            def __init__(self, source):
                pass
            def prepare(self, nodes, vertices):
                pass
            def run(self, queries, params):
                return np.ones(len(queries), dtype=np.int32)
            def close(self):
                pass
        device = CollisionDevice()
        device.mode = "auto"
        with patch("src.membrane_gpu._drivers", return_value=[Wrong]):
            mask = device.clear(np.zeros((2,3)), self.groups, 2.)
        self.assertFalse(mask.any())
        self.assertIsNone(device.driver)
        self.assertIn("retried", device.name)


result = unittest.TextTestRunner(stream=sys.__stderr__, verbosity=2).run(
    unittest.defaultTestLoader.loadTestsFromTestCase(DeviceTests))
if not result.wasSuccessful():
    raise RuntimeError("GPU packing regression checks failed")
