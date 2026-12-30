import csv
import json
import tempfile
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np

from simgen import make
from simgen.association import associate
from simgen.legacy import infer_scene
from simgen.compiler import compile_scene
from simgen.data import calibration, fk
from simgen.fracture import identify, read_model
from simgen.mesh import bake
from simgen.vision import project


def fixture():
    a = np.array([-1.28, 1.9, -2.11, 0, -0.4, 0, 0.055])
    pose = fk(a[:6])
    center = pose[:3, 3] + 0.14 * pose[:3, 2]
    tr = dict(
        tcp=np.array([center, center + [-0.18, 0, 0]]), actions=[a], poses=[pose, pose]
    )
    s = infer_scene(tr, calibration(), dict(close=0, release=1), [], "fixture")
    s["fruits"].append(
        dict(
            id="fruit_02",
            position=(center + [0.085, 0, 0]).tolist(),
            radius=0.015,
            mass=0.018,
        )
    )
    return s


class Extensions(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_association_with_occlusion_and_duplicate(self):
        s = fixture()
        K = np.array(s["calibration"]["K"])
        positions = np.array([f["position"] for f in s["fruits"]])
        s["fruits"] = s["fruits"][:1]
        cams = np.repeat(np.eye(4)[None], 7, axis=0)
        cams[:, :3, 3] = positions[0] + [0, 0, -0.4]
        cams[:, 0, 3] += np.linspace(-0.06, 0.06, len(cams))
        obs = []
        for i, c in enumerate(cams):
            for j, x in enumerate(positions):
                if j == 1 and i == 3:
                    continue
                obs.append(
                    dict(
                        label="fruit",
                        radius=19,
                        mask=f"{i}_{j}",
                        frame=i,
                        center=project(x, c, K),
                    )
                )
            obs.append(dict(obs[-1], mask=f"duplicate_{i}"))
        associate(s, obs, cams, len(cams))
        self.assertEqual(len(s["fruits"]), 2)
        self.assertEqual(len(s["fruits"][1]["views"]), 6)
        np.testing.assert_allclose(s["fruits"][1]["position"], positions[1], atol=1e-4)

    def test_pull_trials_and_rejection(self):
        csv_path = self.root / "samples.csv"
        with csv_path.open("w") as stream:
            w = csv.writer(stream)
            w.writerow(["trial", "t", "force_n"])
            for k, peak in enumerate([0.5, 1.0, 1.5, 2.0]):
                for i in range(100):
                    value = 0 if i < 20 or (i >= 60 and k != 3) else peak
                    w.writerow([k, i / 100, 0.15 + value])
        result = identify(csv_path)
        self.assertAlmostEqual(result["break_force_n"], 1.0)
        self.assertIn("3", result["rejected"])
        p = self.root / "model.json"
        p.write_text(json.dumps(result))
        self.assertEqual(read_model(p), result)
        csv_path.write_text("trial,t,force_n\n1,0,0\n")
        with self.assertRaises(ValueError):
            identify(csv_path)

    def env(self, s):
        compile_scene(s, self.root)
        e = make(self.root)
        self.addCleanup(e.close)
        return e

    def test_independent_fruit_and_reset(self):
        e = self.env(fixture())
        a = np.array(e.scene["initial_action"])
        a[6] = 0.024
        e.reset(options={"target": "fruit_02"})
        for i in range(140):
            if i > 50:
                a[1] -= 0.001
            info = e.step(a)[-1]
        self.assertTrue(info["fruits"]["fruit_01"]["picked"])
        self.assertFalse(info["detached"] or info["success"])
        self.assertFalse(e.reset()[1]["detached"])
        self.assertTrue(np.all(e.model.tendon_rgba[:, 3] == 1))

    def test_force_gate(self):
        for threshold, expected in [(100, False), (0.35, True)]:
            s = fixture()
            s["task"]["fracture"] = dict(mode="force", break_force_n=threshold)
            e = self.env(s)
            a = np.array(s["initial_action"])
            a[-1] = 0.024
            for i in range(145):
                if i > 50:
                    a[1] -= 0.001
                info = e.step(a)[-1]
            self.assertEqual(info["detached"], expected)
            self.assertGreater(info["peak_force_n"], 0.3)

    def test_foliage_recovery(self):
        e = self.env(fixture())
        joint = e.data.joint("leaf_0_x")
        joint.qpos[0] = 0.45
        mj.mj_step(e.model, e.data, nstep=400)
        self.assertLess(abs(joint.qpos[0]), 0.03)
        self.assertTrue(np.isfinite(e.data.qpos).all())

    def test_visual_keeps_collision_and_mass(self):
        s = fixture()
        old = self.env(s)
        asset = self.root / "assets"
        vertices = 0.01 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        triangles = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 0], [0, 3, 1]])
        bake(asset, "fruit_01", vertices, triangles, np.full((4, 3), 110))
        s["fruits"][0]["visual"] = dict(source="test")
        e = self.env(s)
        self.assertEqual(e.model.geom("fruit_01_visual").contype[0], 0)
        self.assertEqual(e.model.geom("fruit_01").contype[0], 1)
        np.testing.assert_allclose(e.model.body_mass, old.model.body_mass)
