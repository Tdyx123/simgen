"""Tests for the portable scene path, independent of real recordings."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from simgen.build import configuration, fingerprint
from simgen.compiler import compile_scene
from simgen.cup_fit import circle, solve
from simgen.data import load_episode
from simgen.layout import constrain, reconstruct_layout
from simgen.pipeline import validate, process
from simgen.vision import project, colors


class Pipeline(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.args = SimpleNamespace(
            calibration=None, model_config=None, holdout=None, sam=None, da3=None
        )
        self.models, self.cal = configuration(self.args, self.root)
        self.cal["table_z"] = 0.1
        self.poses = np.repeat(np.eye(4)[None], 9, axis=0)
        self.poses[:, :3, :3] = np.diag([1, -1, -1])
        self.poses[:, 2, 3] = 0.65
        self.poses[:, 1, 3] = -0.58
        self.poses[:, 0, 3] = np.linspace(-0.08, 0.08, 9)
        self.fruit = np.array([0.06, -0.5, 0.285])
        self.cup = np.array([-0.13, -0.57, 0.1])
        self.tr = dict(
            poses=self.poses,
            tcp=np.linspace(self.fruit, self.cup + [0, 0, 0.2], 9),
            actions=np.array([[-1.57, 1.03, -1.05, 0, 0, 0, 0.06]]),
        )
        self.obs = [
            dict(
                label="fruit",
                frame=i,
                center=project(self.fruit, pose, self.cal["K"]),
                radius=20,
                mask=str(i),
            )
            for i, pose in enumerate(self.poses)
        ]
        self.cloud = np.tile([0.06, -0.61, 0.29, 30, 130, 30], (24, 1))

    def layout(self, events=None):
        def rim(*args):
            args[8].update(source="rim", confidence="verified")
            return self.cup.copy()

        with patch("simgen.layout.rim_position", side_effect=rim):
            return reconstruct_layout(
                self.tr,
                self.cal,
                events or dict(close=None, release=None),
                self.obs,
                "synthetic",
                self.models,
                self.cloud,
                {},
                self.root,
                [],
                {},
            )

    def test_no_events_and_portable_environment(self):
        s = self.layout()
        np.testing.assert_allclose(s["fruits"][0]["position"], self.fruit, atol=1e-6)
        compile_scene(s, self.root)
        self.assertTrue(validate(self.root)["stable"])
        self.assertFalse((self.root / "trajectory.npz").exists())
        self.assertFalse((self.root / "video.mp4").exists())

    def test_observed_pose_and_model_independent_of_closure(self):
        a = self.layout(dict(close=7, release=None))
        self.tr["tcp"][:] = self.fruit
        for o in self.obs:
            o["radius"] = 23
        b = self.layout(dict(close=8, release=None))
        self.assertEqual(a["models"], b["models"])
        for s in (a, b):
            self.assertEqual(s["fruits"][0]["radius"], 0.016)
            self.assertEqual(s["fruits"][0]["mass"], 0.02)
            np.testing.assert_allclose(
                s["pot"]["position"], [0.06, -0.61, 0.1], atol=1e-6
            )
            np.testing.assert_allclose(s["cup"]["position"], self.cup, atol=1e-6)
        self.assertTrue(
            any(np.allclose(f["position"], self.fruit) for f in a["fruits"])
        )

    def test_missing_evidence_and_action_fallback(self):
        self.obs = []
        with self.assertRaisesRegex(ValueError, "No triangulated fruit"):
            self.layout()

        def infer(release):
            return reconstruct_layout(
                self.tr,
                self.cal,
                dict(close=0, release=release),
                [],
                "demo",
                self.models,
                self.cloud,
                {},
                self.root,
                [],
                {},
            )

        with self.assertRaisesRegex(ValueError, "cup"):
            infer(None)
        s = infer(8)
        self.assertEqual(s["fit"]["cup"]["confidence"], "low")
        self.assertEqual(s["fit"]["fruit"]["source"], "closure")
        self.cloud = np.empty((0, 6))
        with self.assertRaisesRegex(ValueError, "foliage"):
            infer(8)

    def test_reject_conflicting_layout(self):
        s = self.layout()
        s["cup"]["position"] = s["pot"]["position"].copy()
        with self.assertRaisesRegex(ValueError, "collision-free"):
            constrain(s)

    def test_container_support_without_leaf_tracks(self):
        self.cloud = np.empty((0, 6))
        self.cal["table_z"] = None
        pot = np.array([0.06, -0.61, 0.1 + self.models["pot"]["height"] / 2])
        self.obs.extend(
            dict(
                label="pot",
                frame=i,
                center=project(pot, pose, self.cal["K"]),
                radius=85,
                mask=f"pot_{i}",
            )
            for i, pose in enumerate(self.poses)
        )
        scene = self.layout()
        self.assertAlmostEqual(scene["table_z"], 0.1, places=5)
        self.assertEqual(scene["fit"]["table"]["source"], "pot_center")
        self.assertEqual(scene["fit"]["table"]["confidence"], "low")

    def test_fixed_rim(self):
        K = self.cal["K"]
        p = np.r_[self.cup, 0.045, 0.075]
        views = [
            (i, project(circle(p)[:70], pose, K)) for i, pose in enumerate(self.poses)
        ]
        q, _ = solve(views, self.poses, K, 0.1, 0.045, 0.075, fixed=True)
        np.testing.assert_allclose(q, p, atol=1e-6)
        self.poses[:, 0, 3] = 0
        self.assertIsNone(solve(views, self.poses, K, 0.1, 0.045, 0.075, fixed=True))

    def test_cache_identity_and_input_errors(self):
        for f in ("video.mp4", "camera.jsonl", "states.jsonl", "meta.json"):
            (self.root / f).write_bytes(b"")

        def token():
            return fingerprint(self.root, self.cal, self.models, [1, 2], self.args)

        first = token()
        (self.root / "meta.json").write_text(json.dumps({"arm": "PIPER-X"}))
        self.assertNotEqual(first, token())
        second = token()
        self.models["fruit"]["mass"] = 0.03
        self.assertNotEqual(second, token())
        third = token()
        self.cal["offset"] += 0.001
        self.assertNotEqual(third, token())
        fourth = token()
        (self.root / "video.mp4").write_bytes(b"other video")
        self.assertNotEqual(fourth, token())
        with self.assertRaises(ValueError):
            load_episode(self.root, self.cal)
        out = self.root / "invalid"
        row = process(self.root, out, self.args, colors)
        self.assertFalse(row["generated"])
        self.assertTrue(row["error"])
        self.assertFalse((out / "scene.xml").exists())


if __name__ == "__main__":
    unittest.main()
