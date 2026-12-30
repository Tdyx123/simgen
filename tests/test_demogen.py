"""Small regression tests, independent of recordings, GPUs and project outputs."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from simgen.demogen import motion, sampling
from simgen.demogen.planner import connect
from simgen.demogen.recording import duplicate, read, save, signature
from simgen.demogen.segment import assess, phases, tcp
from simgen.demogen.validation import grade, replay


class Events(unittest.TestCase):
    def setUp(self):
        i = np.arange(150)
        self.trace = {
            "grasped": (i >= 11) & (i < 75),
            "detached": i >= 20,
            "touch": (i >= 10) & (i < 75),
            "distance": np.zeros(len(i)),
            "success": i >= 145,
            "in_cup": i >= 95,
            "wrong": i < 0,
            "collision": i < 0,
        }

    def test_valid_and_labels(self):
        m = assess(self.trace, 80)
        self.assertIsNone(m["failure"])
        self.assertEqual(m["events"]["released"], 75)
        labels = phases(149, m["events"], 80)
        self.assertEqual(len(labels), 149)
        self.assertEqual(labels[19], 2)
        self.assertEqual(labels[20], 3)
        self.assertEqual(labels[70], 4)
        self.assertEqual(labels[75], 5)

    def test_accidental_catch(self):
        self.trace["distance"][30] = 0.07
        self.assertEqual(assess(self.trace, 80)["failure"], "early_drop")
        self.trace["distance"][30] = 0.01
        self.trace["touch"][30:34] = False
        self.assertEqual(assess(self.trace, 80)["failure"], "early_drop")

    def test_rejection(self):
        self.assertEqual(assess(self.trace, None)["failure"], "missing_release")
        for key in ("wrong", "collision"):
            self.trace[key][40] = True
            self.assertIsNotNone(assess(self.trace, 80)["failure"])
            self.trace[key][40] = False
        self.trace["success"][-1] = False
        self.assertEqual(assess(self.trace, 80)["failure"], "settle")


class Motion(unittest.TestCase):
    def test_fk_and_retarget(self):
        q = np.array([-1.5, 1.35, -1.55, 0.5, -0.3, 0.05])
        a = np.tile(np.r_[q, 0.03], (950, 1))
        pos = tcp(q, 0.14)[:3, 3]
        entry = {
            "events": {"grasped": 500, "detached": 620},
            "marks": {"release": 850},
            "length": 0.14,
            "fruit": pos,
            "cup": pos,
        }
        params = motion.parameters(np.random.default_rng(42), "L0")
        params["rotation"] = [0, 0, 0.01]
        b, marks = motion.retarget(
            a, entry, pos + [0.003, 0, 0], pos + [0, 0.004, 0], params
        )
        self.assertEqual(marks, (500, 620, 850))
        np.testing.assert_allclose(a[0], b[0])
        np.testing.assert_allclose(
            tcp(b[500, :6], 0.14)[:3, 3], pos + [0.003, 0, 0], atol=1e-4
        )
        np.testing.assert_allclose(
            tcp(b[850, :6], 0.14)[:3, 3], pos + [0, 0.004, 0], atol=1e-4
        )
        np.testing.assert_array_equal(a[:, 6], b[:, 6])
        c, _ = motion.splice(b, marks, b, marks, 0.14)
        np.testing.assert_allclose(c, b)

    def test_dmp_convergence(self):
        tracker = motion.TrackingDMP()
        goal = np.array([0.001, 0.002, 0.0])
        for _ in range(150):
            y = tracker.step(goal)
        np.testing.assert_allclose(y, goal, atol=1e-7)

    def test_planning(self):
        start = np.array([-0.4, 0.0])
        end = -start

        def valid(x):
            return np.linalg.norm(x) > 0.11

        path = connect(
            start, end, -np.ones(2), np.ones(2), valid, np.random.default_rng(1)
        )
        np.testing.assert_allclose(path[0], start)
        np.testing.assert_allclose(path[-1], end)
        self.assertTrue(
            all(
                valid(q)
                for a, b in itertools.pairwise(path)
                for q in np.linspace(a, b, 9)
            )
        )

    def test_scene_is_immutable(self):
        scene = {
            "pot": {"position": [0, 0, 0], "height": 0.14},
            "cup": {"position": [0.2, 0, 0]},
            "task": {"target": "f"},
            "fruits": [{"id": "f", "position": [0, 0, 0.2], "radius": 0.015}],
        }
        for level in ("L0", "L1", "L2", "L3"):
            s = sampling.sample(scene, level, np.random.default_rng(5))
            self.assertEqual(s, sampling.sample(scene, level, np.random.default_rng(5)))
            self.assertLessEqual(len(s["fruits"]), 5)
            self.assertEqual(sampling.target(s)["id"], "f")
            self.assertEqual(scene["pot"]["position"], [0, 0, 0])


class Storage(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "sources": ["source"] * 6,
            "fruit": [0, 0, 0],
            "cup": [0.2, 0, 0],
            "pot": [0, 0, 0],
        }
        self.data = {
            "actions": np.zeros((12, 7)),
            "timestamps": np.arange(13) / 100,
            "annotations/phase": np.repeat(np.arange(6), 2),
            "obs/tcp_pose": np.tile(np.r_[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (13, 1)),
            "states/qpos": np.zeros((13, 8)),
            "states/qvel": np.zeros((13, 8)),
            "states/eq_active": np.ones((13, 1), bool),
        }

    def test_hdf5_grades(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            f = path / "demo.hdf5"
            save(f, self.data, self.meta)
            self.assertEqual(grade(path, [None] * 4 + ["settle"])["grade"], "Gold")
            self.assertEqual(
                grade(path, [None] * 3 + ["settle"] * 2)["grade"], "Silver"
            )
            data, meta = read(f)
            self.assertEqual(meta, json.loads((path / "metadata.json").read_text()))
            self.assertEqual(len(data["states/qpos"]), len(data["actions"]) + 1)
            with h5py.File(f) as h:
                self.assertEqual(h.attrs["format"], "simgen_demo_v1")
                self.assertEqual(h.attrs["source"], "synthetic")

    def test_quaternion_sign(self):
        s = signature(self.data, self.meta)
        t = s.copy()
        t[:, 3:7] *= -1
        self.assertTrue(duplicate(s, self.meta, t, self.meta))
        t[:, 0] = 0.006
        self.assertFalse(duplicate(s, self.meta, t, self.meta))

    @patch("simgen.demogen.validation.StrawberryEnv")
    @patch("simgen.demogen.validation.execute")
    def test_replay_detects_drift(self, execute, env):
        metrics = {"events": {"grasped": 1}, "failure": None, "release_index": 8}
        execute.return_value = (
            {**self.data, "states/qpos": self.data["states/qpos"] + 0.001},
            metrics,
        )
        with self.assertRaisesRegex(ValueError, "replay_states"):
            replay(None, self.data, metrics)
        env.return_value.close.assert_called_once()


class SkillLibrary(unittest.TestCase):
    def test_compatible_hold_in_gripper_frame(self):
        from simgen.demogen.selection import compatible

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def make(name, dx):
                fruit = np.zeros((160, 1, 7))
                fruit[:, :, 0] = dx
                np.savez(
                    root / (name + ".npz"),
                    **{
                        "privileged/grasped": np.ones(160, bool),
                        "privileged/wrong": np.zeros(160, bool),
                        "privileged/collision": np.zeros(160, bool),
                        "obs/tcp_pose": np.tile([0.0, 0, 0, 1, 0, 0, 0], (160, 1)),
                        "obs/joint_velocities": np.zeros((160, 6)),
                        "privileged/fruit_poses": fruit,
                    },
                )
                return {
                    "episode": name,
                    "target": "f",
                    "fruit_ids": ["f"],
                    "events": {"detached": 10},
                }

            source = make("source", 0)
            self.assertTrue(compatible(root, source, make("other", 0.002)))
            self.assertFalse(compatible(root, source, make("bad", 0.012)))

    def test_dmp_matches_curved_demo(self):
        t = np.linspace(0, 1, 250)
        ref = np.c_[0.01 * np.sin(np.pi * t), 0.05 * t, 0.02 * t * t]
        tracker = motion.TrackingDMP(ref)
        delta = np.array([tracker.step(np.zeros(3)) for _ in t[1:]])
        self.assertLess(np.linalg.norm(delta, axis=1).max(), 0.0001)

    def test_ranked_selection(self):
        from simgen.demogen.selection import rank

        base = {
            "cup": [0.2, 0, 0],
            "approach": [0, 0, -1],
            "initial": [0.0] * 7,
            "confidence": {"fruit_source": "multiview", "cup_source": "rim"},
        }
        entries = [{**base, "fruit": [x, 0, 0.1]} for x in (0, 0.002, 0.003, 0.2)]
        scene = {
            "fruits": [{"id": "f", "position": [0, 0, 0.1]}],
            "task": {"target": "f"},
            "pot": {"position": [0.0, 0.0, 0.0]},
            "cup": {"position": base["cup"]},
            "initial_action": base["initial"],
        }

        def draw():
            return rank(entries, scene, np.random.default_rng(3))

        self.assertEqual(draw(), draw())
        self.assertEqual(len(draw()), 3)
        self.assertNotIn(entries[-1], draw())

    def test_stop_without_qualified_source(self):
        from argparse import Namespace

        from simgen.demogen.generate import load_entries

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [
                {"episode": "failed", "kind": "diagnostic"},
                {"episode": "held", "kind": "complete"},
            ]
            (root / "index.json").write_text(json.dumps(entries))
            with self.assertRaisesRegex(ValueError, "No complete source"):
                load_entries(Namespace(library=root, holdout=["held"]))

    def test_failure_before_compile(self):
        s = {
            "pot": {"position": [0.0, 0.0, 0.0], "radius": 0.08},
            "cup": {"position": [0.0, 0.0, 0.0], "radius": 0.04},
        }
        with self.assertRaisesRegex(ValueError, "overlap"):
            sampling.build(s, None, None)
