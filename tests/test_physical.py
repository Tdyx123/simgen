import tempfile
import unittest
from pathlib import Path

import numpy as np

from simgen.legacy import infer_scene
from simgen.compiler import compile_scene
from simgen.contact_fit import identify, loss, abc, discrepancy
from simgen.replay import contact_sample
from simgen.physical_report import paired, shared_cup
from simgen.cup_fit import circle, solve, propagate
from simgen.data import calibration, fk
from simgen.environment import StrawberryEnv
from simgen.gripper_fit import PRIOR, fit, profile, render, score
from simgen.physical_views import cup_frames
from simgen.vision import project


class Physical(unittest.TestCase):
    def test_rim(self):
        poses = np.repeat(np.eye(4)[None], 9, axis=0)
        poses[:, :3, :3] = np.diag([1, -1, -1])
        poses[:, 2, 3] = 0.45
        poses[:, 0, 3] = np.linspace(-0.07, 0.07, 9)
        k = np.array(calibration()["K"])
        p = np.array([0.025, 0.015, 0, 0.043, 0.077])
        views = [(i, project(circle(p)[:70], pose, k)) for i, pose in enumerate(poses)]
        views.append((4, views[4][1] + 120))
        q, stats = solve(views, poses, k, 0, 0.045, 0.075)
        np.testing.assert_allclose(q, p, atol=0.003)
        self.assertEqual(stats["views"], 9)
        poses[:, 0, 3] = 0
        self.assertIsNone(solve(views, poses, k, 0, 0.045, 0.075))
        diag = {}
        self.assertIsNone(solve(views, poses, k, 0, 0.045, 0.075, diagnostics=diag))
        self.assertEqual(diag["fallback"], "insufficient baseline")
        self.assertIsNone(solve([], poses, k, 0, 0.045, 0.075, diagnostics=diag))
        self.assertEqual(diag["fallback"], "no rim detections")
        indices = cup_frames({"video_t": np.arange(500)}, {"release": None})
        self.assertEqual((indices[0], indices[-1]), (0, 499))

    def test_geometry(self):
        c = calibration()
        g = profile(PRIOR)
        g["tip_thickness"] = 6
        samples = [(w, render(g, c, w)) for w in [0.03, 0.04, 0.05, 0.06]]
        result, _ = fit(samples, c)
        self.assertGreater(score(render(result, c, 0.045), render(g, c, 0.045))[0], 0.9)
        with self.assertRaises(ValueError):
            fit(samples[:1], c)

    def test_contact_loss(self):
        grid = np.array([0.4, 0.8, 1.2, 1.6, 2.0])

        def trajectory(mu):
            return np.c_[np.zeros(20), np.arange(20) * mu]

        errors = [loss(trajectory(1.2) + 20, trajectory(mu)) for mu in grid]
        result = identify(grid, [errors] * 6)
        self.assertEqual(result["sliding"], 1.2)
        self.assertFalse(identify(grid, np.ones((6, 5)))["identifiable"])

    def test_abc_and_events(self):
        params = np.array([[0.5, 1, 1], [1, 1, 1], [2, 1, 0.8]])
        flat = abc(params, np.ones((4, 3)))
        np.testing.assert_allclose(flat["weights"], np.ones(3) / 3)
        self.assertIsNone(flat["correlation"][1][1])
        result = abc(params, [[1, 3, 4], [1, 2, 5]])
        self.assertEqual(result["weights"], [1, 0, 0])
        x = np.zeros((10, 2))
        t = np.arange(10) * 0.1
        y = x.copy()
        y[4:, 0] = 80
        self.assertEqual(discrepancy(y, y, t, 0.4), 0)
        self.assertGreater(discrepancy(y, x, t, 0.4), loss(y, x))
        with self.assertRaises(ValueError):
            discrepancy(y, x, t, 4)

    def test_bidirectional_propagation(self):
        im = np.random.default_rng(3).integers(0, 255, (96, 96, 3), dtype=np.uint8)
        mask = np.zeros((96, 96), np.uint8)
        mask[10:85, 10:85] = 255
        extra = propagate(
            {i: im for i in [0, 3, 6, 40]}, {0: [], 3: [mask], 6: [], 40: []}
        )
        for i in [0, 6]:
            np.testing.assert_array_equal(extra[i][0], mask)
        self.assertNotIn(40, extra)

    def test_common_episodes(self):
        rows = [
            {"episode": i, "mode": mode, "transport": v}
            for mode, values in [
                ("baseline", ["True", "True", "False"]),
                ("all", ["False", "", "True"]),
            ]
            for i, v in enumerate(values)
        ]
        self.assertEqual(paired(rows, "all"), "1 → 1 / 2")
        positions = {i: [0, 0, 0] for i in range(3)}
        positions[3] = [0.08, 0, 0]
        self.assertAlmostEqual(shared_cup(positions)[3], 0.08)

    def test_compiled_pairs(self):
        a = np.array([-1.28, 1.9, -2.11, 0.0, -0.4, 0.0, 0.055])
        f = fk(a[:6])
        point = f[:3, 3] + 0.14 * f[:3, 2]
        tr = {
            "tcp": np.stack([point, point + [-0.18, 0, 0]]),
            "actions": [a],
            "poses": [f, f],
        }
        s = infer_scene(tr, calibration(), {"close": 0, "release": 1}, [], "test")
        s.update(gripper={"profile_mm": profile(PRIOR)}, contact={"sliding": 0.55})
        with tempfile.TemporaryDirectory() as d:
            compile_scene(s, Path(d))
            env = StrawberryEnv(d)
            try:
                self.assertEqual(env.model.npair, 4)
                self.assertEqual(
                    len(
                        {
                            env.fingers[env.model.geom(k).id]
                            for k in ("left", "left_pad")
                        }
                    ),
                    1,
                )
                a[-1] = 0.024
                for _ in range(70):
                    info = env.step(a)[-1]
                self.assertTrue(info["grasped"])
                contacts = [
                    c
                    for c in env.data.contact
                    if env.fid in c.geom and any(g in env.fingers for g in c.geom)
                ]
                self.assertTrue(contacts)
                for c in contacts:
                    np.testing.assert_allclose(c.friction[:2], 0.55)
            finally:
                env.close()

            s["gripper"]["collision"] = "box"
            compile_scene(s, Path(d))
            env = StrawberryEnv(d)
            try:
                self.assertEqual(env.model.npair, 2)
                self.assertEqual(len(env.fingers), 2)
                self.assertEqual(env.model.geom("left").rgba[3], 0)
                for _ in range(70):
                    env.step(a)
                row, rel = contact_sample(env, 0.7, None)
                self.assertTrue(row["bilateral"])
                self.assertGreater(row["left_force_n"], 0)
                self.assertGreater(row["right_force_n"], 0)
                self.assertAlmostEqual(
                    contact_sample(env, 0.71, rel)[0]["relative_speed_m_s"], 0
                )
            finally:
                env.close()
