import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from simgen import make
from simgen.legacy import infer_scene
from simgen.calibrate import solve
from simgen.compiler import compile_scene
from simgen.data import calibration, events, fk, transform
from simgen.vision import fit_object, project


class Geometry(unittest.TestCase):
    def test_hand_eye(self):
        rng = np.random.default_rng(5)
        E = np.asarray(calibration()["hand_eye"])
        K = np.float64(calibration()["K"])
        points = np.float32(
            [[x * 0.03, y * 0.03, 0] for x in range(6) for y in range(4)]
        )
        poses, images = [], []
        for _ in range(20):
            r = rng.uniform(-0.5, 0.5, 3)
            t = [-0.08, -0.05, rng.uniform(0.4, 0.7)]
            images.append(cv2.projectPoints(points, r, np.array(t), K, None)[0])
            poses.append(
                np.linalg.inv(E @ transform(Rotation.from_rotvec(r).as_matrix(), t))
            )
        result = solve(np.array(poses), [points] * len(poses), images)
        np.testing.assert_allclose(result["hand_eye"], E, atol=1e-4)

    def test_multiview(self):
        poses = np.repeat(np.eye(4)[None], 5, axis=0)
        poses[:, 0, 3] = np.linspace(-0.08, 0.08, 5)
        K = np.array(calibration()["K"])
        point = np.array([0, 0.04, 0.33])
        obs = [
            dict(frame=i, center=project(point, p, K), radius=21, label="fruit")
            for i, p in enumerate(poses)
        ]
        fit, stats = fit_object(
            obs, poses, K, "fruit", point + [0.009, 0, 0], 0.016, 5, 0.04
        )
        self.assertEqual(stats["source"], "multiview")
        self.assertLess(np.linalg.norm(fit - point), 0.002)

    def test_no_event(self):
        self.assertIsNone(
            events(dict(video_actions=np.zeros((20, 7)), video_t=np.arange(20)))[
                "close"
            ]
        )

    def test_preshape_and_missing_release(self):
        a = np.zeros((400, 7))
        a[:100, 6], a[100:220, 6], a[220:, 6] = 0.09, 0.048, 0.025
        tr = dict(video_actions=a, video_t=np.arange(len(a)) / 30)
        self.assertEqual(events(tr), dict(close=220, release=None))
        a[350:, 6] = 0.06
        self.assertEqual(events(tr), dict(close=220, release=350))


class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.a = np.array([-1.28, 1.9, -2.11, 0.0, -0.4, 0.0, 0.055])
        f = fk(cls.a[:6])
        point = f[:3, 3] + 0.14 * f[:3, 2]
        tr = dict(
            tcp=np.stack([point, point + [-0.18, 0, 0]]), actions=[cls.a], poses=[f, f]
        )
        scene = infer_scene(
            tr, calibration(), dict(close=0, release=1), [], "synthetic"
        )
        compile_scene(scene, Path(cls.tmp.name))
        cls.env = make(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()
        cls.tmp.cleanup()

    def setUp(self):
        self.env.reset()

    def test_fk_and_reset(self):
        obs = self.env.observe()
        self.assertTrue(self.env.observation_space.contains(obs))
        np.testing.assert_allclose(
            obs["tcp_pose"][:3], self.env.fruit["position"], atol=1e-7
        )
        self.env.data.eq_active[0] = 0
        self.assertFalse(self.env.reset()[1]["detached"])

    def test_open_hand_and_static_grasp(self):
        for _ in range(40):
            info = self.env.step(self.a)[-1]
        self.assertFalse(info["ever_grasped"])
        a = self.a.copy()
        a[-1] = 0.024
        for _ in range(80):
            info = self.env.step(a)[-1]
        self.assertTrue(info["grasped"])
        self.assertFalse(info["detached"])

    def test_cup_requires_settling(self):
        env = self.env
        env.data.eq_active[0] = 0
        env.data.joint("fruit_01").qpos[:3] = np.array(env.scene["cup"]["position"]) + [
            0,
            0,
            0.04,
        ]
        for _ in range(25):
            self.assertFalse(env.step(self.a)[2])
        self.assertTrue(any(env.step(self.a)[2] for _ in range(275)))

    def test_new_pull_and_release_without_replay(self):
        a = self.a.copy()
        a[-1] = 0.024
        for i in range(125):
            if i >= 50:
                a[1] -= 0.001
            info = self.env.step(a)[-1]
        self.assertTrue(info["grasped"] and info["detached"])
        a[-1] = 0.075
        for _ in range(20):
            info = self.env.step(a)[-1]
        self.assertFalse(info["grasped"] or info["success"])
        self.assertTrue(info["detached"])

    def test_drop_outside(self):
        env = self.env
        env.data.eq_active[0] = 0
        env.data.joint("fruit_01").qpos[:3] = np.array(env.scene["cup"]["position"]) + [
            -0.15,
            0,
            0.04,
        ]
        for _ in range(100):
            self.assertFalse(env.step(self.a)[2])
