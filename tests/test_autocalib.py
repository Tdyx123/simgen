import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from simgen.autocalib import camera
from simgen.legacy import infer_scene
from simgen.calib_compare import maps
from simgen.calib_solve import Bundle, initialize, prior, project, reprojection, unpack
from simgen.data import calibration, fk, transform


class Synthetic:
    def __init__(self, seed, x, scale):
        rng = np.random.default_rng(seed)
        self.time = np.arange(20) * 0.08
        self.phase = rng.uniform(-2, 2, 6)
        self.sel = np.arange(len(self.time))
        self.focal = [x[7]]
        self.jaws = np.empty((0, 5))
        G = fk(self.angles(x[6])[:, :6])
        self.visual = G @ unpack(x)
        self.visual[:, :3, 3] /= scale
        self.tracks = []
        for i in range(15):
            ids = np.arange(i, i + 6)
            C = (G @ unpack(x))[ids]
            for j in range(4):
                p = (
                    C[2]
                    @ np.r_[rng.uniform(-0.08, 0.08, 2), rng.uniform(0.4, 0.7), 1.0]
                )
                pc = (np.linalg.inv(C) @ p)[:, :3]
                self.tracks.append(np.c_[ids, project(pc, x)])
        self.tracks = np.array(self.tracks)

    def angles(self, dt):
        q = 0.12 * np.sin((self.time[:, None] + dt) * np.arange(1, 7) + self.phase)
        return np.c_[q, np.zeros(len(q))]


class TestAutoCalibration(unittest.TestCase):
    def test_consistency_does_not_relax_metric_prior(self):
        c = calibration()
        c.update(camera(prior(), passed=True))
        tr = dict(
            tcp=np.array([[0.2, 0.2, 0.2], [0.0, 0.2, 0.2]]),
            poses=np.stack([np.eye(4)] * 2),
            actions=np.zeros((2, 7)),
        )
        with patch("simgen.legacy.fit_object", side_effect=lambda *a: (a[4], {})) as fit:
            infer_scene(tr, c, dict(close=0, release=1), [], "synthetic")
            self.assertEqual(fit.call_args_list[0].args[-1], 0.004)

    def test_raw_pixel_map(self):
        m = maps(camera(prior()))
        np.testing.assert_allclose(m[55, 85], [85, 55], atol=0.0001)

    def test_multiscale_relative_pose(self):
        x = prior()
        eps = [Synthetic(i, x, s) for i, s in enumerate([0.15, 0.6])]
        init, scales = initialize(eps, x)
        np.testing.assert_allclose(init, x, atol=1e-7)
        np.testing.assert_allclose(scales, [0.15, 0.6], atol=1e-7)

    def test_heldout_pixel_not_used(self):
        x = prior()
        x[8:] = [-0.04, 0.01]
        c = transform(
            Rot.from_euler("x", np.arange(6) * 0.01).as_matrix(),
            np.c_[np.arange(6) * 0.03, np.zeros((6, 2))],
        )
        p = np.array([0.08, -0.04, 0.65, 1.0])
        uv = project((np.linalg.inv(c) @ p)[:, :3], x)
        uv[2] += [12, -10]
        err, z = reprojection(c[None], uv[None], x, True)
        np.testing.assert_allclose(err[0, 2], [-12, 10], atol=0.001)
        self.assertGreater(z.min(), 0.6)

    def test_recover_time_and_handeye(self):
        x = prior()
        x[:6] += [0.012, -0.009, 0.015, 0.003, 0.003, -0.004]
        x[6] = -0.038
        eps = [Synthetic(i, x, 0.3) for i in range(3)]
        for ep in eps:
            ep.visual = []
        fitted, diag = Bundle(eps).solve(
            SimpleNamespace(
                estimate_time_offset=True, estimate_intrinsics=False, gripper=False
            )
        )
        self.assertEqual(diag["rank"], 7)
        self.assertLess(abs(fitted[6] - x[6]), 0.002)
        self.assertLess(np.linalg.norm(fitted[3:6] - x[3:6]), 0.002)
        self.assertLess(np.linalg.norm(fitted[:3] - x[:3]), 0.005)
        self.assertFalse(camera(fitted)["calibrated"])
        self.assertAlmostEqual(camera(fitted)["offset"], fitted[6])

    def test_degenerate_motion(self):
        e = Synthetic(1, prior(), 0.3)
        e.visual = []
        e.angles = lambda dt: np.zeros((20, 7))
        with self.assertRaisesRegex(ValueError, "positive-depth"):
            Bundle([e]).solve(
                SimpleNamespace(
                    estimate_intrinsics=False, estimate_time_offset=False, gripper=False
                )
            )
