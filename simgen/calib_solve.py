"""Metric multi-sequence hand-eye initialization and reduced bundle adjustment."""

from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from .data import calibration, fk, load_episode, transform


def unpack(x):
    return transform(Rot.from_rotvec(x[:3]).as_matrix(), x[3:6])


def prior():
    X = np.array(calibration()["hand_eye"])
    return np.r_[Rot.from_matrix(X[:3, :3]).as_rotvec(), X[:3, 3], 0.0, 500.0, 0.0, 0.0]


class Episode:
    def __init__(self, ep, root):
        self.name = ep.name
        tr = load_episode(ep, calibration())
        raw = np.load(root / (ep.name + ".npz"))
        trk = np.load(root / (ep.name + "_tracks.npz"))
        self.ids = raw["ids"]
        self.time = tr["video_t"][self.ids]
        self.t = tr["t"]
        self.actions = tr["actions"]
        self.focal = raw["focal"]
        self.visual = raw["poses"]
        self.sel = raw["sel"]
        self.tracks = trk["tracks"]
        self.jaws = trk["jaws"]

    def angles(self, dt):
        return np.stack(
            [np.interp(self.time + dt, self.t, q) for q in self.actions.T], 1
        )


def relative(G):
    i, j = np.triu_indices(len(G), 1)
    return np.linalg.inv(G[i]) @ G[j]


def initialize(eps, x):
    # Rotation first, then a common lever arm and one positive scale per map.
    A = []
    B = []
    labels = []
    for k, e in enumerate(eps):
        a = relative(fk(e.angles(x[6])[e.sel, :6]))
        b = relative(e.visual)
        A.extend(a)
        B.extend(b)
        labels.extend([k] * len(a))
    A, B = np.array(A), np.array(B)
    a, b = [Rot.from_matrix(y[:, :3, :3]).as_rotvec() for y in (A, B)]

    def rot(r):
        return np.r_[
            ((a - Rot.from_rotvec(r).apply(b)) / 0.04).ravel(), (r - x[:3]) / 0.06
        ]

    r = least_squares(rot, x[:3], loss="soft_l1").x
    R = Rot.from_rotvec(r).as_matrix()

    def trans(p):
        err = (
            (A[:, :3, :3] - np.eye(3)) @ p[:3]
            + A[:, :3, 3]
            - (B[:, :3, 3] @ R.T) * p[3:][labels, None]
        )
        return np.r_[(err / 0.015).ravel(), (p[:3] - x[3:6]) / 0.02]

    p = least_squares(
        trans,
        np.r_[x[3:6], np.ones(len(eps)) * 0.2],
        bounds=(np.r_[[-0.3] * 3, np.zeros(len(eps))], np.inf),
        loss="soft_l1",
    ).x
    return np.r_[r, p[:3], x[6:]], p[3:]


def project(pc, x):
    v = pc[..., :2] / np.maximum(pc[..., 2:], 0.025)
    r2 = np.minimum((v * v).sum(-1, keepdims=True), 3)
    return x[7] * v * (1 + x[8] * r2 + x[9] * r2**2) + [320, 240]


def reprojection(C, uv, x, holdout=False):
    # Eliminate independent landmarks by least squares intersection of rays.
    # One depth reweighting step approximates image-plane least squares.
    R = C[..., :3, :3]
    c = C[..., :3, 3]
    d = (uv - [320, 240]) / x[7]
    v = d
    for _ in range(4):
        r2 = (v * v).sum(-1, keepdims=True)
        v = d / np.maximum(1 + x[8] * r2 + x[9] * r2**2, 0.5)
    H = R[..., :, :2] - R[..., :, 2:] * v[..., None, :]
    # Anchor the landmark in the first camera with inverse depth. Far points
    # can cross infinity without exploding derivatives in the image residual.
    basis = R[:, 0:1]
    delta = c[:, 0:1] - c
    A = H.swapaxes(-1, -2) @ basis
    b = H.swapaxes(-1, -2) @ delta[..., None]
    L = np.concatenate((A[..., :2], b), axis=-1)
    rhs = -A[..., 2:]
    w = np.ones_like(b)
    if holdout:
        w[:, 2] = 0
    for _ in range(2):
        Lt = (L * w).swapaxes(-1, -2)
        sol = np.linalg.solve((Lt @ L).sum(1) + np.eye(3) * 1e-10, (Lt @ rhs).sum(1))
        rho = sol[:, 2:3, 0]
        ray = basis[:, 0, :, :2] @ sol[:, :2] + basis[:, 0, :, 2:]
        pc = np.einsum("ntij,nti->ntj", R, ray.swapaxes(1, 2) + delta * rho[..., None])
        w = w / np.maximum(pc[..., 2, None, None], 0.1) ** 2
    return project(pc, x) - uv, pc[..., 2] / np.where(abs(rho) < 1e-10, 1e-10, rho)


class Bundle:
    def __init__(self, eps, limit=90):
        data = []
        jaws = []
        n = 0
        self.eps = eps
        for e in eps:
            a = e.tracks
            a = a[np.linspace(0, len(a) - 1, min(limit, len(a)), dtype=int)].copy()
            a[:, :, 0] += n
            data.extend(a)
            j = e.jaws.copy()
            j[:, 0] += n
            jaws.extend(j)
            n += len(e.time)
        if len(data) < 3:
            raise ValueError("Insufficient static feature tracks")
        self.indices = np.array(data)[:, :, 0].astype(int)
        self.obs = np.array(data)[:, :, 1:]
        self.jaws = np.array(jaws).reshape(-1, 5)

    @lru_cache(5)
    def state(self, dt):
        q = np.concatenate([e.angles(dt) for e in self.eps])
        return fk(q[:, :6]), q[:, 6]

    def error(self, x, holdout=False):
        G, _ = self.state(x[6])
        return reprojection((G @ unpack(x))[self.indices], self.obs, x, holdout)

    def jaw(self, x):
        # Distal inner corners of the box model used by compiler.py.
        _, width = self.state(x[6])
        j = self.jaws
        w = width[j[:, 0].astype(int)] / 2
        pts = np.zeros((len(w), 2, 3))
        pts[:, :, 0] = w[:, None] * [-1, 1]
        pts[:, :, 1] = -0.014
        pts[:, :, 2] = calibration()["tcp"] + 0.022
        X = unpack(x)
        return project((pts - X[:3, 3]) @ X[:3, :3], x) - j[:, 1:].reshape(-1, 2, 2)

    def solve(self, opts):
        base = prior()
        geo = [v for e in self.eps for v in e.focal if 200 < v < 900]
        if opts.estimate_intrinsics and geo:
            base[7] = np.clip(np.median(geo), 380, 620)
        start = base.copy()
        if opts.estimate_time_offset:
            # Robust image motion profile, independent of DA3 scale.
            grid = np.arange(-0.3, 0.301, 0.005)

            def score(t):
                err, z = self.error(np.r_[base[:6], t, base[7:]])
                return np.median(np.where(z > 0.04, np.linalg.norm(err, axis=-1), 100))

            start[6] = grid[np.argmin([score(t) for t in grid])]
        scales = []
        used_da3 = False
        if all(len(e.visual) for e in self.eps):
            init, scales = initialize(self.eps, start)
            if np.median(abs(self.error(init)[0])) < np.median(
                abs(self.error(start)[0])
            ):
                start = init
                used_da3 = True
        sigma = np.array([0.07] * 3 + [0.025] * 3 + [0.12, 90, 0.12, 0.06])
        lower = np.r_[prior()[:6] - sigma[:6] * 3, -0.3, 300, -0.32, -0.15]
        upper = np.r_[prior()[:6] + sigma[:6] * 3, 0.3, 750, 0.32, 0.15]
        x = start.clip(lower, upper)
        init_err, z = self.error(x)
        # Fix track membership before differentiating. A hard depth cut inside
        # the residual creates discontinuities and can trap the optimizer.
        keep = (
            (z.min(1) > 0.07)
            & (z.max(1) < 4)
            & (np.median(np.linalg.norm(init_err, axis=2), axis=1) < 12)
        )
        if keep.sum() < 20:
            raise ValueError("Insufficient positive-depth inliers")
        active = list(range(6))
        if opts.estimate_time_offset:
            active.append(6)
        for stage in range(3 if opts.estimate_intrinsics else 1):
            if stage == 1:
                active.append(7)
            if stage == 2:
                active.extend([8, 9])

            def fun(y):
                v = x.copy()
                v[active] = y
                err, _ = self.error(v)
                im = err[keep]
                jaw = self.jaw(v) / 12 if opts.gripper else []
                return np.r_[im.ravel(), 5 * (v - base) / sigma, np.ravel(jaw)]

            result = least_squares(
                fun,
                x[active],
                bounds=(lower[active], upper[active]),
                x_scale=sigma[active],
                loss="soft_l1",
                f_scale=2,
                max_nfev=32,
                ftol=2e-6,
            )
            x[active] = result.x
        J = result.jac[: self.obs[keep].size] * sigma[active]
        s = np.linalg.svd(J, compute_uv=False)
        return x, dict(
            singular_values=s.tolist(),
            rank=int(np.linalg.matrix_rank(J)),
            parameters=len(active),
            condition=float(s[0] / max(s[-1], 1e-12)),
            bounds_hit=bool(any(result.active_mask)),
            converged=bool(result.success),
            initial_offset_s=float(start[6]),
            scales=list(scales),
            da3_initialization_selected=used_da3,
            training_tracks=int(keep.sum()),
            geo_prior_px=float(base[7]),
        )
