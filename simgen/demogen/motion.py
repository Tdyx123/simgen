"""SE(3) retargeting with smooth reference transitions and joint-space DLS."""

import numpy as np
from scipy.spatial.transform import Rotation

from .segment import tcp


def smooth(x):
    u = np.clip(x, 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def solve(q, goal, length):
    x = q.copy()
    for _ in range(10):
        pose = tcp(x, length)[:, :3, :]
        err = (goal[:, :3, :] - pose).reshape(len(x), 12, 1)
        if abs(err).max() < 1e-5:
            break
        jac = np.stack(
            [
                ((tcp(x + eps, length)[:, :3, :] - pose) / 1e-5).reshape(len(x), 12)
                for eps in np.eye(6) * 1e-5
            ],
            axis=2,
        )
        jt = jac.transpose(0, 2, 1)
        x += np.clip(
            np.linalg.solve(jt @ jac + 0.0001 * np.eye(6), jt @ err)[:, :, 0],
            -0.12,
            0.12,
        )
    actual = tcp(x, length)
    if (
        np.max(np.linalg.norm(actual[:, :3, 3] - goal[:, :3, 3], axis=1)) > 0.006
        or np.max(abs(actual[:, :3, :3] - goal[:, :3, :3])) > 0.025
    ):
        raise ValueError("ik")
    return x


def retarget(a, entry, fruit, cup, params):
    g, d, r = (
        entry["events"]["grasped"],
        entry["events"]["detached"],
        entry["marks"]["release"],
    )
    if r - d < 100:
        raise ValueError("short_transport")
    idx = np.unique(np.r_[np.arange(0, len(a), 5), len(a) - 1])
    q = a[idx, :6]
    pose = tcp(q, entry["length"])
    # Freeze the fruit frame through detachment, then transition to the cup.
    pick = smooth((idx - max(0, g - 500)) / min(350, max(1, g - 100)))
    carry = smooth((idx - d) / max(1, r - d - 80))
    w = pick * (1 - carry)
    rot = Rotation.from_rotvec(w[:, None] * np.array(params["rotation"])).as_matrix()
    goal = pose.copy()
    goal[:, :3, :3] = rot @ pose[:, :3, :3]
    local = pose[:, :3, 3] - entry["fruit"]
    goal[:, :3, 3] += np.einsum("ijk,ik->ij", rot - np.eye(3), local)
    goal[:, :3, 3] += w[:, None] * np.subtract(fruit, entry["fruit"]) + carry[
        :, None
    ] * np.subtract(cup, entry["cup"])
    goal[:, :3, 3] += np.outer(
        np.sin(np.pi * smooth((idx - g + 350) / 280)) ** 2, params["approach"]
    )
    goal[:, :3, 3] += np.outer(
        smooth((idx - g) / max(1, d - g)) * (1 - carry), params["pull"]
    )
    goal[:, 2, 3] += (
        params["height"] * 4 * carry * (1 - carry) + params["release"] * carry
    )
    delta = solve(q, goal, entry["length"]) - q
    b = a.copy()
    b[:, :6] += np.column_stack([np.interp(np.arange(len(a)), idx, x) for x in delta.T])
    # Change speed only in free space, keeping grasp/release timing intact.
    t = np.arange(len(a))
    free = (1 - smooth((t - g + 250) / 100)) + 4 * smooth((t - d) / (r - d)) * (
        1 - smooth((t - d) / (r - d))
    )
    clock = np.r_[0, np.cumsum(1 / (1 + free[:-1] * (params["speed"] - 1)))]
    out = np.column_stack(
        [np.interp(np.arange(round(clock[-1]) + 1), clock, x) for x in b.T]
    )
    return out, tuple(round(clock[i]) for i in (g, d, r))


def parameters(rng, level):
    scale = {"L0": 0, "L1": 0.2, "L2": 0.55, "L3": 1}[level]

    def jitter(x):
        return float(rng.uniform(-x, x) * scale)

    return {
        "rotation": [0, 0, jitter(np.deg2rad(5))],
        "height": jitter(0.02),
        "release": jitter(0.01),
        "approach": [jitter(0.01), jitter(0.01), jitter(0.005)],
        "pull": [jitter(0.002), jitter(0.002), 0],
        "speed": 1 + jitter(0.2),
    }


def direction(pose, g):
    diff = pose[g - 1, :3, 3] - pose[:g, :3, 3]
    ids = np.flatnonzero(np.linalg.norm(diff, axis=1) > 0.02)
    return diff[ids[-1]] if len(ids) else pose[g - 1, :3, 2]


class TrackingDMP:
    """Fit a discrete Cartesian DMP and return its deviation from the reference."""

    def __init__(self, reference=None):
        self.dt = 0.01
        self.k = 25.0
        self.beta = self.k / 4
        self.i = 0
        if reference is None:
            reference = np.zeros((300, 3))
        self.reference = np.array(reference, float)
        if len(reference) < 3:
            raise ValueError("short_approach")
        self.y = self.reference[0].copy()
        self.target = self.reference[-1]
        # Semi-implicit Euler uses the next velocity for the position update.
        velocity = np.diff(self.reference, axis=0) / self.dt
        self.velocity = velocity[0].copy()
        prev = np.vstack((self.velocity, velocity[:-1]))
        acceleration = (velocity - prev) / self.dt
        forcing = acceleration - self.k * (
            self.beta * (self.target - self.reference[:-1]) - prev
        )
        phase = np.exp(-4 * np.linspace(0, 1, len(forcing)))
        centers = np.exp(-4 * np.linspace(0, 1, min(65, len(phase))))
        width = np.maximum(1e-5, abs(np.gradient(centers)))
        basis = np.exp(-0.5 * ((phase[:, None] - centers) / width) ** 2)
        design = basis / basis.sum(1)[:, None] * phase[:, None]
        weights = np.linalg.lstsq(design, forcing, rcond=1e-6)[0]
        self.forcing = design @ weights

    def step(self, displacement):
        force = self.forcing[self.i] if self.i < len(self.forcing) else 0.0
        self.velocity += self.dt * (
            self.k * (self.beta * (self.target + displacement - self.y) - self.velocity)
            + force
        )
        self.y += self.dt * self.velocity
        self.i += 1
        return self.y - self.reference[min(self.i, len(self.reference) - 1)]


def splice(a, marks, b, other, length):
    """Join only compatible stable holds. Blend both moving endpoints with zero endpoint derivatives."""
    g, d, _ = marks
    _, db, rb = other
    l, h = d + 20, db + 20
    if min(len(a) - l, rb - h) < 130:
        raise ValueError("short_bridge")
    rot = tcp(np.stack([a[l, :6], b[h, :6]]), length)[:, :3, :3]
    if (
        abs(a[l, 6] - b[h, 6]) > 0.004
        or Rotation.from_matrix(rot[0].T @ rot[1]).magnitude() > 0.35
    ):
        raise ValueError("incompatible_hold")
    n = 100
    w = smooth(np.linspace(0, 1, n))[:, None]
    bridge = a[l : l + n] * (1 - w) + b[h : h + n] * w
    return np.vstack([a[:l], bridge, b[h + n :]]), (g, d, l + rb - h)
