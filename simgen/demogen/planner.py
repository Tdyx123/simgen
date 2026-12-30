"""RRT-Connect fallback for rigid obstacles, using a separate kinematic scratch state."""

import mujoco as mj
import numpy as np

from .executor import rigid_contact
from .motion import smooth


def connect(start, end, low, high, valid, rng, limit=250):
    trees = [[(start, -1)], [(end, -1)]]

    def grow(tree, x):
        j = int(np.argmin(np.linalg.norm(np.array([q for q, _ in tree]) - x, axis=1)))
        q = tree[j][0]
        v = x - q
        n = np.linalg.norm(v)
        new = q + v * min(1, 0.08 / max(n, 1e-9))
        if not all(valid(p) for p in np.linspace(q, new, 9)[1:]):
            return None, False
        tree.append((new, j))
        return len(tree) - 1, n <= 0.08

    def branch(tree, i):
        out = []
        while i >= 0:
            q, i = tree[i]
            out.append(q)
        return out[::-1]

    for k in range(limit):
        a, b = trees[:: (-1 if k % 2 else 1)]
        i, _ = grow(a, rng.uniform(low, high) if k else end)
        if i is None:
            continue
        while True:
            j, reached = grow(b, a[i][0])
            if j is None:
                break
            if reached:
                path = branch(a, i) + branch(b, j)[-2::-1]
                return path[::-1] if k % 2 else path
    raise ValueError("planning")


def avoid(env, a, marks, rng):
    g, d, r = marks
    m = env.model
    data = mj.MjData(m)
    mj.mj_resetData(m, data)
    robot = type("Scratch", (), {"model": m, "data": data})
    fid = m.geom(env.target).id
    adr = m.jnt_qposadr[m.joint(env.target).id]

    def valid(q):
        data.qpos[:6] = q
        mj.mj_kinematics(m, data)
        if carrying:
            # Place the collision proxy at TCP only in this planning scratch state.
            site = m.site("tcp")
            body = site.bodyid[0]
            data.qpos[adr : adr + 3] = (
                data.xpos[body] + data.xmat[body].reshape(3, 3) @ site.pos
            )
        mj.mj_fwdPosition(m, data)
        return not rigid_contact(robot) and not (
            carrying
            and any(fid in c.geom and 0 in m.geom_bodyid[c.geom] for c in data.contact)
        )

    paths = 0
    for first, last, carrying in [(0, g - 100, False), (d + 80, r - 100, True)]:
        if last <= first:
            continue
        hits = []
        for i in range(first, last, 10):
            data.qpos[6:8] = a[i, 6] / 2
            if not valid(a[i, :6]):
                hits.append(i)
        if not hits:
            continue
        l = max(first, hits[0] - 150)
        h = min(last, hits[-1] + 150)
        if not valid(a[l, :6]) or not valid(a[h, :6]):
            raise ValueError("planning_endpoint")
        path = connect(
            a[l, :6],
            a[h, :6],
            env.action_space.low[:6],
            env.action_space.high[:6],
            valid,
            rng,
        )
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        a[l : h + 1, :6] = np.column_stack(
            [
                np.interp(
                    smooth(np.linspace(0, 1, h - l + 1)) * distance[-1], distance, col
                )
                for col in np.array(path).T
            ]
        )
        paths += 1
    return paths
