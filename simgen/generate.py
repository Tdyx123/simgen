"""Sample layouts and retarget local TCP translations using damped least squares."""

import argparse
import copy
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np

from .compiler import compile_scene
from .data import events, fk
from .environment import StrawberryEnv
from .replay import replay


def retarget(tr, cal, df, dc):
    ev = events(tr)
    if ev["close"] is None or ev["release"] is None:
        raise ValueError("Need distinct pick and release events for retargeting")
    pick, drop = [tr["video_t"][ev[k]] + cal["offset"] for k in ("close", "release")]
    t = tr["t"]
    knots = [
        t[0],
        max(t[0], pick - 3),
        pick + 1,
        drop - 2,
        drop,
        min(drop + 3, t[-1]),
        t[-1],
    ]
    if np.any(np.diff(knots) < 0):
        raise ValueError("Pick and drop too close for retargeting")
    offsets = np.array(
        [np.interp(t, knots, [0, f, f, c, c, 0, 0]) for f, c in zip(df, dc)]
    ).T
    q = tr["actions"][:, :6].copy()
    goal = fk(q)
    goal[:, :3, 3] += offsets
    # Solve at 10 Hz, then interpolate the joint corrections over the original signal.
    ids = np.unique(np.r_[np.arange(0, len(t), 10), len(t) - 1])
    x = q[ids].copy()
    for _ in range(8):
        base = fk(x)[:, :3, :]
        jac = np.stack(
            [
                ((fk(x + eps)[:, :3, :] - base) / 1e-5).reshape(len(x), 12)
                for eps in np.eye(6) * 1e-5
            ],
            axis=2,
        )
        jt = jac.transpose(0, 2, 1)
        err = (goal[ids, :3, :] - base).reshape(len(x), 12, 1)
        x += np.linalg.solve(jt @ jac + 0.0001 * np.eye(6), jt @ err)[:, :, 0]
    q += np.stack([np.interp(t, t[ids], d) for d in (x - q[ids]).T], axis=1)
    flange = fk(q)
    if np.max(np.linalg.norm(flange[:, :3, 3] - goal[:, :3, 3], axis=1)) > 0.006:
        return None
    actions = np.c_[q, tr["actions"][:, 6]]
    ac = np.stack(
        [np.interp(tr["video_t"] + cal["offset"], t, v) for v in actions.T], axis=1
    )
    poses = fk(ac[:, :6])
    return dict(
        t=t,
        actions=actions,
        video_actions=ac,
        video_t=tr["video_t"],
        poses=poses @ cal["hand_eye"],
        tcp=poses[:, :3, 3] + poses[:, :3, 2] * cal["tcp"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--num-scenes", type=int, default=1)
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    env = StrawberryEnv(args.scene)
    rng = np.random.default_rng(args.seed)
    tr = np.load(env.root / "trajectory.npz")
    out = args.output or env.root / "variants"
    count = 0
    for attempt in range(10 * args.num_scenes):
        s = copy.deepcopy(env.scene)
        dp, dc = np.c_[rng.uniform(-0.035, 0.035, (2, 2)), np.zeros(2)]
        df = dp + rng.uniform(-0.006, 0.006, 3)
        moves = [(s["pot"], dp), (s["cup"], dc)]
        moves.extend(
            (f, df if f["id"] == s["task"]["target"] else dp) for f in s["fruits"]
        )
        for item, delta in moves:
            item["position"] = (item["position"] + delta).tolist()
        if (
            np.linalg.norm(np.subtract(s["pot"]["position"], s["cup"]["position"]))
            < 0.145
        ):
            continue
        variant = retarget(tr, s["calibration"], df, dc)
        if (
            variant is None
            or np.any(variant["actions"] < env.action_space.low)
            or np.any(variant["actions"] > env.action_space.high)
        ):
            continue
        s["variant"] = dict(seed=args.seed, attempt=attempt)
        if "leaf_offsets" in s:
            offsets = np.asarray(s["leaf_offsets"])
            s["leaf_offsets"] = (
                offsets + rng.uniform(-0.01, 0.01, offsets.shape)
            ).tolist()
        else:
            s["leaf_count"] = int(rng.integers(9, 20))
        s["task"]["extension"] *= float(rng.uniform(0.85, 1.15))
        path = out / f"{count:04d}"
        for obj in [s["pot"], *s["fruits"]]:
            if obj.get("visual"):
                (path / "assets").mkdir(exist_ok=True, parents=True)
                for suffix in (".obj", ".png"):
                    shutil.copy2(
                        env.root / "assets" / (obj.get("id", "pot") + suffix),
                        path / "assets",
                    )
        compile_scene(s, path)
        check = StrawberryEnv(path)
        if any(c.dist < -0.0005 for c in check.data.contact):
            check.close()
            continue
        mj.mj_step(check.model, check.data, nstep=250)
        stable = (
            np.linalg.norm(check.data.body(check.target).xpos - check.fruit["position"])
            < 0.015
        )
        check.close()
        if not stable:
            continue
        np.savez_compressed(path / "trajectory.npz", **variant)
        metrics = replay(path)
        print(path, metrics, flush=True)
        count += 1
        if count == args.num_scenes:
            break
    env.close()
    if count < args.num_scenes:
        raise RuntimeError(f"Only generated {count} reachable scenes")


if __name__ == "__main__":
    main()
