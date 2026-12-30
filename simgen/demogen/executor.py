"""Execute only normal env actions, keeping observations and privileged data separate."""

import numpy as np

from ..replay import contact_sample
from .segment import assess, phases


def rigid_contact(env):
    # Compiler places table, wall, pot and cup on world body. Leaves may bend.
    ids = env.model.geom_bodyid
    return any(
        (ids[c.geom1] == 0 and 1 <= ids[c.geom2] <= 9)
        or (ids[c.geom2] == 0 and 1 <= ids[c.geom1] <= 9)
        for c in env.data.contact
        if c.dist < -0.0005
    )


def execute(env, actions, release, controller=None, *, source=False, settle_steps=0):
    obs, info = env.reset()
    d = env.data
    names = list(env.fruits)
    records = {}
    previous = None

    def record():
        nonlocal previous
        sample, previous = contact_sample(env, d.time, previous)
        for key in ("left_force_n", "right_force_n", "relative_speed_m_s"):
            records.setdefault("privileged/" + key, []).append(sample[key])
        records.setdefault("privileged/relative_position", []).append(previous)
        for k, v in obs.items():
            records.setdefault("obs/" + k, []).append(v)
        for k in ("qpos", "qvel", "eq_active"):
            records.setdefault("states/" + k, []).append(getattr(d, k).copy())
        for k, v in {
            "fruit_poses": [info["fruits"][key]["pose"] for key in names],
            "constraint_forces": [info["fruits"][key]["force_n"] for key in names],
            "distance": np.linalg.norm(info["fruit_pose"][:3] - obs["tcp_pose"][:3]),
            "touch": info["touch_time"] > 0
            or any(
                (c.geom1 == env.fid and c.geom2 in env.fingers)
                or (c.geom2 == env.fid and c.geom1 in env.fingers)
                for c in d.contact
            ),
            "wrong": any(
                v["detached"] for k, v in info["fruits"].items() if k != env.target
            ),
            "collision": rigid_contact(env),
            **{k: info[k] for k in ("grasped", "detached", "in_cup", "success")},
        }.items():
            records.setdefault("privileged/" + k, []).append(v)

    record()
    sent = []
    mask = []
    i = 0
    terminal = None
    while i < len(actions):
        a = actions[i]
        advance = True
        if controller:
            a, advance = controller.step(i, env, obs, info)
        if not env.action_space.contains(a):
            raise ValueError("action_bounds")
        if sent and (
            max(abs(a[:6] - sent[-1][:6])) > 0.045 or abs(a[6] - sent[-1][6]) > 0.012
        ):
            raise ValueError("discontinuous")
        mask.append(not advance or not np.array_equal(a, actions[i]))
        sent.append(a.copy())
        obs, _, done, _, info = env.step(a)
        if np.any(d.warning.number) or not np.isfinite(d.qpos).all():
            raise ValueError("unstable")
        record()
        if not advance:
            if release is not None and i < release:
                release += 1
            if len(sent) - i > len(actions) + 150:
                raise ValueError("timeout")
        else:
            i += 1
        if done and terminal is None:
            terminal = len(sent)
        if not source and terminal is not None and len(sent) >= terminal + settle_steps:
            break
    data = {k: np.asarray(v) for k, v in records.items()}
    trace = {k.split("/")[1]: v for k, v in data.items() if k.startswith("privileged/")}
    metrics = assess(trace, release)
    metrics["release_index"] = release
    data["annotations/phase"] = phases(
        len(sent), metrics["events"], len(sent) if release is None else release
    )
    data["annotations/correction_mask"] = np.array(mask)
    data["actions"] = np.asarray(sent)
    data["timestamps"] = np.arange(len(sent) + 1) * 0.01
    return data, metrics
