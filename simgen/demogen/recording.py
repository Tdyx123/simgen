import json

import h5py
import numpy as np


def signature(data, meta):
    pose = data["obs/tcp_pose"][:-1]
    phase = data["annotations/phase"]
    rows = []
    for k in range(6):
        ids = np.flatnonzero(phase == k)
        if not ids.size:
            ids = np.array([np.searchsorted(phase, k).clip(0, len(phase) - 1)])
        i = ids[np.linspace(0, len(ids) - 1, 32).astype(int)]
        ref = meta["fruit"] if k < 3 else meta["cup"]
        rows.append(np.c_[pose[i, :3] - ref, pose[i, 3:], data["actions"][i, 6]])
    return np.vstack(rows)


def duplicate(s, m, t, n):
    if any(
        np.linalg.norm(np.subtract(m[k], n[k])) >= 0.005
        for k in ("fruit", "cup", "pot")
    ):
        return False
    rms = lambda x: np.sqrt(np.mean(np.sum(x * x, axis=1)))
    angle = 2 * np.arccos(np.clip(abs(np.sum(s[:, 3:7] * t[:, 3:7], axis=1)), 0, 1))
    return (
        rms(s[:, :3] - t[:, :3]) < 0.005
        and rms(s[:, 7:] - t[:, 7:]) < 0.002
        and np.sqrt(np.mean(angle**2)) < np.deg2rad(3)
    )


def save(path, data, meta):
    with h5py.File(path, "w") as f:
        f.attrs["format"] = "simgen_demo_v1"
        f.attrs["source"] = "synthetic"
        f.attrs["metadata"] = json.dumps(meta)
        for k, v in data.items():
            f.create_dataset(k, data=v, compression="lzf")
        f.create_dataset(
            "annotations/source_episode", data=np.array(meta["sources"], dtype="S")
        )
        f.create_dataset("privileged/cup_pose", data=np.r_[meta["cup"], 1, 0, 0, 0])
        f.create_dataset("signature", data=signature(data, meta))


def read(path):
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs["metadata"])
        data = {
            k: f[k][:]
            for k in (
                "actions",
                "timestamps",
                "states/qpos",
                "states/qvel",
                "states/eq_active",
                "annotations/phase",
                "obs/tcp_pose",
            )
        }
    return data, meta
