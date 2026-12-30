import numpy as np

from .sampling import target


def rank(entries, scene, rng):
    fruit = target(scene)["position"]
    cup = scene["cup"]["position"]
    costs = []
    for e in entries:
        df = np.subtract(fruit, e["fruit"])
        dc = np.subtract(cup, e["cup"])
        conf = e["confidence"]
        uncertainty = (
            int(conf["fruit_source"] != "multiview") + int(conf["cup_source"] != "rim")
        ) / 2
        approach = np.array(e["approach"])
        delta = np.subtract(fruit, scene["pot"]["position"])
        angle = np.arccos(
            np.clip(
                np.dot(-delta, approach)
                / max(1e-9, np.linalg.norm(delta) * np.linalg.norm(approach)),
                -1,
                1,
            )
        )
        costs.append(
            [
                np.linalg.norm(df) + np.linalg.norm(dc),
                angle,
                np.linalg.norm(np.subtract(scene["initial_action"], e["initial"])),
                np.linalg.norm(df - dc),
                uncertainty,
            ]
        )
    x = np.array(costs)
    score = (x / np.maximum(x.max(0), 1e-9)) @ [0.25, 0.20, 0.15, 0.25, 0.15]
    ids = np.argsort(score)[:3]
    p = np.exp(-score[ids])
    return [entries[i] for i in rng.choice(ids, len(ids), replace=False, p=p / p.sum())]


def compatible(library, first, second):
    """Inspect actual held-fruit offset and velocity before blending two skills."""
    from scipy.spatial.transform import Rotation

    def hold(e):
        with np.load(library / (e["episode"] + ".npz")) as f:
            d = e["events"]["detached"]
            i = d + 20
            if (
                not f["privileged/grasped"][d : i + 1].all()
                or f["privileged/collision"][d : d + 120].any()
                or f["privileged/wrong"][d : d + 120].any()
            ):
                return None
            pose = f["obs/tcp_pose"][i]
            fruit = f["privileged/fruit_poses"][
                i, e["fruit_ids"].index(e["target"]), :3
            ]
            local = Rotation.from_quat(pose[[4, 5, 6, 3]]).inv().apply(fruit - pose[:3])
            return local, f["obs/joint_velocities"][i]

    a, b = hold(first), hold(second)
    return (
        a is not None
        and b is not None
        and np.linalg.norm(a[0] - b[0]) < 0.01
        and np.linalg.norm(a[1] - b[1]) < 0.6
    )
