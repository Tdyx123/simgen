"""Seeded variants. Never change fracture laws to rescue an attempt."""

import copy
import shutil

import numpy as np

from ..compiler import compile_scene
from ..pipeline import validate


def target(scene):
    return next(f for f in scene["fruits"] if f["id"] == scene["task"]["target"])


def move(obj, delta):
    obj["position"] = (np.asarray(obj["position"]) + delta).tolist()


def sample(base, level, rng):
    s = copy.deepcopy(base)
    if level == "L0":
        return s
    scale = 0.015 if level == "L1" else 0.035
    dp, dc = np.c_[rng.uniform(-scale, scale, (2, 2)), np.zeros(2)]
    move(s["pot"], dp)
    move(s["cup"], dc)
    for f in s["fruits"]:
        move(f, dp)
    if level != "L1":
        move(target(s), rng.uniform(-0.006, 0.006, 3))
    if level == "L3":
        top = np.array(s["pot"]["position"]) + [0, 0, s["pot"]["height"]]
        a = np.arange(rng.integers(9, 20)) * 2.4 + rng.uniform(-0.4, 0.4)
        s["leaf_count"] = len(a)
        s["leaf_offsets"] = (
            np.c_[
                np.cos(a) * 0.072,
                np.sin(a) * 0.072,
                0.055 + 0.018 * (np.arange(len(a)) % 4),
            ]
            + rng.uniform(-0.01, 0.01, (len(a), 3))
        ).tolist()
        s["fruits"] = [target(s)]
        count = rng.integers(1, 6)
        for i in range(50):
            if len(s["fruits"]) == count:
                break
            f = copy.deepcopy(target(s))
            f.pop("visual", None)
            f["id"] = f"fruit_extra_{i}"
            pos = top + rng.uniform([-0.07, -0.07, 0.04], [0.07, 0.07, 0.12])
            if all(
                np.linalg.norm(pos - v["position"]) > f["radius"] + v["radius"] + 0.01
                for v in s["fruits"]
            ):
                f["position"] = pos.tolist()
                s["fruits"].append(f)
    return s


def perturb(base, rng):
    s = copy.deepcopy(base)
    move(target(s), rng.uniform(-0.002, 0.002, 3))
    move(s["cup"], np.r_[rng.uniform(-0.002, 0.002, 2), 0])
    return s


def build(s, src, path):
    pot, cup = s["pot"], s["cup"]
    if (
        np.linalg.norm(np.subtract(pot["position"], cup["position"]))
        < pot["radius"] + cup["radius"] + 0.005
    ):
        raise ValueError("overlap")
    for i, f in enumerate(s["fruits"]):
        delta = np.subtract(f["position"], pot["position"])
        radius = f["radius"]
        if np.linalg.norm(delta[:2]) > 0.21 or (
            delta[2] < pot["height"] + 1.2 * radius
            and np.linalg.norm(delta[:2]) < pot["radius"] + radius + 0.001
        ):
            raise ValueError("branch")
        if (
            np.linalg.norm(np.subtract(f["position"], cup["position"])[:2])
            < cup["radius"] + radius
        ):
            raise ValueError("fruit_cup")
        if any(
            np.linalg.norm(np.subtract(f["position"], v["position"]))
            < 1.2 * (v["radius"] + radius)
            for v in s["fruits"][:i]
        ):
            raise ValueError("fruit_overlap")
    table = s.get("models", {}).get("table")
    if table:
        for obj in (pot, cup, *s["fruits"]):
            if np.any(
                abs(np.subtract(obj["position"][:2], table["center"])) + obj["radius"]
                > table["half_size"][:2]
            ):
                raise ValueError("table_bounds")
    for obj in [pot, *s["fruits"]]:
        if obj.get("visual"):
            (path / "assets").mkdir(parents=True, exist_ok=True)
            for suffix in (".obj", ".png"):
                name = obj.get("id", "pot") + suffix
                shutil.copy2(src / "assets" / name, path / "assets" / name)
    compile_scene(s, path)
    result = validate(path)
    if not result["stable"]:
        raise ValueError("unstable_scene")
    return result
