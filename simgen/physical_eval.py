"""Build held-out bundles and replay controlled ablations."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from .legacy import infer_scene
from .compiler import compile_scene
from .cup_fit import locate_video
from .data import calibration, events, load_episode
from .physical_views import cup_frames
from .replay import replay


def prepare(a, ep):
    name = ep.name
    out = a.scenes / name
    out.mkdir(parents=True, exist_ok=True)
    cal = calibration(a.calibration / (name + "_excluded.yaml"))
    tr = load_episode(ep, cal)
    ev = events(tr)
    # Map the existing pre-grasp detections back through raw pixels into
    # the excluded camera. All variants use exactly the same fruit tracks.
    old = a.source / name
    prev = calibration(old / "calibration.yaml")
    obs = json.loads((old / "reconstruction/observations.json").read_text())
    for o in obs:
        ray = np.linalg.solve(prev["K"], [*o["center"], 1.0])
        uv = cv2.projectPoints(
            ray,
            np.zeros(3),
            np.zeros(3),
            np.array(prev["K"], float),
            np.array(prev["D"]),
        )[0]
        K = np.array(cal["K"], float)
        o["center"] = (
            cv2.undistortPoints(uv, K, np.array(cal["D"]), P=K).ravel().tolist()
        )
        o["radius"] *= K[0, 0] / prev["K"][0][0]
    scene = infer_scene(tr, cal, ev, obs, name)
    (out / "legacy.yaml").write_text(yaml.safe_dump(scene))
    scene["gripper"] = yaml.safe_load(
        (a.root / "gripper" / (name + "_excluded.yaml")).read_text()
    )
    ids = cup_frames(tr, ev)
    rec = a.root / "views" / name
    locate_video(scene, tr, rec, ids, ep / "video.mp4", out / "cup_diagnostics")
    compile_scene(scene, out)
    np.savez_compressed(out / "trajectory.npz", **tr)
    (out / "events.json").write_text(json.dumps(ev))
    link = out / "video.mp4"
    if not link.exists():
        link.symlink_to((ep / "video.mp4").resolve())
    print(name, scene["fit"]["cup"]["source"], flush=True)


def ablate(job):
    src, root, mode, mu, video = job
    s = yaml.safe_load((src / "scene.yaml").read_text())
    old = yaml.safe_load((src / "legacy.yaml").read_text())
    factors = {"all": {"gripper", "cup", "friction"}, "mesh": {"gripper"}}.get(
        mode, set(mode.split("+"))
    )
    if "cup" not in factors:
        s["cup"] = old["cup"]
        s["fit"]["cup"] = old["fit"]["cup"]
    if mode == "mesh":
        s["gripper"]["collision"] = "mesh"
    if "gripper" not in factors:
        s.pop("gripper")
    if mode in ("pair_default", "pair_low"):
        mu = 2.0 if mode == "pair_default" else 1.3
        factors.add("friction")
    if "friction" in factors and mu is not None:
        s["contact"] = {"sliding": mu}
    out = root / "ablation" / mode / src.name
    compile_scene(s, out)
    for item in ["video.mp4", "trajectory.npz", "events.json"]:
        if not (out / item).exists():
            (out / item).symlink_to((src / item).resolve())
    m = replay(out, compare=video and mode == "all", stride=10, trace=True)
    e = m["events_s"]
    row = {
        "episode": src.name,
        "mode": mode,
        "rmse_rad": m["rmse_rad"],
        "sliding_override": mu if "friction" in factors else None,
        "grasped": "grasped" in e,
        "detached": "detached" in e,
        "transport": m["transport"],
        "early_drop": m["early_drop"],
        "in_cup": "in_cup" in e,
        "success": m["success"],
    }
    print(row, flush=True)
    return row


def main():
    p = argparse.ArgumentParser()
    for k in ["root", "scenes", "dataset", "source", "calibration"]:
        p.add_argument("--" + k, type=Path, required=k in ["root", "scenes"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--video", action="store_true")
    a = p.parse_args()
    if a.dataset:
        eps = sorted(a.dataset.glob("episode_*"))
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(prepare, [a] * len(eps), eps))
        return
    validation = json.loads((a.root / "contact/validation.json").read_text())
    jobs = []
    for src in sorted(a.scenes.glob("episode_*")):
        mu = validation[src.name].get("fold", {}).get("sliding")
        if not validation[src.name].get("fold", {}).get("identifiable"):
            mu = None
        for mode in [
            "baseline",
            "mesh",
            "gripper",
            "cup",
            "friction",
            "pair_default",
            "pair_low",
            "gripper+cup",
            "gripper+friction",
            "cup+friction",
            "all",
        ]:
            jobs.append((src, a.root, mode, mu, a.video))
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(ablate, jobs))
    with (a.root / "comparison.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
