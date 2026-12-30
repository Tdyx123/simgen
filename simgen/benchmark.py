"""Compare flexible and rigid variants using identical masks and trajectories."""

import argparse
import csv
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .legacy import infer_scene
from .compiler import compile_scene
from .replay import replay


def compare_episode(job):
    src, out = job
    rec = src / "reconstruction"
    tr = np.load(src / "trajectory.npz")
    events = json.loads((src / "events.json").read_text())
    obs = json.loads((rec / "observations.json").read_text())
    cal = yaml.safe_load((src / "calibration.yaml").read_text())
    scene = infer_scene(tr, cal, events, obs, src.name)
    result = {"episode": src.name, "fruit_count": len(scene["fruits"])}
    for mode in ("flex", "rigid"):
        path = out / mode / src.name
        if mode == "rigid":
            scene.pop("flex")
        compile_scene(scene, path)
        for filename in ("trajectory.npz", "events.json", "calibration.yaml"):
            shutil.copyfile(src / filename, path / filename)
        for item in ("video.mp4", "reconstruction"):
            link = path / item
            if not link.exists():
                link.symlink_to((src / item).resolve())
        m = replay(path, settle=0.5)
        result[mode + "_including_hold"] = m["success"] or m["success_during_hold"]
        result[mode + "_rmse_rad"] = m["rmse_rad"]
        result[mode + "_success"] = m["success"]
        result[mode + "_bend_rad"] = m["max_bend_rad"]
        result[mode + "_detached"] = "detached" in m["events_s"]
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = [(p, args.output) for p in sorted(args.source.glob("episode_*"))]
    if not jobs:
        parser.error("Expected episode_* scene bundles")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(compare_episode, jobs))
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for mode in ("rigid", "flex"):
        print(mode, sum(row[mode + "_success"] for row in rows), len(rows))


if __name__ == "__main__":
    main()
