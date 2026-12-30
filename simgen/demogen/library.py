"""Rebuild a skill library from complete pipeline scenes. Never edit source episodes."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..data import load_episode
from ..environment import StrawberryEnv
from .executor import execute
from .motion import direction
from .segment import align, tcp


def extract(job):
    path, out, dataset, row = job
    env = StrawberryEnv(path)
    try:
        tr = dict(np.load(path / "trajectory.npz"))
        cal = env.scene["calibration"]
        if dataset:
            raw = load_episode(dataset / path.name, cal)
            for key in ("actions", "t", "video_t", "video_actions"):
                if not np.allclose(raw[key], tr[key], atol=1e-8, rtol=0):
                    raise ValueError("source_mismatch")
        t, a, marks = align(tr, cal["offset"])
        data, m = execute(env, a, marks["release"], source=True)
        ev = m["events"]
        skill = (
            "complete"
            if not m["failure"] and marks["close"] is not None
            else (
                "partial"
                if "detached" in ev
                and not data["privileged/wrong"][: ev["detached"] + 1].any()
                and not data["privileged/collision"][: ev["detached"] + 1].any()
                else "diagnostic"
            )
        )
        pose = tcp(a[:, :6], cal["tcp"])
        fruit = np.array(env.fruit["position"])
        cup = np.array(env.scene["cup"]["position"])
        ref = pose.copy()
        ref[:, :3, 3] -= np.where((data["annotations/phase"] >= 3)[:, None], cup, fruit)
        np.savez_compressed(
            out / (path.name + ".npz"), **data, relative_tcp=ref, source_t=t
        )
        entry = dict(
            episode=path.name,
            scene=str(path.resolve()),
            kind=skill,
            marks=marks,
            fruit=fruit.tolist(),
            cup=cup.tolist(),
            target=env.target,
            fruit_ids=list(env.fruits),
            length=cal["tcp"],
            confidence={
                k: row.get(k, "unknown")
                for k in (
                    "low_confidence",
                    "fruit_source",
                    "cup_source",
                    "table_source",
                )
            },
            **m,
        )
        if "grasped" in ev:
            g = ev["grasped"]
            entry["approach"] = direction(pose, g).tolist()
            if marks["close"] is not None:
                entry["grasp_delay_s"] = (g - marks["close"]) * 0.01
        return entry
    finally:
        env.close()


def safe_extract(job):
    try:
        return extract(job)
    except (ValueError, KeyError, OSError) as exc:
        return {"episode": job[0].name, "kind": "diagnostic", "failure": str(exc)}


def main():
    p = argparse.ArgumentParser()
    for k in ("scenes", "output", "dataset"):
        p.add_argument("--" + k, type=Path, required=k != "dataset")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = args.scenes / "summary.csv"
    rows = (
        {r["episode"]: r for r in csv.DictReader(summary.read_text().splitlines())}
        if summary.exists()
        else {}
    )
    jobs = [
        (f.parent, args.output, args.dataset, rows.get(f.parent.name, {}))
        for f in sorted(args.scenes.glob("*/scene.yaml"))
    ]
    if not jobs:
        p.error("No scenes")
    with ProcessPoolExecutor(args.workers) as pool:
        entries = list(pool.map(safe_extract, jobs))
    (args.output / "index.json").write_text(json.dumps(entries, indent=2))
    for e in entries:
        print(e["episode"], e["kind"], e["failure"], e.get("events"))
    if not any(e["kind"] == "complete" for e in entries):
        raise SystemExit("No complete source")


if __name__ == "__main__":
    main()
