"""Sensitivity checks on accepted demos. No changes to labels or training data."""

import argparse
import json
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from ..environment import StrawberryEnv
from .executor import execute
from .recording import read
from .sampling import build, perturb


def diagnose(job):
    path, i, physics = job
    data, meta = read(path / "demo.hdf5")
    src = path / "scene"
    scene = yaml.safe_load((src / "scene.yaml").read_text())
    rng = np.random.default_rng([meta["seed"], meta["attempt"], i, 2718])
    if physics:
        scene["contact"] = {"sliding": physics["sliding"]}
        scene["calibration"]["finger_kp"] *= physics["kp_scale"]
        scene["flex"]["stem_damping"] *= physics["damping_scale"]
        scene["task"]["extension"] *= physics["extension_scale"]
    else:
        scene = perturb(scene, rng)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            build(scene, src, Path(tmp))
            env = StrawberryEnv(tmp)
            try:
                actions = data["actions"]
                if not physics:
                    actions = np.vstack([actions, np.repeat(actions[-1:], 100, axis=0)])
                _, m = execute(env, actions, meta["metrics"]["release_index"])
                return m["failure"] or "success"
            finally:
                env.close()
        except ValueError as exc:
            return str(exc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--physics", type=Path, help="JSON array of sensitivity settings")
    args = p.parse_args()
    settings = json.loads(args.physics.read_text()) if args.physics else []
    jobs = []
    for file in sorted(args.root.glob("episode_*/metadata.json"))[: args.limit]:
        meta = json.loads(file.read_text())
        if args.physics:
            jobs.extend((file.parent, i, param) for i, param in enumerate(settings))
        else:
            jobs.extend(
                (file.parent, i, None)
                for i, v in enumerate(meta["perturbations"])
                if v == "settle"
            )
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(diagnose, jobs))
    name = "physics" if args.physics else "extended_settle"
    summary = Counter(results)
    (args.root / (name + ".json")).write_text(
        json.dumps(
            {
                "summary": summary,
                "settings": settings,
                "trials": [[path.name, i, r] for (path, i, _), r in zip(jobs, results)],
            },
            indent=2,
        )
    )
    print(summary)


if __name__ == "__main__":
    main()
