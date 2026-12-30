"""Fresh-model playback, same-state checks and independent perturbation trials."""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import yaml

from ..environment import StrawberryEnv
from .executor import execute
from .recording import read
from .sampling import build, perturb


def replay(scene, data, metrics):
    env = StrawberryEnv(scene)
    try:
        result, check = execute(
            env, data["actions"], metrics["release_index"], source=True
        )
    finally:
        env.close()
    if check["failure"] or len(result["actions"]) != len(data["actions"]):
        raise ValueError("replay_task")
    if any(
        abs(check["events"].get(k, -100) - v) > 1 for k, v in metrics["events"].items()
    ):
        raise ValueError("replay_events")
    err = max(
        float(np.max(np.abs(data[k] - result[k])))
        for k in ("states/qpos", "states/qvel")
    )
    if (
        not np.isfinite(err)
        or err > 1e-6
        or not np.array_equal(result["states/eq_active"], data["states/eq_active"])
    ):
        raise ValueError("replay_states")
    return err


def trial(job):
    path, i = job
    data, meta = read(path / "demo.hdf5")
    src = path / "scene"
    rng = np.random.default_rng([meta["seed"], meta["attempt"], i, 2718])
    with tempfile.TemporaryDirectory() as tmp:
        try:
            build(
                perturb(yaml.safe_load((src / "scene.yaml").read_text()), rng),
                src,
                Path(tmp),
            )
            env = StrawberryEnv(tmp)
            try:
                _, m = execute(
                    env, data["actions"], meta["metrics"]["release_index"], source=True
                )
                return m["failure"]
            finally:
                env.close()
        except ValueError as exc:
            return str(exc)


def verify(path):
    data, meta = read(path / "demo.hdf5")
    return replay(path / "scene", data, meta["metrics"])


def grade(path, results):
    with h5py.File(path / "demo.hdf5", "r+") as f:
        meta = json.loads(f.attrs["metadata"])
        meta["perturbations"] = results
        meta["grade"] = (
            "Gold"
            if len(results) >= 5 and results.count(None) / len(results) >= 0.8
            else "Silver"
        )
        f.attrs["metadata"] = json.dumps(meta)
    (path / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--perturbations", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    paths = sorted(args.root.glob("episode_*/demo.hdf5"))
    if not paths or args.perturbations < 0:
        p.error("Expected episodes and nonnegative perturbations")
    paths = [f.parent for f in paths]
    with ProcessPoolExecutor(args.workers) as pool:
        errors = list(pool.map(verify, paths))
        trials = pool.map(
            trial, [(path, i) for path in paths for i in range(args.perturbations)]
        )
        for path, err in zip(paths, errors):
            results = [next(trials) for _ in range(args.perturbations)]
            m = (
                grade(path, results)
                if results
                else json.loads((path / "metadata.json").read_text())
            )
            print(path.name, err, m["grade"], results, flush=True)


if __name__ == "__main__":
    main()
