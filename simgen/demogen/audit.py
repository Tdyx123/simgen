"""Read-only consistency audit for a published collection, with no renderer or raw inputs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .recording import duplicate, signature
from .segment import assess, phases


def require(condition, key):
    if not condition:
        raise ValueError(key)


def inspect(path):
    with h5py.File(path / "demo.hdf5", "r") as f:
        meta = json.loads(f.attrs["metadata"])
        require(meta == json.loads((path / "metadata.json").read_text()), "metadata")
        require(
            f.attrs["format"] == "simgen_demo_v1" and f.attrs["source"] == "synthetic",
            "format",
        )
        for name in ("scene.yaml", "scene.xml"):
            require((path / "scene" / name).is_file(), name)
        actions = f["actions"][:]
        n = len(actions)
        require(
            n > 0 and actions.shape == (n, 7) and np.isfinite(actions).all(), "actions"
        )
        require(
            np.array_equal(f["timestamps"][:], np.arange(n + 1) * 0.01), "timestamps"
        )
        for group in ("obs", "states", "privileged"):
            for key, x in f[group].items():
                if key in ("wrist_rgb", "cup_pose"):
                    continue
                require(len(x) == n + 1 and np.isfinite(x[:]).all(), x.name)
        require(f["annotations/correction_mask"].shape == (n,), "correction_mask")
        require(
            f["annotations/source_episode"].asstr()[:].tolist() == meta["sources"],
            "sources",
        )
        trace = {
            key: f["privileged/" + key][:]
            for key in (
                "grasped",
                "detached",
                "in_cup",
                "success",
                "touch",
                "wrong",
                "collision",
                "distance",
            )
        }
        metrics = meta["metrics"]
        r = assess(trace, metrics["release_index"])
        require(not r["failure"] and r["events"] == metrics["events"], "events")
        expected = phases(n, r["events"], metrics["release_index"])
        require(np.array_equal(f["annotations/phase"][:], expected), "phases")
        require(
            meta["replay_error"] <= 1e-6 and meta["scene_validation"]["stable"],
            "physics",
        )
        v = meta["perturbations"]
        gold = len(v) >= 5 and v.count(None) / len(v) >= 0.8
        require(meta["grade"] == ("Gold" if gold else "Silver"), "grade")
        sig = signature(
            {
                "actions": actions,
                "annotations/phase": expected,
                "obs/tcp_pose": f["obs/tcp_pose"][:],
            },
            meta,
        )
        require(np.allclose(sig, f["signature"][:], rtol=0, atol=1e-10), "signature")
        frames = 0
        if any(
            k in f for k in ("camera_timestamps", "camera_indices", "obs/wrist_rgb")
        ):
            rgb = f["obs/wrist_rgb"]
            frames = len(rgb)
            t = f["camera_timestamps"][:]
            idx = f["camera_indices"][:]
            require(rgb.shape == (len(t), 480, 640, 3) and rgb.dtype == np.uint8, "rgb")
            require(
                frames == int(np.floor(n * 0.01 * 30)) + 1
                and np.allclose(t, np.arange(frames) / 30),
                "camera_times",
            )
            require(np.array_equal(idx, np.rint(t * 100).astype(int)), "camera_indices")
            for i in (0, frames // 2, frames - 1):
                require(np.ptp(rgb[i]) > 0, "empty_image")
        return sig, meta, n, frames


def audit(root):
    manifest = json.loads((root / "manifest.json").read_text())
    require(
        sorted(manifest) == sorted(p.name for p in root.glob("episode_*")), "manifest"
    )
    require(bool(manifest), "empty")
    rows = list(map(json.loads, (root / "attempts.jsonl").read_text().splitlines()))
    published = {r["episode"] for r in rows if "episode" in r} - {
        r.get("supersedes") for r in rows
    }
    require(published == set(manifest), "attempt_log")
    records = []
    for name in manifest:
        try:
            records.append(inspect(root / name))
        except (OSError, KeyError, ValueError) as exc:
            raise ValueError(f"{name} {exc}") from exc
    pairs = cKDTree([r[1]["fruit"] for r in records]).query_pairs(0.005)
    for a, b in pairs:
        require(
            not duplicate(*records[a][:2], *records[b][:2]),
            f"duplicate {manifest[a]} {manifest[b]}",
        )
    return {
        "episodes": len(records),
        "actions": sum(r[2] for r in records),
        "rgb_frames": sum(r[3] for r in records),
        "visual_episodes": sum(r[3] > 0 for r in records),
        "grades": Counter(r[1]["grade"] for r in records),
        "replay_max": max(r[1]["replay_error"] for r in records),
        "trials": sum(len(r[1]["perturbations"]) for r in records),
        "trial_successes": sum(r[1]["perturbations"].count(None) for r in records),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
