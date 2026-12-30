"""Deterministic batch synthesis. A published episode is a verified action replay."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np
import yaml

from ..environment import StrawberryEnv
from ..generate import retarget as legacy
from . import motion, planner, sampling
from .control import Controller
from .executor import execute
from .recording import duplicate, save
from .segment import align
from .selection import compatible, rank
from .validation import grade, replay, trial


def prepare(args, entry, s, level, rng, space):
    path = Path(entry["scene"])
    fruit = sampling.target(s)["position"]
    cup = s["cup"]["position"]
    with np.load(args.library / (entry["episode"] + ".npz")) as tr:
        a = tr["actions"]
    marks = (
        entry["events"]["grasped"],
        entry["events"]["detached"],
        entry["marks"]["release"],
    )
    params = {}
    if args.method == "B1":
        with np.load(path / "trajectory.npz") as src:
            cal = yaml.safe_load((path / "scene.yaml").read_text())["calibration"]
            tr = legacy(
                src,
                cal,
                np.subtract(fruit, entry["fruit"]),
                np.subtract(cup, entry["cup"]),
            )
        if tr is None:
            raise ValueError("ik")
        _, a, _ = align(tr, cal["offset"])
    elif args.method != "B0" and level != "L0":
        params = motion.parameters(rng, level)
        a, marks = motion.retarget(a, entry, fruit, cup, params)
    if (a < space.low).any() or (a > space.high).any():
        raise ValueError("action_bounds")
    return a, marks, params


def attempt(job):
    args, entries, i = job
    rng = np.random.default_rng([args.seed, i])
    base = entries[int(rng.integers(len(entries)))]
    level = args.levels[i % len(args.levels)]
    path = args.output / f".candidate_{i:06d}"
    if path.exists():
        raise FileExistsError(path)
    row = {
        "attempt": i,
        "level": level,
        "layout": base["episode"],
        "method": args.method,
        "seed": args.seed,
    }
    try:
        src = Path(base["scene"])
        scene = sampling.sample(
            yaml.safe_load((src / "scene.yaml").read_text()), level, rng
        )
        if getattr(args, "leave_one_out", False):
            entries = [e for e in entries if e != base]
            if not entries:
                raise ValueError("empty_fold")
            candidates = [
                min(
                    entries,
                    key=lambda e: np.linalg.norm(
                        np.subtract(e["fruit"], base["fruit"])
                    ),
                )
            ]
        else:
            candidates = [base]
        if args.method >= "B3" and level != "L0":
            candidates = rank(entries, scene, rng)
        env = StrawberryEnv(src)
        space = env.action_space
        env.close()
        for entry in candidates:
            row["source"] = entry["episode"]
            try:
                a, marks, params = prepare(args, entry, scene, level, rng, space)
                break
            except ValueError:
                if entry is candidates[-1]:
                    raise
        sources = [entry["episode"]] * 6
        if args.splice and args.method >= "B3" and level != "L0":
            partial = getattr(args, "partial", [])
            picks = rank(partial, scene, rng) if partial else [entry]
            for pick in picks:
                matched = False
                for other in candidates:
                    if other is pick or not compatible(args.library, pick, other):
                        continue
                    try:
                        front = (
                            (a, marks, params)
                            if pick is entry
                            else prepare(args, pick, scene, level, rng, space)
                        )
                        back = (
                            (a, marks, params)
                            if other is entry
                            else prepare(args, other, scene, level, rng, space)
                        )
                        a, marks = motion.splice(
                            front[0], front[1], back[0], back[1], pick["length"]
                        )
                        params = {**front[2], "transfer": back[2]}
                        sources = [pick["episode"]] * 3 + [other["episode"]] * 3
                        entry = pick
                        row.update(
                            source=entry["episode"],
                            transfer=other["episode"],
                            pick_kind=pick["kind"],
                        )
                        matched = True
                        break
                    except ValueError:
                        continue
                if matched:
                    break
            if partial and "transfer" not in row:
                raise ValueError("incompatible_hold")
        scene["initial_action"] = a[0].tolist()
        scene["variant"] = row.copy()
        stable = sampling.build(scene, src, path / "scene")
        env = StrawberryEnv(path / "scene")
        try:
            if args.method >= "B3" and level != "L0":
                row["planned"] = planner.avoid(env, a, marks, rng)
            ctrl = (
                Controller(a, marks, entry["length"], args.method == "B5", entry["sag"])
                if args.method >= "B4" and level != "L0"
                else None
            )
            try:
                data, m = execute(
                    env,
                    a,
                    marks[2],
                    ctrl,
                    settle_steps=getattr(args, "settle_steps", 0),
                )
            finally:
                row["corrections"] = ctrl.events if ctrl else []
            if ctrl:
                params["source_sag"] = entry["sag"]
            row["metrics"] = m
            m["correction_fraction"] = float(
                np.mean(data["annotations/correction_mask"])
            )
            m["max_joint_step_rad"] = float(
                np.max(np.abs(np.diff(data["actions"][:, :6], axis=0)))
            )
            if m["failure"]:
                raise ValueError(m["failure"])
            meta = dict(
                **row,
                sources=sources,
                params=params,
                scene_validation=stable,
                mujoco=mj.__version__,
                target=env.target,
                fruit_ids=list(env.fruits),
                fruit=env.fruit["position"],
                cup=scene["cup"]["position"],
                pot=scene["pot"]["position"],
                confidence=base["confidence"],
                grade="Silver",
            )
        finally:
            env.close()
        meta["replay_error"] = replay(path / "scene", data, m)
        save(path / "demo.hdf5", data, meta)
        (path / "metadata.json").write_text(json.dumps(meta, indent=2))
        row["failure"] = None
    except ValueError as exc:
        row["failure"] = str(exc)
        if path.exists():
            shutil.rmtree(path)
    return row


def fingerprint(args):
    config = {
        k: str(v)
        for k, v in vars(args).items()
        if k not in ("workers", "num_demos", "max_attempts", "resume", "output")
    }
    config["implementation"] = hashlib.sha256(
        b"".join(
            p.read_bytes()
            for p in sorted(Path(__file__).parent.glob("*.py"))
            if p.stem not in ("report", "benchmark")
        )
    ).hexdigest()
    index = (args.library / "index.json").read_bytes()
    digest = hashlib.sha256(index)
    for e in json.loads(index):
        if e["kind"] == "diagnostic" or e["episode"] in args.holdout:
            continue
        scene = Path(e["scene"])
        for path in [
            args.library / (e["episode"] + ".npz"),
            scene / "scene.yaml",
            scene / "scene.xml",
        ]:
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    config["index"] = digest.hexdigest()
    config["mujoco"] = mj.__version__
    return config


def signature(path):
    with h5py.File(path / "demo.hdf5", "r") as f:
        return f["signature"][:], json.loads(f.attrs["metadata"])


def load_entries(args, kind="complete"):
    entries = [
        e
        for e in json.loads((args.library / "index.json").read_text())
        if e["kind"] == kind
        and e["episode"] not in args.holdout
        and e["marks"]["release"] is not None
    ]
    if not entries:
        raise ValueError(f"No {kind} source")
    for e in entries:
        with np.load(args.library / (e["episode"] + ".npz")) as f:
            e["initial"] = f["actions"][0].tolist()
            g = e["events"]["grasped"]
            pos = f["privileged/fruit_poses"][
                max(0, g - 300) : max(1, g - 150), e["fruit_ids"].index(e["target"]), :3
            ]
            e["sag"] = (np.median(pos, axis=0) - e["fruit"]).tolist()
    return entries


def run(args):
    out = args.output
    config = fingerprint(args)
    if (
        out.exists()
        and any(out.iterdir())
        and (not args.resume or json.loads((out / "config.json").read_text()) != config)
    ):
        raise ValueError("Use an empty output or --resume with matching configuration")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    entries = load_entries(args)
    if args.partial_grasps:
        args = argparse.Namespace(**vars(args), partial=load_entries(args, "partial"))
    log = out / "attempts.jsonl"
    previous = (
        list(map(json.loads, log.read_text().splitlines())) if log.exists() else []
    )
    start = len(previous)
    if any(i != row["attempt"] for i, row in enumerate(previous)):
        raise ValueError("Non-contiguous attempt log")
    if args.resume:
        # An interrupted batch is committed only through attempts.jsonl.
        for p in list(out.glob(".candidate_*")) + list(out.glob("episode_*")):
            if p.name.split("_")[-1].isdigit() and int(p.name.split("_")[-1]) >= start:
                archive = out / "interrupted"
                archive.mkdir(exist_ok=True)
                p.rename(archive / (p.name + "_" + str(len(list(archive.iterdir())))))
        committed = {row["episode"] for row in previous if "episode" in row} - {
            row.get("supersedes") for row in previous
        }
        for name in committed:
            if not (out / name).exists() and (out / "superseded" / name).exists():
                (out / "superseded" / name).rename(out / name)
        if committed != {p.name for p in out.glob("episode_*")}:
            raise ValueError("Published directories do not match committed attempts")
    seen = {path: signature(path) for path in sorted(out.glob("episode_*"))}
    (out / "manifest.json").write_text(json.dumps([p.name for p in seen], indent=2))
    with ProcessPoolExecutor(args.workers) as pool:
        while start < args.max_attempts and len(seen) < args.num_demos:
            size = min(
                args.workers, args.max_attempts - start, args.num_demos - len(seen)
            )
            jobs = [(args, entries, i) for i in range(start, start + size)]
            results = list(pool.map(attempt, jobs))
            pending = []
            for row in results:
                if row["failure"]:
                    continue
                path = out / f".candidate_{row['attempt']:06d}"
                dest = out / f"episode_{row['attempt']:06d}"
                pending.append((path, dest, row))

            trials = pool.map(
                trial,
                [
                    (path, k)
                    for path, _, _ in pending
                    for k in range(args.perturbations)
                ],
            )
            for path, dest, row in pending:
                m = grade(path, [next(trials) for _ in range(args.perturbations)])
                sig = signature(path)
                dup = next((p for p, v in seen.items() if duplicate(*sig, *v)), None)
                if dup:
                    old = seen[dup][1]

                    def quality(meta):
                        return (
                            meta["perturbations"].count(None),
                            -meta["metrics"].get("correction_fraction", 0),
                            -meta["metrics"]["max_distance_m"],
                        )

                    if quality(old) >= quality(m):
                        row["failure"] = "duplicate"
                        shutil.rmtree(path)
                        continue
                    # Retain the superseded trajectory outside the publication set.
                    (out / "superseded").mkdir(exist_ok=True)
                    dup.rename(out / "superseded" / dup.name)
                    row["supersedes"] = dup.name
                    del seen[dup]
                seen[dest] = sig
                path.rename(dest)
                row.update(episode=dest.name, grade=m["grade"])
            # Commit a complete batch with one rename. On crash, resume restores
            # superseded episodes and archives uncommitted outputs.
            temp = log.with_suffix(".tmp")
            temp.write_text(
                (log.read_text() if log.exists() else "")
                + "".join(json.dumps(row) + "\n" for row in results)
            )
            temp.replace(log)
            start += size
            print(f"{start} attempts, {len(seen)} accepted", flush=True)
            (out / "manifest.json").write_text(
                json.dumps([p.name for p in seen], indent=2)
            )
    if len(seen) < args.num_demos:
        raise SystemExit(f"Budget exhausted: {len(seen)}/{args.num_demos}")


def main():
    p = argparse.ArgumentParser()
    for k in ("library", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--levels", nargs="+", choices=["L0", "L1", "L2", "L3"], default=["L1", "L2"]
    )
    p.add_argument("--method", choices=["B" + str(i) for i in range(6)], default="B4")
    p.add_argument("--holdout", nargs="*", default=[])
    for k, v in [
        ("seed", 42),
        ("num-demos", 100),
        ("workers", 4),
        ("max-attempts", 2000),
        ("perturbations", 5),
    ]:
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument(
        "--settle-steps",
        type=int,
        default=0,
        help="Retain this many available source actions after first success",
    )
    p.add_argument("--splice", action="store_true")
    p.add_argument(
        "--partial-grasps",
        action="store_true",
        help="Require a validated partial pick followed by a complete carry skill",
    )
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.partial_grasps:
        args.splice = True
    if args.splice and (args.method < "B3" or "L0" in args.levels):
        p.error("Splicing requires B3-B5 and a variant layout")
    if (
        min(args.num_demos, args.workers, args.max_attempts) < 1
        or min(args.seed, args.perturbations, args.settle_steps) < 0
    ):
        p.error("Invalid budget or seed")
    run(args)


if __name__ == "__main__":
    main()
