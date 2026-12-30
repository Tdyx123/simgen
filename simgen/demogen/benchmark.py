"""Matched-budget B0-B5 evaluation. No successful rollouts are used as new sources."""

import argparse
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .generate import attempt, load_entries


def evaluate(job):
    args, _entries, i = job
    start = time.monotonic()
    row = attempt(job)
    path = args.output / f".candidate_{i:06d}"
    if path.exists():
        shutil.rmtree(path)
    row["seconds"] = time.monotonic() - start
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--levels",
        nargs="+",
        default=["L1", "L2", "L3"],
        choices=["L0", "L1", "L2", "L3"],
    )
    p.add_argument("--attempts", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout", nargs="*", default=[])
    p.add_argument("--leave-one-out", action="store_true")
    args = p.parse_args()
    entries = load_entries(args)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    jobs = []
    for k in range(6):
        out = args.output / f"B{k}"
        out.mkdir()
        config = argparse.Namespace(
            **{**vars(args), "output": out, "method": f"B{k}", "splice": False}
        )
        for i in range(args.attempts):
            jobs.append((config, entries, i))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(evaluate, jobs))
    summary = {}
    for method in sorted({x["method"] for x in rows}):
        subset = [x for x in rows if x["method"] == method]
        (args.output / method / "attempts.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in subset)
        )
        summary[method] = {
            "attempts": len(subset),
            "results": Counter(x["failure"] or "success" for x in subset),
            "success_by_level": {
                level: sum(x["failure"] is None and x["level"] == level for x in subset)
                for level in args.levels
            },
            "success_by_layout": {
                layout: sum(
                    x["failure"] is None and x["layout"] == layout for x in subset
                )
                for layout in sorted({x["layout"] for x in subset})
            },
            "mean_seconds": np.mean([x["seconds"] for x in subset]),
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
