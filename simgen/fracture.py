"""Estimate detachment load from calibrated resultant-force pull trials."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter


def identify(path):
    """One pull per trial, unloaded start, sustained force drop after rupture."""
    trials = defaultdict(list)
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            trials[row["trial"]].append([float(row["t"]), float(row["force_n"])])
    peaks, rejected = {}, {}
    for trial, rows in trials.items():
        t, f = np.asarray(rows).T
        if len(t) < 20 or not np.isfinite(rows).all() or np.any(np.diff(t) <= 0):
            rejected[trial] = "invalid timestamps, non-finite or too few samples"
            continue
        t = t - t[0]
        baseline = f[t <= 0.1]
        if len(baseline) < 5:
            rejected[trial] = "need at least five baseline samples in 100 ms"
            continue
        zero = np.median(baseline)
        noise = 1.4826 * np.median(abs(baseline - zero))
        signal = median_filter(f - zero, size=3, mode="nearest")
        peak = float(np.max(signal))
        # Evaluate unloading after the last near-peak sample on a force plateau.
        k = int(np.flatnonzero(signal >= peak - max(2 * noise, 0.02 * abs(peak)))[-1])
        after = signal[(t > t[k] + 0.04) & (t <= t[k] + 0.15)]
        if (
            t[k] <= 0.1
            or peak <= max(6 * noise, 0.01)
            or len(after) < 3
            or np.median(after) > 0.45 * peak
            or np.max(np.diff(t)) > 0.05
        ):
            rejected[trial] = (
                "insufficient rise, missing data or no confirmed load drop"
            )
            continue
        peaks[trial] = dict(force_n=peak, time_s=float(t[k]))
    if len(peaks) < 3:
        raise ValueError(
            f"Require at least three valid pull trials. Rejected: {rejected}"
        )
    loads = np.array([v["force_n"] for v in peaks.values()])
    return dict(
        mode="force",
        break_force_n=float(np.median(loads)),
        q25_q75_n=np.quantile(loads, [0.25, 0.75]).tolist(),
        source=str(path),
        trials=peaks,
        rejected=rejected,
    )


def read_model(path):
    model = json.loads(Path(path).read_text())
    value = model["break_force_n"]
    if model["mode"] != "force" or not np.isfinite(value) or value <= 0:
        raise ValueError("Expected a positive finite break_force_n")
    if not np.isfinite(model.get("hold_s", 0.006)) or model.get("hold_s", 0.006) <= 0:
        raise ValueError("Expected a positive finite hold_s")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = identify(args.csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(result)
