"""Estimate effective sliding friction conditional on measured opening replay."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import yaml

from .compiler import compile_scene
from .environment import StrawberryEnv
from .vision import project


def track(ep, scene, tr, ev, rec):
    # Compare visible target centroids in the fixed wrist image. Track texture
    # between SAM detections, and reject conflicting or missing visual evidence.
    c = scene["calibration"]
    k = np.array(c["K"], float)
    start = ev["close"]
    if start is None:
        return []
    end = ev["release"] or len(tr["video_t"])
    tcp = project([0, 0, c["tcp"]], np.asarray(c["hand_eye"]), k)
    target = next(f for f in scene["fruits"] if f["id"] == scene["task"]["target"])
    first = max(0, start - 24)
    center = project(target["position"], tr["poses"][first], k)
    cap = cv2.VideoCapture(str(ep / "video.mp4"))
    cap.set(1, first)
    old = None
    features = None
    rows = []
    last = None
    any_sam = any(
        first <= int(f.name.split("_")[0]) < end
        and (int(f.name.split("_")[0]) - first) % 3 == 0
        for f in rec.glob("*_fruit_*.png")
        if f.name.split("_")[0].isdigit()
    )
    xmap, ymap = cv2.initUndistortRectifyMap(
        k, np.array(c["D"]), None, k, (640, 480), cv2.CV_16SC2
    )
    try:
        for i in range(first, end, 3):
            ok, raw = cap.read()
            if not ok:
                break
            cap.grab()
            cap.grab()
            im = cv2.remap(raw, xmap, ymap, cv2.INTER_LINEAR)
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            propagated = None
            if features is not None:
                nxt, ok, err = cv2.calcOpticalFlowPyrLK(old, gray, features, None)
                good = (ok[:, 0] > 0) & (err[:, 0] < 18)
                if good.sum() >= 4:
                    motion = (nxt - features)[good, 0]
                    delta = np.median(motion, axis=0)
                    if np.median(np.linalg.norm(motion - delta, axis=1)) < 5:
                        center += delta
                        propagated = nxt[good]
            old = gray
            features = propagated
            masks = [cv2.imread(str(p), 0) for p in rec.glob(f"{i}_fruit_*.png")]
            if not masks and not any_sam:
                b, g, r = cv2.split(im.astype(float))
                mask = ((r > 1.35 * g) & (r > 1.18 * b) & (r > 45)).astype("uint8")
                masks = [
                    cv2.drawContours(np.zeros_like(mask), [cnt], -1, 1, -1)
                    for cnt in cv2.findContours(
                        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )[0]
                    if cv2.contourArea(cnt) > 300
                ]
            candidates = []
            for m in masks:
                y, x = np.nonzero(m)
                if not 300 < len(x) < 32000:
                    continue
                pt = np.array([x.mean(), y.mean()])
                dist = np.linalg.norm(pt - center)
                if (
                    dist < (65 if last is None else 32)
                    and abs(pt[0] - tcp[0]) < 92
                    and abs(pt[1] - tcp[1]) < 125
                ):
                    candidates.append((dist, pt, m))
            if not candidates:
                if last is not None and i - last > 60:
                    break
                if features is not None and i >= start + 6:
                    rows.append([i, *(center - tcp)])
                continue
            _, center, m = min(candidates, key=lambda a: a[0])
            features = cv2.goodFeaturesToTrack(gray, 60, 0.01, 4, mask=m)
            last = i
            if i >= start + 6:
                rows.append([i, *(center - tcp)])
    finally:
        cap.release()
    return rows


def simulate(path, track, mu, variation=None):
    env = StrawberryEnv(path)
    try:
        m, d = env.model, env.data
        if not m.npair:
            raise ValueError("Contact identification needs explicit pairs")
        m.pair_friction[:, :2] = mu
        if isinstance(variation, tuple):
            stiffness, compliance = variation
            # Position servo gain and position feedback must stay matched.
            m.actuator_gainprm[6:, 0] *= stiffness
            m.actuator_biasprm[6:, 1] *= stiffness
            m.pair_solref[:, 0] *= compliance
        if variation == "force":
            m.actuator_forcerange[6:] *= 0.8
        if variation == "mass":
            m.body(env.target).mass[:] *= 1.2
            m.body(env.target).inertia[:] *= 1.2
            mj.mj_setConst(m, d)
        if variation == "radius":
            m.geom(env.target).size[:] *= 0.95
        c = env.scene["calibration"]
        tr = np.load(path / "trajectory.npz")
        rows = np.asarray(track)
        ts = tr["video_t"][rows[:, 0].astype(int)] + c["offset"]
        close = json.loads((path / "events.json").read_text())["close"]
        times = np.arange(
            max(tr["t"][0], tr["video_t"][close] + c["offset"] - 1.5),
            ts[-1] + 0.01,
            0.01,
        )
        actions = np.array([np.interp(times, tr["t"], v) for v in tr["actions"].T]).T
        env.set_pose(actions[0])
        K = np.array(c["K"])
        cam = np.eye(4)
        pred = []
        for t, a in zip(times, actions):
            _, _, _, _, info = env.step(a)
            if t + 0.005 < ts[len(pred)]:
                continue
            cam[:3, :3] = d.cam("wrist").xmat.reshape(3, 3) @ np.diag([1, -1, -1])
            cam[:3, 3] = d.cam("wrist").xpos
            delta = project(d.body(env.target).xpos, cam, K) - project(
                d.site("tcp").xpos, cam, K
            )
            pred.append(delta)
            if len(pred) == len(ts):
                break
            if (
                info["detached"]
                and np.linalg.norm(d.body(env.target).xpos - d.site("tcp").xpos) > 0.12
            ):
                pred.extend([[500.0, 500.0]] * (len(ts) - len(pred)))
                break
        if len(pred) != len(ts):
            raise ValueError("Track outside trajectory")
        return np.asarray(pred)
    finally:
        env.close()


def loss(real, pred):
    # Use relative displacement to remove the static offset between the visible
    # surface and the projected centre of the collision ellipsoid.
    diff = pred - real
    e = np.linalg.norm(diff - np.median(diff[:3], axis=0), axis=1)
    return float(np.minimum(e, 100).mean())


GRID = np.array([0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0])


def identify(grid, losses):
    scores = np.asarray(losses, float)
    mean = scores.mean(0)
    best = int(mean.argmin())
    rng = np.random.default_rng(42)
    boot = scores[rng.integers(len(scores), size=(500, len(scores)))].mean(1)
    near = grid[mean <= mean[best] + max(1.0, mean[best] * 0.05)]
    interval = [
        min(float(near.min()), float(np.percentile(grid[boot.argmin(1)], 2.5))),
        max(float(near.max()), float(np.percentile(grid[boot.argmin(1)], 97.5))),
    ]
    identifiable = bool(
        len(scores) >= 3
        and interval[1] - interval[0] < 0.75 * np.ptp(grid)
        and np.ptp(mean) > 1
    )
    return {
        "sliding": float(grid[best]) if identifiable else 2.0,
        "torsional": 0.004,
        "interval": interval,
        "identifiable": identifiable,
        "loss_px": mean.tolist(),
        "grid": grid.tolist(),
        "episodes": len(scores),
    }


def evaluate(job):
    src, out, grid, track, extra, prepare = job
    path = out / "fit_scenes" / src.name
    if prepare:
        s = yaml.safe_load((src / "scene.yaml").read_text())
        s["contact"] = {"sliding": 2.0}
        compile_scene(s, path)
        for item in ["trajectory.npz", "events.json"]:
            if (path / item).exists() and (path / item).resolve() != (
                src / item
            ).resolve():
                raise ValueError(
                    "Fit directory belongs to another scene. Use a new output directory."
                )
            if not (path / item).exists():
                (path / item).symlink_to((src / item).resolve())
    real = np.asarray(track)[:, 1:]
    results = {}
    for mu in grid:
        pred = simulate(path, track, mu, extra)
        results[float(mu)] = {"loss": loss(real, pred), "pred": pred.tolist()}
    return results


def discrepancy(real, pred, times, drop_s=None):
    """ABC distance in pixel equivalents. Event times are relative to track start."""

    def onset(x, limit):
        moved = np.linalg.norm(x - np.median(x[:3], axis=0), axis=1) > limit
        active = np.flatnonzero(moved[2:] & moved[1:-1] & moved[:-2])
        return times[active[0]] if len(active) else times[-1]

    dt = np.diff(times)
    valid = (dt > 0) & (dt < 0.25)
    delta = np.diff(pred - real, axis=0)[valid]
    speed = (
        np.minimum(np.linalg.norm(delta, axis=1) / dt[valid], 100).mean()
        if valid.any()
        else 0.0
    )
    cost = (
        loss(real, pred)
        + 0.1 * speed
        + 5 * min(2, abs(onset(real, 12) - onset(pred, 12)))
    )
    if drop_s is not None:
        if not 0 <= drop_s <= times[-1]:
            raise ValueError("Drop annotation outside observed track")
        cost += 10 * min(2, abs(onset(pred, 60) - drop_s))
    return float(cost)


def trial(job):
    path, track, params, drop_s = job
    rows = np.array(track)
    with np.load(path / "trajectory.npz") as tr:
        t = tr["video_t"][rows[:, 0].astype(int)]
    pred = simulate(path, track, params[0], tuple(params[1:]))
    return discrepancy(rows[:, 1:], pred, t - t[0], drop_s), loss(rows[:, 1:], pred)


def abc(params, distances):
    # Uniform discrete prior, rejection ABC with ties retained.
    d = np.mean(distances, axis=0)
    cutoff = float(np.quantile(d, 0.2))
    weights = (d <= cutoff).astype(float)
    weights /= weights.sum()
    centered = params - weights @ params
    cov = (centered.T * weights) @ centered
    scale = np.sqrt(np.maximum(0, np.diag(cov)))
    corr = [
        [
            float(cov[i, j] / (x * y)) if x * y > 1e-12 else None
            for j, y in enumerate(scale)
        ]
        for i, x in enumerate(scale)
    ]
    return dict(
        parameters=["sliding", "kp_scale", "solref_time_scale"],
        grid=params.tolist(),
        mean_distance=d.tolist(),
        threshold=cutoff,
        weights=weights.tolist(),
        correlation=corr,
    )


def infer_distribution(pool, tracks, out, labels):
    from itertools import product

    params = np.array(list(product(GRID, [0.8, 1.0, 1.2], [0.75, 1.0, 1.25])))
    jobs = [
        (out / "fit_scenes" / s.name, t, p, labels.get(s.name))
        for s, t in tracks.items()
        for p in params
    ]
    values = np.array(list(pool.map(trial, jobs))).reshape(len(tracks), len(params), 2)
    report = abc(params, values[:, :, 0])
    held = {}
    for i, s in enumerate(tracks):
        fold = abc(params, np.delete(values[:, :, 0], i, axis=0))
        held[s.name] = dict(
            expected_loss_px=float(values[i, :, 1] @ fold["weights"]),
            weights=fold["weights"],
        )
    report["heldout"] = held
    report["heldout_expected_px"] = float(
        np.mean([v["expected_loss_px"] for v in held.values()])
    )
    report["drop_annotations_s"] = labels
    (out / "abc.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser()
    for k in ["dataset", "scenes", "output", "views"]:
        p.add_argument("--" + k, type=Path, required=k != "views")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--abc", action="store_true")
    p.add_argument(
        "--drops", type=Path, help="Episode to seconds after first tracked sample"
    )
    a = p.parse_args()
    if a.drops and not a.abc:
        p.error("--drops requires --abc")
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    if not a.scenes.is_dir() or not any(a.scenes.glob("episode_*")):
        p.error("No episode scenes found")
    tracks = {}
    report = {}
    cv2.setNumThreads(1)
    for src in sorted(a.scenes.glob("episode_*")):
        s = yaml.safe_load((src / "scene.yaml").read_text())
        ev = json.loads((src / "events.json").read_text())
        tr = np.load(src / "trajectory.npz")
        rows = track(
            a.dataset / src.name,
            s,
            tr,
            ev,
            a.views / src.name if a.views else src / "reconstruction",
        )
        report[src.name] = {
            "track": rows,
            "valid": bool(
                len(rows) >= 10
                and tr["video_t"][rows[-1][0]] - tr["video_t"][rows[0][0]] >= 1
            ),
        }
        if report[src.name]["valid"]:
            tracks[src] = rows
        print(src.name, len(rows), flush=True)
    (out / "tracks.json").write_text(json.dumps(report))
    result = {
        "validated": False,
        "sliding": 2.0,
        "identifiable": False,
        "episodes": len(tracks),
    }
    if len(tracks) >= 3:
        with ProcessPoolExecutor(a.workers) as pool:

            def run(grid, extra=None, prepare=False):
                return list(
                    pool.map(
                        evaluate,
                        [(s, out, grid, t, extra, prepare) for s, t in tracks.items()],
                    )
                )

            results = run(GRID, prepare=True)
            # Refine every interval on the same grid across folds.
            fine = (GRID[:-1] + GRID[1:]) / 2
            for r, more in zip(results, run(fine)):
                r.update(more)
            grid = np.sort(np.r_[GRID, fine])
            scores = np.array([[r[m]["loss"] for m in grid] for r in results])
            result = identify(grid, scores)
            held = []
            for i, (src, r) in enumerate(zip(tracks, results)):
                fold = identify(grid, np.delete(scores, i, axis=0))
                mu = fold["sliding"]
                held.append([r[2.0]["loss"], r[mu]["loss"]])
                report[src.name].update(
                    fold=fold,
                    baseline_px=held[-1][0],
                    heldout_px=held[-1][1],
                    pred=r[mu]["pred"],
                    baseline=r[2.0]["pred"],
                )
            base, new = np.mean(held, axis=0)
            result.update(
                baseline_px=float(base),
                heldout_px=float(new),
                validated=bool(
                    result["identifiable"] and base > 0 and new <= 0.8 * base
                ),
            )
            result["sensitivity_px"] = {
                k: float(
                    np.mean(
                        [
                            r[result["sliding"]]["loss"]
                            for r in run([result["sliding"]], k)
                        ]
                    )
                )
                for k in ["mass", "force", "radius"]
            }
            (out / "validation.json").write_text(json.dumps(report))
            if a.abc:
                labels = json.loads(a.drops.read_text()) if a.drops else {}
                if labels.keys() - {s.name for s in tracks}:
                    raise ValueError("Drop annotations need a valid episode track")
                infer_distribution(pool, tracks, out, labels)
    (out / "contact.yaml").write_text(yaml.safe_dump(result))
    (out / "validation.json").write_text(json.dumps(report))
    print(result)


if __name__ == "__main__":
    main()
