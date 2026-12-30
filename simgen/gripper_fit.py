"""Recover a piecewise convex visual finger profile in the flange frame."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

from .data import calibration, load_episode
from .physical_views import sample
from .vision import Sam

# Millimetres. Width bias applies to the full aperture.
KEYS = [
    "tip_z",
    "length",
    "half_depth",
    "tip_thickness",
    "heel_thickness",
    "flare",
    "y_offset",
    "tilt",
    "width_bias",
    "mid_thickness",
]
PRIOR = np.array([22, 62, 14, 8, 12, 2, 0, 0, 0.0, 14])
SCALE = np.array([6, 6, 4, 3, 5, 4, 4, 0.08, 1, 6])


def profile(x):
    return dict(zip(KEYS, map(float, x)))


def pieces(g, tcp, side):
    tip, length, d, t, b, f, y, slope, bias, mid = [g[k] for k in KEYS]
    tip += side * g.get("tip_skew", 0)
    rings = []
    for dz, thick, flare, depth in [
        (0, t, 0, d * 0.83),
        (0.28 * length, t, 0, d),
        (0.65 * length, mid, f * 0.45, d),
        (length, b, f, d),
        (length + 39, b, f, 12),
    ]:
        fraction = min(dz / length, 1)
        inner = (
            bias / 2
            + flare
            + g.get("toe", 0) * (1 - fraction)
            + side * (g.get("lateral", 0) + fraction * g.get("lean", 0))
        )
        if dz == 0:
            depth += g.get("tip_depth", 0)
        elif dz == 0.28 * length:
            thick += g.get("shoulder", 0)
        rings.append(
            [
                [side * (inner + a), y + slope * dz + c, tip - dz]
                for a in (0, thick)
                for c in (-depth, depth)
            ]
        )
    return np.array([rings[i] + rings[i + 1] for i in range(4)]) * 0.001 + [0, 0, tcp]


def polygons(g, cal, width):
    T = np.linalg.inv(cal["hand_eye"])
    verts = np.vstack(
        [pieces(g, cal["tcp"], s) + [s * width / 2, 0, 0] for s in (-1, 1)]
    )
    p = verts.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    uv = cv2.projectPoints(
        p,
        np.zeros(3),
        np.zeros(3),
        np.array(cal["K"], float),
        np.array(cal["D"], float),
    )[0]
    return [
        a[cv2.convexHull(a.astype("f"), returnPoints=False)[:, 0]]
        for a in uv.reshape(-1, 8, 2)
    ]


def render(g, cal, width):
    im = np.zeros((480, 640), np.uint8)
    for poly in polygons(g, cal, width):
        cv2.fillConvexPoly(im, np.rint(poly).astype("i"), 1)
    return im


def score(pred, m):
    def edge(a):
        e = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        return e

    a, b = edge(pred), edge(m)
    dist = np.r_[
        cv2.distanceTransform(1 - b, 2, 3)[a > 0],
        cv2.distanceTransform(1 - a, 2, 3)[b > 0],
    ]
    return float((pred & m).sum() / max(1, (pred | m).sum())), float(np.median(dist))


ROWS = np.arange(310, 480, 8)


def outline(mask):
    result = []
    for a in (mask[:, :320], mask[:, 320:]):
        if a.sum() < 2000:
            return
        top = np.where(a.sum(1) > 6)[0]
        if not len(top) or not 250 <= top[0] <= 325:
            return
        r = a[ROWS]
        if (r.sum(1) < 6).sum() > 2:
            return
        result.append(np.r_[r.argmax(1), 319 - r[:, ::-1].argmax(1), top[0]])
    result[1][:-1] += 320
    return np.array(result)


def projected(g, cal, w):
    polys = polygons(g, cal, w)
    out = []
    for group in (polys[:4], polys[4:]):
        v = np.vstack(group).astype(float)
        u = np.vstack([np.roll(p, 1, axis=0) for p in group])
        x, y = v.T[:, :, None]
        dx, dy = (u - v).T[:, :, None]
        t = (ROWS - y) / np.where(abs(dy) < 1e-8, 1e-8, dy)
        xx = x + dx * t
        ok = (t >= 0) & (t <= 1)
        left = np.where(ok, xx, 640).min(0)
        right = np.where(ok, xx, 0).max(0)
        out.append(np.r_[np.clip(left, 0, 639), np.clip(right, 0, 639), y.min()])
    return np.array(out)


def refine_edges(mask, im):
    # Search only near the SAM contour. Ignore weak edges and missing rows.
    a = outline(mask)
    if a is None or im is None:
        return a
    grad = abs(cv2.Sobel(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0))
    a = a.astype(float)
    for side in a:
        x = side[:-1].astype(int)
        offsets = np.arange(-4, 5)
        values = grad[np.tile(ROWS, 2)[:, None], (x[:, None] + offsets).clip(0, 639)]
        j = (values / (1 + offsets**2 / 8)).argmax(axis=1)
        i = np.arange(len(x))
        peak = values[i, j]
        l = values[i, np.maximum(j - 1, 0)]
        r = values[i, np.minimum(j + 1, 8)]
        valid = (peak > 55) & (j > 0) & (j < 8) & (x > 4) & (x < 635)
        delta = (0.5 * (r - l) / np.maximum(2 * peak - l - r, 1)).clip(-0.5, 0.5)
        side[:-1] += np.where(valid, offsets[j] + delta, 0)
    return a


def refine(samples, cal, initial):
    # Fit each exposure at its measured aperture. Use a symmetric contour
    # distance in the image plane with fixed correspondences per iteration.
    from scipy.spatial import cKDTree

    extra = ["tip_skew", "toe", "lateral", "lean", "tip_depth", "shoulder"]

    def geometry(x):
        return dict(profile(x), **dict(zip(extra, map(float, x[len(KEYS) :]))))

    prior = np.r_[PRIOR, np.zeros(len(extra))]
    scale = np.r_[SCALE, 2, 2, 2, 3, 3, 4]
    x = np.r_[[initial[k] for k in KEYS], np.zeros(len(extra))]
    widths, targets = zip(*samples)

    def predict(x):
        g = geometry(x)
        return np.array([projected(g, cal, w) for w in widths])

    target = np.array(targets)
    n = len(ROWS)

    def points(a):
        return np.stack(
            [a[..., :-1], np.broadcast_to(np.tile(ROWS, 2), a[..., :-1].shape)], -1
        ).reshape(-1, n, 2)

    observed = points(target)
    for stage in range(2):
        pred = points(predict(x))
        pairs = []
        for i, (a, b) in enumerate(zip(pred, observed)):
            for u, v, flip in [(a, b, False), (b, a, True)]:
                dist, j = cKDTree(v).query(u)
                keep = np.flatnonzero(dist < (32 if not stage else 16))
                pairs.extend((i, j[k], k) if flip else (i, k, j[k]) for k in keep)
        if not pairs:
            raise ValueError("No matching contour samples")
        i, j, k = np.array(pairs).T

        def residual(x):
            a = predict(x)
            err = points(a)[i, j] - observed[i, k]
            # Horizontal span error approximates symmetric difference area.
            span = (
                a[..., n : 2 * n]
                - a[..., :n]
                - (target[..., n : 2 * n] - target[..., :n])
            )
            return np.r_[
                err.ravel(),
                span.ravel(),
                (a - target).ravel(),
                ((a[..., -1] - target[..., -1]) * 6).ravel(),
                (x - prior) / scale * 12,
            ]

        opt = least_squares(
            residual,
            x,
            loss="soft_l1",
            f_scale=3,
            max_nfev=160,
            bounds=(
                [10, 50, 7, 3, 5, 0, -9, -0.2, 0, 4, -4, -4, -4, -6, -4, -2],
                [35, 78, 24, 18, 45, 15, 9, 0.2, 2, 30, 4, 4, 4, 6, 5, 10],
            ),
            ftol=1e-5,
        )
        x = opt.x
    return geometry(x), bool(opt.success)


def fit(samples, cal):
    # Equal weight per opening bin. Median contours suppress transient occluders.
    bins = {}
    for w, m in samples:
        a = outline(m)
        if a is not None:
            bins.setdefault(round(w / 0.005), []).append((w, a))
    if len(bins) < 2:
        raise ValueError("Need clean observations at multiple openings")
    data = [
        (np.median(w), np.median(a, axis=0))
        for w, a in (zip(*b) for b in bins.values())
    ]

    def residual(x):
        errors = np.array([projected(profile(x), cal, w) - a for w, a in data])
        errors[:, :, -1] *= 4
        return np.r_[errors.ravel(), (x - PRIOR) / SCALE * 18]

    opt = least_squares(
        residual,
        PRIOR,
        bounds=(
            [10, 50, 7, 3, 5, 0, -9, -0.2, 0, 4],
            [35, 78, 24, 18, 45, 15, 9, 0.2, 2, 30],
        ),
        loss="soft_l1",
        f_scale=6,
        diff_step=0.0001,
        max_nfev=70,
    )
    return profile(opt.x), {
        "bins": len(data),
        "converged": bool(opt.success),
        "singular_values": np.linalg.svd(
            opt.jac[: -len(KEYS)] * SCALE, compute_uv=False
        ).tolist(),
        "prior_bound": [k for k, b in zip(KEYS, opt.active_mask) if b],
    }


def fit_fold(hold, cal, folder, trajectories, rows, edges):
    c = calibration(folder / (hold.name + "_excluded.yaml")) if hold else cal
    widths = {
        ep: np.interp(t["video_t"] + c["offset"], t["t"], t["actions"][:, 6])
        for ep, t in trajectories.items()
    }
    g, diag = fit([(widths[e][i], m) for e, i, m, _ in rows if e != hold], c)
    g, ok = refine(
        [(widths[e][i], v) for (e, i), v in edges.items() if e != hold], c, g
    )
    diag["initial_converged"] = diag["converged"]
    diag["converged"] = ok
    return hold, c, widths, g, diag


def main():
    p = argparse.ArgumentParser()
    for k in ["dataset", "calibration", "output", "views", "sam"]:
        p.add_argument(
            "--" + k, type=Path, required=k in ["dataset", "calibration", "output"]
        )
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if not a.views and not a.sam:
        a.views = a.output.parent / "views"
        if not a.views.is_dir():
            p.error("Supply --sam or --views containing sampled jaw masks")
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    eps = sorted(a.dataset.glob("episode_*"))
    cal = calibration(a.calibration / "camera.yaml")
    sam = None
    rows = []
    trajectories = {ep: load_episode(ep, cal) for ep in eps}
    for ep in eps:
        d = (a.views or out / "views") / ep.name
        if not a.views:
            if sam is None:
                sam = Sam(a.sam, a.device)
            sample(ep, cal, d, sam)
        for path in sorted(d.glob("*_jaw.png")):
            i = int(path.name.split("_")[0])
            m = (cv2.imread(str(path), 0) > 0).astype("uint8")
            _n, cc, stats, _ = cv2.connectedComponentsWithStats(m)
            m = np.isin(cc, 1 + np.argsort(stats[1:, 4])[-2:]).astype("uint8")
            if outline(m) is not None:
                rows.append((ep, i, m, path))
    if len({r[0] for r in rows}) < 3:
        raise ValueError("Need at least three episodes")
    edges = {
        (e, i): refine_edges(m, cv2.imread(str(path.with_name(f"{i}_raw.jpg"))))
        for e, i, m, path in rows
    }
    metrics = []
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(a.workers) as pool:
        folds = [
            pool.submit(fit_fold, hold, cal, a.calibration, trajectories, rows, edges)
            for hold in eps + [None]
        ]
    all_ok = True
    for fold in folds:
        hold, c, widths, g, diag = fold.result()
        all_ok &= diag["converged"]
        result = {
            "collision": "box",
            "profile_mm": g,
            "diagnostics": diag,
            "camera": {k: c[k] for k in ("K", "D", "hand_eye", "tcp", "offset")},
        }
        if hold:
            for e, i, m, path in rows:
                if e != hold:
                    continue
                w = widths[e][i]
                pred = render(g, c, w)
                iou, err = score(pred, m)
                metrics.append(
                    {
                        "episode": e.name,
                        "frame": i,
                        "width_m": float(w),
                        "iou": iou,
                        "boundary_px": err,
                    }
                )
                im = cv2.imread(str(path.with_name(f"{i}_raw.jpg")))
                for mask, color in [(m, (0, 255, 0)), (pred, (0, 140, 255))]:
                    cv2.drawContours(
                        im,
                        cv2.findContours(
                            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )[0],
                        -1,
                        color,
                        2,
                    )
                cv2.imwrite(str(out / f"{e.name}_{i}.jpg"), im)
            (out / (hold.name + "_excluded.yaml")).write_text(yaml.safe_dump(result))
    med = float(np.median([r["iou"] for r in metrics]))
    err = float(np.median([r["boundary_px"] for r in metrics]))
    result.update(
        heldout_iou=med,
        boundary_px=err,
        valid=len(metrics),
        all_folds_converged=all_ok,
        robot_mask=bool(
            len(metrics) >= 3
            and med >= 0.85
            and err <= 4
            and all_ok
            and cal.get("calibrated", False)
        ),
    )
    (out / "gripper.yaml").write_text(yaml.safe_dump(result))
    (out / "validation.json").write_text(json.dumps(metrics, indent=2))
    print(result)


if __name__ == "__main__":
    main()
