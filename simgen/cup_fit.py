"""Fit a stationary, upright cup to undistorted rim arcs and optional wall points."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from .vision import project


def arcs(im, masks):
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    # The collection cup has a narrow red lip around a light interior.
    red = ((h < 15) | (h > 167)) & (s > 38) & (v > 110)
    white = (v > 130) & (s < 88)
    roi = cv2.dilate(red.astype("uint8"), np.ones((7, 7), np.uint8)) & white
    candidates = []
    for m in [*masks, roi]:
        for contour in cv2.findContours(
            m.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )[0]:
            x, y, w, l = cv2.boundingRect(contour)
            if not (40 <= w <= 360 and l >= 9 and y > 4 and y < 450):
                continue
            px = np.arange(x, x + w)
            py = np.full(w, 480)
            np.minimum.at(py, contour[:, 0, 0] - x, contour[:, 0, 1])
            keep = (px > x + 0.08 * w) & (px < x + 0.92 * w) & (py < 470)
            px, py = px[keep], py[keep]
            if len(px) < 30 or white[py + 6, px].mean() < 0.5:
                continue
            # Reject vertical occlusion edges, fruit and straight highlights.
            coeff = np.polyfit(px - px.mean(), py, 2)
            err = abs(np.polyval(coeff, px - px.mean()) - py)
            if not 0.001 < coeff[0] < 0.035 or np.median(err) > 3:
                continue
            pts = np.c_[px, py][err < 4]
            if len(pts) < 30:
                continue
            if (
                l > 0.75 * w
                and l < 1.3 * w
                and y + l < 477
                and cv2.contourArea(contour) > 0.63 * w * l
            ):
                ellipse = cv2.fitEllipse(contour)
                if min(ellipse[1]) > 0.76 * max(ellipse[1]):
                    pts = contour[:, 0]
            candidates.append(pts[np.linspace(0, len(pts) - 1, 40, dtype=int)])
    return candidates


def solve(views, poses, K, table, r, h, cloud=None, diagnostics=None, *, fixed=False):
    from scipy.spatial.distance import pdist

    K = np.asarray(K)

    def fail(reason, **extra):
        if diagnostics is not None:
            diagnostics.update(fallback=reason, **extra)
        return None

    # Intersect each camera ray with the proposed rim plane. Pixel-scaled radial
    # errors stay differentiable for partial arcs and require no point matching.
    ids = np.array([i for i, uv in views])
    if len(set(ids)) < 3:
        return fail("insufficient arcs" if len(ids) else "no rim detections")
    cams = poses[ids]
    C = cams[:, :3, 3]
    uv = np.array([a for i, a in views])
    rays = (
        np.concatenate([uv, np.ones((*uv.shape[:2], 1))], axis=2)
        @ np.linalg.inv(K).T
        @ cams[:, :3, :3].transpose(0, 2, 1)
    )
    valid = (rays[:, :, 2] < -0.15).all(1)
    if len(set(ids[valid])) < 3:
        return fail("insufficient downward views")
    rays = rays[valid]
    C = C[valid]
    ids = ids[valid]

    def xy(z):
        depth = (z - C[:, None, 2]) / rays[:, :, 2]
        return C[:, None, :2] + rays[:, :, :2] * depth[:, :, None], depth

    def residual(p):
        pts, depth = xy(p[2] + p[4])
        return (
            (np.linalg.norm(pts - p[:2], axis=2) - p[3])
            * K[0, 0]
            / np.maximum(depth, 0.02)
        )

    seeds = []
    for pts in xy(table + h)[0]:
        center = np.linalg.lstsq(
            np.c_[2 * pts, np.ones(len(pts))], (pts**2).sum(1), rcond=None
        )[0][:2]
        if 0.012 < np.linalg.norm(pts - center, axis=1).mean() < 0.14:
            seeds.append(np.r_[center, table, r, h])
        # Short visible arcs give poorly conditioned unconstrained circle fits.
        # Initialize both possible centres from the chord and nominal radius.
        a, b = pts[0], pts[-1]
        length = np.linalg.norm(b - a)
        if 0.005 < length < 2 * r:
            normal = np.array([a[1] - b[1], b[0] - a[0]]) / length
            offset = np.sqrt(r * r - (length / 2) ** 2) * normal
            for sign in (-1, 1):
                seeds.append(np.r_[(a + b) / 2 + sign * offset, table, r, h])
    if not seeds:
        return fail("degenerate rim arcs")

    def select(p):
        err = np.median(abs(residual(p)), axis=1)
        idx = np.argsort(err)
        return idx[np.unique(ids[idx], return_index=True)[1]], err

    def cost(p):
        idx, e = select(p)
        return np.minimum(e[idx], 18).mean()

    init = min(seeds, key=cost)
    wall = np.empty((0, 3))
    if cloud is not None:
        good = (
            (cloud[:, 2] > table)
            & (cloud[:, 2] < table + h)
            & (abs(np.linalg.norm(cloud[:, :2] - init[:2], axis=1) - r) < 0.02)
        )
        wall = cloud[good][:300]

    def objective(p):
        reg = (p[2:] - [table, r, h]) / [0.006, 0.009, 0.012]
        surface = (np.linalg.norm(wall[:, :2] - p[:2], axis=1) - p[3]) / 0.004
        return np.r_[residual(p)[idx].ravel(), reg * 4, surface]

    for threshold in (35, 12, 7):
        idx, e = select(init)
        idx = idx[e[idx] < threshold]
        if len(idx) < 3:
            return fail("inconsistent arcs", consistent_views=len(idx))
        baseline = float(pdist(C[idx]).max())
        if baseline < 0.015:
            return fail(
                "insufficient baseline", baseline_m=baseline, consistent_views=len(idx)
            )
        if fixed:
            opt = least_squares(
                lambda xy: objective(np.r_[xy, table, r, h]),
                init[:2],
                loss="soft_l1",
                f_scale=2,
            )
            init = np.r_[opt.x, table, r, h]
            continue
        opt = least_squares(
            objective,
            init,
            bounds=(
                [-np.inf, -np.inf, table - 0.025, 0.022, 0.035],
                [np.inf, np.inf, table + 0.025, 0.079, 0.135],
            ),
            loss="soft_l1",
            f_scale=2,
        )
        init = opt.x
    if not opt.success or (xy(init[2] + init[4])[1][idx] < 0.05).any():
        return fail("invalid depth or optimizer failure")
    err = float(np.median(abs(residual(init)[idx])))
    if err > 5:
        return fail("excessive rim residual", median_px=err)
    return init, {
        "views": len(idx),
        "median_px": err,
        "frames": ids[idx].tolist(),
        "surface_points": len(wall),
        "baseline_m": baseline,
    }


def circle(p):
    t = np.arange(120) * np.pi / 60
    return np.c_[np.cos(t) * p[3], np.sin(t) * p[3], np.full_like(t, p[4])] + p[:3]


def scan_video(video, rec, ids, cal, n, out):
    """Supplement the release window without overwriting SAM caches."""
    out.mkdir(parents=True, exist_ok=True)
    K = np.array(cal["K"], float)
    maps = cv2.initUndistortRectifyMap(
        K, np.array(cal["D"]), None, K, (640, 480), cv2.CV_16SC2
    )
    wanted = set(range(0, n, 3)) | set(ids) | {n - 1}
    from .vision import open_video

    cap = open_video(video)
    frames = []
    try:
        for i in range(n):
            if not cap.grab():
                raise ValueError(f"Missing video frame {i}")
            if i not in wanted:
                continue
            if i in ids and (rec / f"{i}.jpg").exists():
                frames.append(i)
                continue
            ok, raw = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode {i}")
            im = cv2.remap(raw, *maps, cv2.INTER_LINEAR)
            if arcs(im, []):
                if not cv2.imwrite(str(out / f"{i}.jpg"), im):
                    raise OSError(out)
                frames.append(i)
    finally:
        cap.release()
    return frames


def propagate(images, masks):
    # Transfer SAM regions in both directions, refreshing at every detection.
    # Reject inconsistent forward/backward flow and re-detect arcs on target RGB.
    extra = {}
    for order in (sorted(images), sorted(images, reverse=True)):
        old = prev = None
        active = []
        for i in order:
            gray = cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY)
            if masks[i]:
                active = masks[i]
                anchor = i
            elif active and abs(i - anchor) <= 24 and abs(i - prev) <= 6:
                moved = []
                for mask in active:
                    pts = cv2.goodFeaturesToTrack(
                        old,
                        80,
                        0.01,
                        4,
                        mask=cv2.dilate(mask, np.ones((9, 9), np.uint8)),
                    )
                    if pts is None or len(pts) < 6:
                        continue
                    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(old, gray, pts, None)
                    back, success, _ = cv2.calcOpticalFlowPyrLK(gray, old, nxt, None)
                    good = (ok & success).ravel().astype(bool) & (
                        np.linalg.norm(back - pts, axis=2).ravel() < 1.5
                    )
                    if good.sum() < 6:
                        continue
                    A, inliers = cv2.estimateAffinePartial2D(pts[good], nxt[good])
                    if (
                        A is not None
                        and inliers.sum() >= 6
                        and 0.75 < np.linalg.det(A[:, :2]) < 1.35
                    ):
                        moved.append(
                            cv2.warpAffine(
                                mask, A, gray.shape[::-1], flags=cv2.INTER_NEAREST
                            )
                        )
                active = moved
                extra.setdefault(i, []).extend(moved)
            else:
                active = []
            old, prev = gray, i
    return extra


def locate(scene, tr, rec, ids, cloud=None, output=None, obs=None, supplement=None):
    cal = scene["calibration"]
    K = np.asarray(cal["K"])
    poses = tr["poses"]
    views = []
    images, regions = {}, {}

    def frame(i):
        path = rec / f"{i}.jpg"
        return path if path.exists() or supplement is None else supplement / path.name

    for i in ids:
        im = cv2.imread(str(frame(i)))
        if im is None:
            continue
        paths = (
            rec.glob(f"{i}_cup_*.png")
            if obs is None
            else [
                rec / o["mask"] for o in obs if o["frame"] == i and o["label"] == "cup"
            ]
        )
        masks = [cv2.imread(str(p), 0) for p in sorted(paths)]
        if any(m is None for m in masks):
            raise ValueError(f"Unreadable cup mask at frame {i}")
        images[i], regions[i] = im, masks
        views.extend((i, a) for a in arcs(im, masks))

    if supplement is not None:
        # A pot rim against a white wall can look like a cup. A real cup
        # has a light interior below the lip and sits outside the pot.
        def plausible(i, arc):
            x, y = arc.T
            hsv = cv2.cvtColor(images[i], cv2.COLOR_BGR2HSV)
            band = hsv[(y[:, None] + [6, 10, 14]).clip(0, 479), x[:, None]]
            outside = hsv[(y[:, None] - [6, 10, 14]).clip(0, 479), x[:, None]]
            if ((outside[:, :, 1] < 100) & (outside[:, :, 2] > 100)).mean() < 0.45:
                return False
            if ((band[:, :, 1] < 90) & (band[:, :, 2] > 115)).mean() < 0.55:
                return False
            ray = poses[i, :3, :3] @ np.linalg.solve(K, np.r_[arc.mean(0), 1])
            origin = poses[i, :3, 3]
            if ray[2] >= -0.15:
                return False
            point = origin + ray * (
                (scene["table_z"] + cal["cup_height"] - origin[2]) / ray[2]
            )
            pot = scene["pot"]
            return np.linalg.norm(point[:2] - pot["position"][:2]) > pot["radius"]

        views = [(i, a) for i, a in views if plausible(i, a)]
    propagated = []
    if supplement is not None:
        for i, masks in propagate(images, regions).items():
            for arc in arcs(images[i], masks):
                x, y = arc.T
                hsv = cv2.cvtColor(images[i], cv2.COLOR_BGR2HSV)
                red = (
                    ((hsv[:, :, 0] < 15) | (hsv[:, :, 0] > 167))
                    & (hsv[:, :, 1] > 38)
                    & (hsv[:, :, 2] > 110)
                )
                if (
                    cv2.dilate(red.astype("uint8"), np.ones((7, 7), np.uint8))[
                        y, x
                    ].mean()
                    > 0.7
                ):
                    if plausible(i, arc) and not any(
                        j == i and np.array_equal(a, arc) for j, a in views
                    ):
                        propagated.append((i, arc))

    diag = {}

    def estimate(v, points=None, diagnostics=None):
        return solve(
            v,
            poses,
            K,
            scene["table_z"],
            cal["cup_radius"],
            cal["cup_height"],
            points,
            diagnostics,
        )

    result = estimate(views + propagated, cloud, diag)
    old = scene["fit"]["cup"]
    if result is None:
        old.update(
            **diag,
            candidate_frames=len({i for i, _ in views}),
        )
        scene["warnings"].append("Cup rim unverified. Retaining legacy estimate.")
        return
    p, stats = result
    stats["propagated_candidates"] = len(propagated)
    frames = sorted({i for i, _ in views})
    held = []
    shifts = []
    centers = []
    for j in range(3):
        test = set(frames[j::3])
        fit = estimate([(i, a) for i, a in views if i not in test])
        if not fit:
            continue
        q = fit[0]
        centers.append(q[:3])
        shifts.append(float(np.linalg.norm(q[:3] - p[:3])))
        for i in test:
            proj = project(circle(q), poses[i], K)
            held.append(
                float(
                    min(
                        np.median(np.linalg.norm(a[:, None] - proj, axis=2).min(1))
                        for k, a in views
                        if k == i
                    )
                )
            )
    stats.update(
        source="rim",
        visual_position=p[:3].tolist(),
        heldout_px=float(np.median(held)) if held else None,
        heldout_views=len(held),
        subset_std_m=np.std(centers, axis=0, ddof=1).tolist()
        if len(centers) > 1
        else None,
        subset_shift_m=float(np.median(shifts)) if shifts else None,
        legacy=old,
    )
    scene["fit"]["cup"] = stats
    pos = p[:3].copy()
    pos[2] = scene["table_z"]
    pot = scene["pot"]
    if not held or stats["heldout_px"] > 5 or stats["subset_shift_m"] > 0.01:
        stats.update(
            source="legacy",
            fallback=(
                "missing holdout"
                if not held
                else "holdout residual"
                if stats["heldout_px"] > 5
                else "unstable subsets"
            ),
        )
        scene["warnings"].append(
            "Cup failed held-out validation. Retaining legacy estimate."
        )
    elif np.linalg.norm(pos[:2] - pot["position"][:2]) < p[3] + pot["radius"] + 0.012:
        stats.update(source="legacy", fallback="visual cup intersects pot")
        scene["warnings"].append(
            "Rim solution intersects pot. Retaining legacy estimate."
        )
    else:
        scene["cup"] = {
            "position": pos.tolist(),
            "radius": float(p[3]),
            "height": float(p[4]),
        }
    stats["simulation_position"] = scene["cup"]["position"]
    if output:
        output.mkdir(exist_ok=True, parents=True)
        for i in stats["frames"]:
            im = images[i].copy()
            cv2.polylines(
                im, [np.int32(project(circle(p), poses[i], K))], True, (0, 255, 80), 2
            )
            cv2.imwrite(str(output / f"rim_{i}.jpg"), im)


def locate_video(scene, tr, rec, ids, video, output, cloud=None, obs=None):
    from copy import deepcopy

    trial = deepcopy(scene)
    locate(trial, tr, rec, ids, cloud, output, obs)
    first = trial["fit"]["cup"]
    if first["source"] == "rim":
        scene.update(trial)
        return
    supplement = output.parent / "scan"
    frames = scan_video(
        video, rec, ids, scene["calibration"], len(tr["video_t"]), supplement
    )
    locate(scene, tr, rec, frames, cloud, output, obs, supplement)
    scene["fit"]["cup"]["initial_failure"] = first
