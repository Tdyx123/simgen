"""Metric visual mesh fitting and UV baking. Physics stays on analytic proxies."""

import cv2
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from .vision import project


def scale_shape(v, size):
    extent = np.ptp(v, axis=0)
    if np.min(extent) < 1e-7 or not np.isfinite(v).all():
        raise ValueError("Degenerate mesh")
    return (v - (v.min(0) + v.max(0)) * 0.5) * size / extent


def align(v, size, center, views, K, pot=False):
    # Score the 24 proper axis rotations using multiple observed silhouettes.
    sample = v[:: max(1, len(v) // 750)]
    best = -1
    for rot in Rotation.create_group("O").as_matrix():
        xyz = scale_shape(sample @ rot, size)
        # A pot stands on its flat base. Partial masks of the side wall alone
        # can otherwise favour an upside-down or sideways object.
        support = 0.0
        if pot:
            floor = xyz[xyz[:, 2] < -0.44 * size[2], :2]
            rim = xyz[xyz[:, 2] > 0.39 * size[2], :2]
            support = (
                np.prod(np.ptp(floor, axis=0) / size[:2]) * 0.35
                + np.prod(np.ptp(rim, axis=0) / size[:2]) * 0.55
            )
            support += 0.2 * np.mean(np.linalg.norm(floor, axis=1) < 0.31 * size[0])
        xyz += center
        scores = []
        for pose, mask, _ in views[:6]:
            uv = project(xyz, pose, K).astype("int32")
            hull = cv2.convexHull(uv)
            pred = cv2.fillConvexPoly(np.zeros_like(mask), hull, 1)
            scores.append((pred & mask).sum() / max(1, (pred | mask).sum()))
        score = np.mean(scores)
        if score + support > best:
            best = score + support
            best_iou = score
            chosen = rot
    return scale_shape(v @ chosen, size), float(best_iou)


def hull(size, center, views, K, pot):
    """Conservative silhouette carving within an approximate measured envelope."""
    grid = np.mgrid[-1:1:37j, -1:1:37j, -1:1:37j].reshape(3, -1).T
    grid = grid[(grid[:, : 2 if pot else 3] ** 2).sum(1) <= 1]
    xyz = grid * size * 0.5
    votes = np.zeros(len(xyz))
    for pose, mask, _ in views:
        x, y = project(xyz + center, pose, K).round().astype(int).T
        valid = (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
        votes[valid] += mask[y[valid], x[valid]]
    subset = xyz[votes >= len(views) * 0.55]
    if len(subset) < 100 or np.any(np.ptp(subset, axis=0) < 0.45 * size):
        raise ValueError("Insufficient consistent silhouette support")
    shape = ConvexHull(subset)
    faces = shape.simplices.copy()
    a, b, c = subset[faces].transpose(1, 0, 2)
    flips = (np.cross(b - a, c - a) * shape.equations[:, :3]).sum(1) < 0
    faces[flips] = faces[flips, ::-1]
    ids, inv = np.unique(faces, return_inverse=True)
    return scale_shape(subset[ids], size), inv.reshape(-1, 3)


def bake(out, name, v, faces, colors):
    # Allocate a small tile per triangle. Separate OBJ indices preserve shared vertices.
    side = int(np.ceil(np.sqrt(len(faces))))
    flat = np.zeros((side * side, 3), np.uint8)
    flat[: len(faces)] = np.clip(colors[faces].mean(axis=1), 0, 255).astype(np.uint8)
    atlas = np.repeat(np.repeat(flat.reshape(side, side, 3), 4, 0), 4, 1)
    if not cv2.imwrite(str(out / (name + ".png")), atlas[:, :, ::-1]):
        raise OSError("Texture write failed")
    with (out / (name + ".obj")).open("w") as file:
        np.savetxt(file, v, fmt="v %.8f %.8f %.8f")
        for i in range(len(faces)):
            for u, w in ((0.35, 0.35), (0.65, 0.35), (0.5, 0.65)):
                file.write(
                    f"vt {(i % side + u) / side:.8f} {1 - (i // side + w) / side:.8f}\n"
                )
        for i, face in enumerate(faces):
            file.write(
                "f "
                + " ".join(f"{k + 1}/{3 * i + j + 1}" for j, k in enumerate(face))
                + "\n"
            )


def export(out, name, obj, rec, observations, tr, K, raw=None):
    pot = name == "pot"
    r = obj["radius"]
    size = np.array([2 * r, 2 * r, obj["height"] if pot else 2.3 * r])
    center = np.array(obj["position"])
    if pot:
        center[2] += size[2] / 2
    views = []
    for item in observations[:12]:
        i = item["frame"]
        mask = (cv2.imread(str(rec / item["mask"]), 0) > 0).astype("uint8")
        views.append((tr["poses"][i], mask, cv2.imread(str(rec / f"{i}.jpg"))))
    if not views:
        raise ValueError("No usable views")
    if raw:
        with np.load(raw) as mesh:
            v = mesh["vertices"].astype(float)
            faces = mesh["faces"].astype(np.int32)
            colors = mesh["colors"].astype(float)
        if len(faces) < 4 or not np.isfinite(colors).all():
            raise ValueError("Invalid SAM mesh")
        if len(faces) > 6000:
            import sys
            from pathlib import Path

            extra = Path(__file__).resolve().parents[1] / ".samdeps"
            if extra.is_dir() and str(extra) not in sys.path:
                sys.path.append(str(extra))
            import fast_simplification

            reduced, faces = fast_simplification.simplify(v, faces, target_count=6000)
            colors = colors[cKDTree(v).query(reduced)[1]]
            v = reduced
        v, iou = align(v, size, center, views, K, pot)
        if np.percentile(colors, 95) < 2:
            colors = colors * 255
        source = "sam3d"
    else:
        v, faces = hull(size, center, views, K, pot)
        colors = np.tile([144, 62, 32] if pot else [184, 29, 29], (len(v), 1))
        source = "silhouette"
        iou = None
    # Prefer actual image color on visible surfaces, retain generated color behind.
    weights = np.zeros(len(v))
    for pose, mask, im in views:
        x, y = project(v + center, pose, K).round().astype(int).T
        angle = (v / size**2) @ (pose[:3, 3] - center)
        idx = np.where((x >= 0) & (x < 640) & (y >= 0) & (y < 480) & (angle > weights))[
            0
        ]
        idx = idx[mask[y[idx], x[idx]] > 0]
        colors[idx] = im[y[idx], x[idx], ::-1]
        weights[idx] = angle[idx]
    if pot:
        # Suppress black patches from the shaded interior in the generated colors.
        pixels = np.vstack([image[mask > 0, ::-1] for _, mask, image in views[:5]])
        clay = pixels[(pixels[:, 0] > 60) & (pixels[:, 0] > pixels[:, 1] * 1.2)]
        if len(clay) > 100:
            colors = 0.45 * colors + 0.55 * np.percentile(clay, 70, axis=0)
    bake(out, name, v, faces, colors)
    obj["visual"] = dict(source=source, faces=int(len(faces)), hull_iou=iou)
