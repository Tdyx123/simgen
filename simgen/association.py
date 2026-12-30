"""Static multi-view fruit tracks, with optional pre-associated instances."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist


def associate(scene, observations, poses, end, limit=5):
    """Triangulate pairs, score distinct-view consensus and claim each mask once."""
    detections = [
        o
        for o in observations
        if o["label"] == "fruit" and o["frame"] < end and o["radius"] >= 5
    ]
    fruits = scene["fruits"]
    if not detections:
        return
    model = scene.get("models", {}).get("fruit", {})
    r = model.get("radius", scene["calibration"]["fruit_radius"])
    K = np.asarray(scene["calibration"]["K"])
    frames = np.array([o["frame"] for o in detections])
    cams = np.array(poses)[frames]
    centers = cams[:, :3, 3]
    uv = np.asarray([o["center"] for o in detections])
    radii = np.array([o["radius"] for o in detections])
    dirs = np.einsum(
        "nij,nj->ni", cams[:, :3, :3], np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    available = np.ones(len(uv), bool)

    def errors(point):
        local = np.einsum("nji,nj->ni", cams[:, :3, :3], point - centers)
        z = local[:, 2]
        projected = (local @ K.T)[:, :2] / np.maximum(z[:, None], 0.01)
        return projected - uv, z

    def consensus(point, target=False):
        diff, z = errors(point)
        distance = np.linalg.norm(diff, axis=1)
        scale = z * radii / K[0, 0]
        threshold = np.maximum(10, radii * (0.85 if target else 0.53))
        # Reject partial speckles and merged fruit/container masks at metric scale.
        good = (
            available & (distance < threshold) & (scale > 0.5 * r) & (scale < 1.5 * r)
        )
        idx = np.where(good)[0]
        ranked = idx[np.argsort(distance[idx] / threshold[idx])]
        return ranked[np.unique(frames[ranked], return_index=True)[1]]

    def claim(obj, idx):
        obj["views"] = [detections[j]["mask"] for j in idx]
        available[idx] = False
        for j in idx:
            duplicate = (frames == frames[j]) & (
                np.linalg.norm(uv - uv[j], axis=1) < 0.65 * radii[j]
            )
            available[duplicate] = False

    for obj in fruits:
        claim(obj, consensus(np.array(obj["position"]), True))
    pot = scene["pot"]
    base = np.array(pot["position"])
    while len(fruits) < limit:
        remaining = np.where(available)[0]
        if len(np.unique(frames[remaining])) < 3:
            break
        a, b = np.triu_indices(len(remaining), 1)
        a, b = remaining[a], remaining[b]
        cross = np.cross(dirs[a], dirs[b])
        denom = np.sum(cross**2, axis=1)
        delta = centers[b] - centers[a]
        valid = (denom > 0.0025) & (np.linalg.norm(delta, axis=1) > 0.02)
        valid &= abs((cross * delta).sum(axis=1)) < 0.012 * np.sqrt(denom)
        a, b, cross, delta, denom = [v[valid] for v in (a, b, cross, delta, denom)]

        def depth(d):
            return (np.cross(delta, d) * cross).sum(axis=1) / denom

        points = (
            centers[a]
            + centers[b]
            + dirs[a] * depth(dirs[b])[:, None]
            + dirs[b] * depth(dirs[a])[:, None]
        ) / 2
        best = None
        visited = set()
        for point in points:
            cell = tuple(np.round(point / 0.004))
            if cell in visited:
                continue
            visited.add(cell)
            if (
                np.linalg.norm(point[:2] - base[:2]) > 0.21
                or not 0.03 < point[2] - base[2] < 0.36
            ):
                continue
            idx = consensus(point)
            if len(idx) < 3 or pdist(centers[idx]).max() < 0.025:
                continue
            err, z = errors(point)
            score = (len(idx), -np.median(np.linalg.norm(err[idx], axis=1)))
            if best is None or score > best[0]:
                best = score, point, idx
        if best is None:
            break
        _, point, idx = best
        point = least_squares(
            lambda p: errors(p)[0][idx].ravel(), point, loss="soft_l1", f_scale=4
        ).x
        err, z = errors(point)
        # Discard ghosts intersecting the pot, another fruit, or the cup.
        radial = np.linalg.norm(point[:2] - base[:2])
        if (
            radial > 0.21
            or not 0.03 < point[2] - base[2] < 0.36
            or np.any(z[idx] <= 0)
            or not 0.6 * r < np.median(z[idx] * radii[idx] / K[0, 0]) < 1.4 * r
            or any(
                np.linalg.norm(point - f["position"]) < 1.2 * (r + f["radius"])
                for f in fruits
            )
            or np.linalg.norm(point[:2] - scene["cup"]["position"][:2])
            < r + scene["cup"]["radius"]
            or np.median(np.linalg.norm(err[idx], axis=1)) > 9
        ):
            available[idx] = False
            continue
        obj = dict(
            id=f"fruit_{len(fruits) + 1:02d}",
            position=point.tolist(),
            radius=r,
            mass=model.get("mass", 0.02),
            friction=model.get("friction", [1.3, 0.004, 0.0008]),
            median_px=float(np.median(np.linalg.norm(err[idx], axis=1))),
        )
        claim(obj, idx)
        fruits.append(obj)
