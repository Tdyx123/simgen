"""Estimate instance poses without modifying the equipment or object models."""

from collections import Counter

import cv2
import numpy as np
from scipy.optimize import minimize

from .association import associate
from .cup_fit import arcs, circle, solve, scan_video
from .vision import fit_object, project


def evidence(source, confidence="low", **extra):
    return dict(source=source, confidence=confidence, **extra)


def plant_base(cloud, dense, cal, models, fit, approach=None):
    """Use the canopy centre and nominal leaf elevation as a weak support estimate."""
    leaves = dense.get("leaves", np.empty((0, 3)))
    if len(leaves) < 12:
        red, green, blue = cloud[:, 3:].T
        leaves = cloud[(green > 1.1 * red) & (green > 1.4 * blue), :3]
    table = models["table"]
    leaves = leaves[
        np.all(abs(leaves[:, :2] - table["center"]) < table["half_size"][:2], axis=1)
    ]
    if len(leaves) < 12:
        raise ValueError("Insufficient triangulated foliage for plant location")
    # Multiple pots can be visible. Select foliage within one branch reach
    # of the interaction, but infer its centre exclusively from measured points.
    if approach is not None:
        near = leaves[np.linalg.norm(leaves[:, :2] - approach[:2], axis=1) <= 0.21]
        if len(near) >= 12:
            leaves = near
    center = np.median(leaves, axis=0)
    inliers = leaves[
        np.linalg.norm(leaves - center, axis=1) < 2 * models["pot"]["radius"]
    ]
    if len(inliers) < 12:
        raise ValueError("No coherent plant cluster")
    center = np.median(inliers, axis=0)
    if cal["table_z"] is not None:
        center[2] = cal["table_z"]
        fit["table"] = evidence("device", "verified")
    else:
        center[2] -= models["pot"]["height"] + models["plant"]["leaf_height"]
        fit["table"] = evidence("canopy_height", points=len(inliers))
    fit["table"]["z"] = float(center[2])
    fit["pot"] = evidence("canopy_center", points=len(inliers))
    return center


def container_base(obs, poses, end, cal, models, fit):
    """Intersect pot-centroid rays when leaves lack usable texture."""
    masks = {}
    for item in obs:
        if item["label"] == "pot" and item["frame"] < end:
            i = item["frame"]
            if i not in masks or item["radius"] > masks[i]["radius"]:
                masks[i] = item
    if len(masks) < 3:
        raise ValueError("Insufficient foliage and pot views")
    P = poses[list(masks)]
    K = np.asarray(cal["K"])
    uv = np.array([v["center"] for v in masks.values()])
    rays = np.einsum(
        "nij,nj->ni", P[:, :3, :3], np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    )
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    projectors = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    system = projectors.sum(0)
    if np.linalg.cond(system) > 1e4:
        raise ValueError("Degenerate pot views")
    seed = np.linalg.solve(system, np.einsum("nij,nj->i", projectors, P[:, :3, 3]))
    r = models["pot"]["radius"]
    center, stats = fit_object(obs, poses, K, "pot", seed, r, end, r)
    if stats["source"] != "multiview" or stats["views"] < 3 or stats["median_px"] > 12:
        raise ValueError("Unverified pot location")
    fit["pot"] = dict(stats, confidence="low")
    if cal["table_z"] is None:
        center[2] -= models["pot"]["height"] / 2
        fit["table"] = evidence("pot_center", z=float(center[2]))
    else:
        center[2] = cal["table_z"]
        fit["table"] = evidence("device", "verified", z=float(center[2]))
    return center


def rim_position(rec, ids, obs, tr, cal, z, model, cloud, stats, supplement=None):
    K = np.asarray(cal["K"])
    views = []
    for i in ids:
        masks = [
            cv2.imread(str(rec / o["mask"]), 0)
            for o in obs
            if o["label"] == "cup" and o["frame"] == i
        ]
        folder = (
            rec
            if supplement is None or not (supplement / f"{i}.jpg").exists()
            else supplement
        )
        views.extend((i, a) for a in arcs(cv2.imread(str(folder / f"{i}.jpg")), masks))

    def estimate(samples, points=None, diag=None):
        return solve(
            samples,
            tr["poses"],
            K,
            z,
            model["radius"],
            model["height"],
            points,
            diag,
            fixed=True,
        )

    result = estimate(views, cloud, stats)
    if result is None:
        return None
    p, info = result
    stats.update(info)
    frames = sorted(set(i for i, _ in views))
    held, shifts = [], []
    for fold in range(3):
        test = set(frames[fold::3])
        trial = estimate([(i, a) for i, a in views if i not in test])
        if trial is None:
            continue
        q = trial[0]
        shifts.append(float(np.linalg.norm(q[:2] - p[:2])))
        for i in test:
            proj = project(circle(q), tr["poses"][i], K)
            held.append(
                min(
                    np.median(np.linalg.norm(a[:, None] - proj, axis=2).min(1))
                    for j, a in views
                    if i == j
                )
            )
    if not held:
        stats["fallback"] = "missing independent rim views"
        return None
    stats.update(
        heldout_px=float(np.median(held)), subset_shift_m=float(np.median(shifts))
    )
    if stats["heldout_px"] > 5 or stats["subset_shift_m"] > 0.01:
        stats["fallback"] = "inconsistent rim"
        return None
    stats.update(source="rim", confidence="verified")
    return p[:3]


def constrain(scene):
    """Minimize normalized horizontal displacement subject to physical clearances."""
    pot, cup = scene["pot"], scene["cup"]
    objects = [pot, cup, *scene["fruits"]]
    keys = ["pot", "cup", *(o["id"] for o in scene["fruits"])]
    fit = scene["fit"]
    initial = np.array([o["position"][:2] for o in objects], float)
    limits = np.array(
        [
            0.008 if fit[k]["confidence"] == "verified" else bound
            for k, bound in zip(
                keys, [pot["radius"], cup["radius"], *([0.012] * len(scene["fruits"]))]
            )
        ]
    )
    top = scene["table_z"] + pot["height"]
    table = scene["models"]["table"]
    x, y = table["center"]
    dx, dy, _ = table["half_size"]

    def gaps(delta):
        xy = initial + delta.reshape(-1, 2) * limits[:, None]
        dist = np.linalg.norm(xy[:, None] - xy, axis=2)
        g = [dist[0, 1] - pot["radius"] - cup["radius"] - 0.012]
        g.extend(1 - np.linalg.norm(delta.reshape(-1, 2), axis=1))
        for i, obj in enumerate(objects):
            r = obj["radius"]
            g.extend([dx - r - abs(xy[i, 0] - x), dy - 0.01 - r - abs(xy[i, 1] - y)])
            if i < 2:
                continue
            g.extend([0.21 - dist[0, i], dist[1, i] - cup["radius"] - r])
            if obj["position"][2] < top + 1.2 * r:
                g.append(dist[0, i] - pot["radius"] - r - 0.001)
            for j in range(2, i):
                dz = obj["position"][2] - objects[j]["position"][2]
                g.append(np.hypot(dist[i, j], dz) - 1.2 * (r + objects[j]["radius"]))
        return np.asarray(g)

    solution = minimize(
        lambda v: v @ v,
        np.zeros(initial.size),
        method="SLSQP",
        constraints={"type": "ineq", "fun": gaps},
        options={"ftol": 1e-10},
    )
    if not solution.success or np.min(gaps(solution.x)) < -1e-6:
        raise ValueError("No collision-free layout inside observation bounds")
    for obj, key, d in zip(objects, keys, solution.x.reshape(-1, 2) * limits[:, None]):
        fit[key]["adjustment_m"] = float(np.linalg.norm(d))
        obj["position"][:2] = (np.array(obj["position"][:2]) + d).tolist()
        fit[key]["position"] = obj["position"]


def reconstruct_layout(
    tr, cal, ev, obs, episode, models, cloud, dense, rec, ids, fit, video=None
):
    close, release = ev["close"], ev["release"]
    end = len(tr["tcp"]) if close is None else close
    try:
        base = plant_base(
            cloud,
            dense,
            cal,
            models,
            fit,
            tr["tcp"][close] if close is not None else None,
        )
    except ValueError:
        base = container_base(obs, tr["poses"], end, cal, models, fit)
    z = float(base[2])
    pot = models["pot"]
    # Silhouette centroids refer to the container body, not the support plane.
    center, stats = fit_object(
        obs,
        tr["poses"],
        cal["K"],
        "pot",
        base + [0, 0, pot["height"] / 2],
        pot["radius"],
        end,
        pot["radius"],
    )
    if (
        fit["pot"]["source"] == "canopy_center"
        and stats["source"] == "multiview"
        and stats["views"] >= 3
    ):
        base[:2] = center[:2]
        fit["pot"] = dict(stats, confidence="low")
    cup_model = models["cup"]
    fit["cup"] = cup_stats = {}
    cup = rim_position(
        rec, ids, obs, tr, cal, z, cup_model, dense.get("cup"), cup_stats
    )
    if cup is None and video is not None:
        supplement = rec.parent / "rim_scan"
        frames = scan_video(video, rec, ids, cal, len(tr["tcp"]), supplement)
        fit["cup"] = cup_stats = {"initial_attempt": cup_stats}
        cup = rim_position(
            rec,
            frames,
            obs,
            tr,
            cal,
            z,
            cup_model,
            dense.get("cup"),
            cup_stats,
            supplement,
        )
    if cup is None:
        if close is None or release is None or release <= close:
            raise ValueError("No verified cup rim or transport and release")
        cup = tr["tcp"][release].copy()
        if (
            np.linalg.norm(cup[:2] - tr["tcp"][close, :2])
            < cup_model["radius"] + pot["radius"]
            or cup[2] < z + cup_model["height"]
        ):
            raise ValueError("No reliable transport to a cup")
        cup[2] = z
        fit["cup"] = evidence("transport_release", rim_attempt=cup_stats)
    plant = models["plant"]
    counts = Counter(
        o["frame"] for o in obs if o["label"] == "leaves" and o["frame"] < end
    )
    scene = dict(
        episode=episode,
        units="m",
        models=models,
        calibration=cal,
        table_z=z,
        pot=dict(pot, position=base.tolist()),
        cup=dict(cup_model, position=cup.tolist()),
        leaf_count=int(
            np.clip(max(counts.values(), default=plant["leaf_count"]), 6, 22)
        ),
        leaf_height=plant["leaf_height"],
        flex=plant["flex"],
        fruits=[],
        task=dict(models["task"], target="fruit_01", destination="cup"),
        initial_action=tr["actions"][0].tolist(),
        fit=fit,
        warnings=[],
    )
    associate(scene, obs, tr["poses"], end)
    fruits = scene["fruits"]
    if close is not None:
        tcp = tr["tcp"][close]
        fruits.sort(key=lambda f: np.linalg.norm(tcp - f["position"]))
        # Never add an extra target solely to make the recorded grasp work.
        if not fruits and np.linalg.norm(tcp[:2] - base[:2]) <= 0.21:
            if not 0.03 < tcp[2] - z < 0.36:
                raise ValueError("Closure outside plant height")
            fruits.insert(0, dict(models["fruit"], position=tcp.tolist()))
    if not fruits:
        raise ValueError("No triangulated fruit or valid closure")
    for j, obj in enumerate(fruits, 1):
        obj["id"] = key = f"fruit_{j:02d}"
        fit[key] = (
            evidence(
                "multiview",
                "verified",
                views=len(obj["views"]),
                median_px=obj["median_px"],
            )
            if obj.get("views")
            else evidence("closure", views=0)
        )
    constrain(scene)
    fit["fruit"] = fit["fruit_01"]
    scene["warnings"] = [
        f"Low confidence: {k} ({v['source']})"
        for k, v in fit.items()
        if k != "fruit" and v["confidence"] == "low"
    ]
    return scene
