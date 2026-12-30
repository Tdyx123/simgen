"""Optional known-pose DA3 reconstruction. All returned clouds use metres."""

import json
import warnings

import cv2
import numpy as np

from .vision import write_cloud


def reconstruct(rec, ids, tr, cal, ev, model_name, device, include_cup=False):
    import torch
    from evo.core.geometry import GeometryException

    torch.set_num_threads(min(2, torch.get_num_threads()))
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(model_name).to(device).eval()
    poses = tr["poses"]
    ids = [i for i in ids if ev["close"] is None or i < ev["close"]]
    if len(ids) < 3:
        raise ValueError("DA3 requires at least three pre-contact views")
    masks = json.loads((rec / "observations.json").read_text())
    points = {"dense": [], "fruit": [], "pot": [], "leaves": [], "cup": []}
    groups = [ids[start : start + 8] for start in range(0, len(ids) - 2, 6)]
    if include_cup:
        late = sorted(
            {o["frame"] for o in masks if o["label"] == "cup" and o["frame"] not in ids}
        )
        groups.extend(late[start : start + 8] for start in range(0, len(late) - 2, 6))
    for group in groups:
        late_view = group[0] not in ids
        if np.linalg.norm(np.ptp(poses[group, :3, 3], axis=0)) < 0.015:
            continue
        try:
            pred = model.inference(
                image=[str(rec / f"{i}.jpg") for i in group],
                extrinsics=np.linalg.inv(poses[group]).astype("float32"),
                intrinsics=np.repeat(np.float32(cal["K"])[None], len(group), axis=0),
                align_to_input_ext_scale=True,
                process_res=336,
            )
        except GeometryException as exc:
            warnings.warn(
                f"Skipping unobservable DA3 group {group}: {exc}", RuntimeWarning
            )
            continue
        for j, i in enumerate(group):
            depth = cv2.resize(pred.depth[j], (640, 480))
            conf = cv2.resize(pred.conf[j], (640, 480))
            ok = (depth > 0.045) & (depth < 1.1) & (conf >= np.percentile(conf, 45))
            ok &= cv2.imread(str(rec / f"{i}_robot.png"), 0) == 0
            np.savez_compressed(rec / f"{i}_depth.npz", depth=depth, valid=ok)
            bgr = cv2.imread(str(rec / f"{i}.jpg"))
            y, x = np.nonzero(ok)
            rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(cal["K"]).T
            xyz = rays * depth[y, x, None] @ poses[i, :3, :3].T + poses[i, :3, 3]
            cloud = np.c_[xyz, bgr[y, x, ::-1]]
            if not late_view:
                points["dense"].append(cloud[::5])
            for obj in masks:
                if obj["frame"] == i and (not late_view or obj["label"] == "cup"):
                    mask = cv2.imread(str(rec / obj["mask"]), 0)
                    points[obj["label"]].append(cloud[mask[y, x] > 0])
    result = {}
    for label, blocks in points.items():
        if not blocks:
            continue
        cloud = np.vstack(blocks)
        cell = 0.002 if label == "fruit" else 0.005
        _, idx, n = np.unique(
            np.floor(cloud[:, :3] / cell), axis=0, return_index=True, return_counts=True
        )
        cloud = cloud[idx[n >= 2]]
        write_cloud(rec / f"{label}.ply", cloud)
        result[label] = cloud[:, :3]
    if not len(result.get("dense", [])):
        warnings.warn(
            "No valid DA3 geometry. Using sparse observations.", RuntimeWarning
        )
    return result


def refine(scene, clouds):
    """Fit local visible surfaces. Keep displacement small for uncertain depth."""
    from scipy.optimize import least_squares

    fruit = scene["fruits"][0]
    for label, obj in [("fruit", fruit), ("pot", scene["pot"]), ("cup", scene["cup"])]:
        p = clouds.get(label, np.empty((0, 3)))
        center = np.array(obj["position"])
        r = obj["radius"]
        if label == "fruit":
            scale = np.array([1, 1, 1 / 1.15])
            max_shift = 0.003
        else:
            p = p[(p[:, 2] > center[2]) & (p[:, 2] < center[2] + obj["height"])]
            scale = np.array([1, 1, 0])
            max_shift = 0.008
        distance = np.linalg.norm((p - center) * scale, axis=1)
        p = p[abs(distance - r) < r * 0.35]
        stats = scene["fit"][label]
        stats["surface_points"] = len(p)
        if len(p) < 50:
            continue

        def residual(x):
            surface = np.linalg.norm((p - x) * scale, axis=1) - r
            return np.r_[surface, (x - center) * np.sqrt(len(p)) * 0.45]

        estimate = least_squares(
            residual,
            center,
            bounds=(center - max_shift, center + max_shift),
            loss="soft_l1",
            f_scale=0.003,
        ).x
        stats["refinement_m"] = float(np.linalg.norm(estimate - center))
        obj["position"] = estimate.tolist()
    pot = scene["pot"]
    origin = np.array(pot["position"]) + [0, 0, pot["height"]]
    clearance = pot["radius"] + fruit["radius"] + 0.006
    if np.linalg.norm(origin[:2] - fruit["position"][:2]) < clearance:
        pot["position"][1] = fruit["position"][1] - clearance
    # Sector medians keep stem endpoints local to the plant in randomized scenes.
    leaves = clouds.get("leaves", np.empty((0, 3))) - origin
    r = np.linalg.norm(leaves[:, :2], axis=1)
    theta = np.arctan2(leaves[:, 1], leaves[:, 0])
    usable = (r > 0.025) & (r < 0.15) & (leaves[:, 2] > 0.015) & (leaves[:, 2] < 0.16)
    offsets = []
    for angle in np.linspace(-np.pi, np.pi, 12, endpoint=False):
        sector = leaves[usable & (np.cos(theta - angle) > np.cos(np.pi / 12))]
        if len(sector) > 25:
            offsets.append(np.median(sector, axis=0).tolist())
    if len(offsets) >= 5:
        scene["leaf_offsets"] = offsets
        scene["leaf_count"] = len(offsets)
