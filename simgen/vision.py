"""Keyframe masks, calibrated multi-view observations and sparse reconstruction."""

import json

import cv2
import numpy as np
from scipy.optimize import least_squares

LABELS = {
    "fruit": "red strawberry fruit",
    "pot": "flower pot",
    "cup": "white cup",
    "leaves": "strawberry leaves",
}


def keyframes(tr, ev, limit):
    poses = tr["poses"]
    keep = [0]
    for i, p in enumerate(poses):
        last = poses[keep[-1]]
        if np.linalg.norm(last[:3, 3] - p[:3, 3]) > 0.02 or np.trace(
            last[:3, :3].T @ p[:3, :3]
        ) < 1 + 2 * np.cos(np.deg2rad(5)):
            keep.append(i)
    critical = {0, len(poses) - 1}
    for j in ev.values():
        if j is not None:
            critical.update(max(0, j - k) for k in (0, 30, 90))
    if len(keep) > limit - len(critical):
        keep = np.array(keep)[
            np.linspace(0, len(keep) - 1, max(0, limit - len(critical)), dtype=int)
        ].tolist()
    return sorted(set(keep) | critical)


class Sam:
    def __init__(self, model, device):
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.processor = Sam3Processor.from_pretrained(model)
        self.model = Sam3Model.from_pretrained(model).to(device).eval()
        self.device = device
        self.torch = torch

    def __call__(self, frame, labels=None):
        from PIL import Image

        image = Image.fromarray(frame[:, :, ::-1])
        with self.torch.inference_mode():
            for name, prompt in LABELS.items():
                if labels is not None and name not in labels:
                    continue
                inputs = self.processor(
                    images=image, text=prompt, return_tensors="pt"
                ).to(self.device)
                pred = self.model(**inputs)
                result = self.processor.post_process_instance_segmentation(
                    pred, threshold=0.35, target_sizes=[image.size[::-1]]
                )[0]
                for mask in result["masks"]:
                    yield name, mask.cpu().numpy().astype("uint8")


def colors(frame):
    h, s, v = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    red = ((h < 10) | (h > 170)) & (s > 145) & (v > 80)
    clay = ((h < 15) | (h > 173)) & (s > 70) & (s <= 145) & (v > 55)
    green = (h > 28) & (h < 94) & (s > 40) & (v > 35)
    for name, mask in [("fruit", red), ("leaves", green), ("pot", clay)]:
        mask = cv2.morphologyEx(
            mask.astype("uint8"), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
        )
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) < 90:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if name == "pot" and (
                w < 60 or h < 40 or cv2.contourArea(c) < 0.45 * w * h
            ):
                continue
            if name == "fruit" and (
                cv2.contourArea(c) < 0.45 * w * h
                or not 0.45 < w / h < 1.8
                or w > 190
                or y + h >= 478
            ):
                continue
            yield name, cv2.drawContours(np.zeros_like(mask), [c], -1, 1, -1)


def open_video(video):
    # Bound decoder parallelism when processing multiple episodes on large hosts.
    return (
        cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        if hasattr(cv2, "CAP_PROP_N_THREADS")
        else cv2.VideoCapture(str(video))
    )


def observe(video, out, ids, cal, segment, robot_mask=None, cup_only=()):
    out.mkdir(parents=True, exist_ok=True)
    cap = open_video(video)
    if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) <= max(ids):
        raise ValueError("Video is unreadable or shorter than camera log")
    observations = []
    for i in range(max(ids) + 1):
        if not cap.grab():
            raise ValueError(f"Missing frame {i}")
        if i not in ids:
            continue
        ok, im = cap.retrieve()
        if not ok or im.shape[:2] != (480, 640):
            raise ValueError("Expected 640x480 RGB camera")
        im = cv2.undistort(im, np.array(cal["K"], float), np.array(cal["D"], float))
        cv2.imwrite(str(out / f"{i}.jpg"), im)
        robot = robot_mask(i) if robot_mask else np.zeros(im.shape[:2], bool)
        cv2.imwrite(str(out / f"{i}_robot.png"), robot.astype(np.uint8) * 255)
        masks = (
            segment(im, labels=["cup"])
            if i in cup_only and isinstance(segment, Sam)
            else segment(im)
        )
        for j, (label, mask) in enumerate(masks):
            mask[robot] = 0
            y, x = np.where(mask)
            if len(y) < 80:
                continue
            file = f"{i}_{label}_{j}.png"
            cv2.imwrite(str(out / file), mask * 255)
            observations.append(
                dict(
                    frame=i,
                    label=label,
                    center=[float(x.mean()), float(y.mean())],
                    radius=float(np.sqrt(len(y) / np.pi)),
                    mask=file,
                )
            )
    cap.release()
    (out / "observations.json").write_text(json.dumps(observations, indent=2))
    return observations


def project(points, pose, K):
    p = (np.asarray(points) - pose[:3, 3]) @ pose[:3, :3]
    return (p @ np.asarray(K).T)[..., :2] / np.maximum(p[..., 2:], 1e-5)


def fit_object(obs, poses, K, label, seed, radius, end, bound):
    """Associate one instance per view with a metric prior and robust reprojection."""
    K = np.asarray(K)
    views = {}
    for item in obs:
        if item["label"] != label or item["frame"] >= end:
            continue
        i = item["frame"]
        dist = np.linalg.norm(project(seed, poses[i], K) - item["center"])
        if dist < max(90, item["radius"] * 2) and (
            i not in views or dist < views[i][0]
        ):
            views[i] = dist, item
    if len(views) < 2:
        return seed, dict(source="prior", views=len(views))
    P = poses[list(views)]
    uv = np.array([v["center"] for _, v in views.values()])

    def error(x):
        p = np.einsum("nji,nj->ni", P[:, :3, :3], x - P[:, :3, 3])
        pred = (p @ K.T)[:, :2] / np.maximum(p[:, 2:], 0.01)
        return (pred - uv).ravel()

    result = least_squares(
        lambda x: np.r_[error(x) / 12.0, (x - seed) / bound * 3],
        seed,
        bounds=(seed - bound, seed + bound),
        loss="soft_l1",
    )
    err = np.linalg.norm(error(result.x).reshape(-1, 2), axis=1)
    baseline = np.linalg.norm(np.ptp(P[:, :3, 3], axis=0))
    good = np.median(err) < max(20, radius * 600) and baseline > 0.02
    return (result.x if good else seed), dict(
        source="multiview" if good else "prior",
        views=len(views),
        median_px=float(np.median(err)),
        baseline_m=float(baseline),
    )


def sparse_cloud(out, ids, poses, K, end):
    """Triangulate matching static image features in base coordinates."""
    detector = cv2.SIFT_create(nfeatures=1000)
    matcher = cv2.BFMatcher()
    clouds = []
    prev = None
    for i in ids:
        if i >= end:
            break
        im = cv2.imread(str(out / f"{i}.jpg"))
        mask = cv2.imread(str(out / f"{i}_robot.png"), 0)
        kp, desc = detector.detectAndCompute(im, 255 - mask)
        if desc is None or len(desc) < 2:
            continue
        xy = np.float32([k.pt for k in kp])
        proj = K @ np.linalg.inv(poses[i])[:3]
        if prev is not None:
            j, old, features, mat = prev
            if np.linalg.norm(poses[i, :3, 3] - poses[j, :3, 3]) < 0.015:
                continue
            pairs = [
                a
                for a, b in matcher.knnMatch(features, desc, k=2)
                if a.distance < 0.75 * b.distance
            ]
            if pairs:
                u = old[[m.queryIdx for m in pairs]]
                v = xy[[m.trainIdx for m in pairs]]
                h = cv2.triangulatePoints(mat, proj, u.T, v.T).T
                pts = h[:, :3] / np.where(abs(h[:, 3:]) > 1e-8, h[:, 3:], 1e-8)
                valid = np.linalg.norm(pts, axis=1) < 1.5
                for k, pix in [(i, v), (j, u)]:
                    valid &= np.linalg.norm(project(pts, poses[k], K) - pix, axis=1) < 3
                colors = im[v[:, 1].astype(int), v[:, 0].astype(int), ::-1]
                clouds.append(np.c_[pts[valid], colors[valid]])
        prev = i, xy, desc, proj
    return np.vstack(clouds) if clouds else np.empty((0, 6))


def write_cloud(path, cloud):
    header = f"""ply
format ascii 1.0
element vertex {len(cloud)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header"""
    np.savetxt(path, cloud, header=header, comments="", fmt="%.6f %.6f %.6f %d %d %d")
