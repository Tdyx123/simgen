"""Diagnostic only. Compare SAM jaw silhouettes to projected MuJoCo boxes."""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from .data import calibration, load_episode
from .vision import Sam


def render(cal, width):
    mask = np.zeros((480, 640), np.uint8)
    T = np.linalg.inv(cal["hand_eye"])
    for side in (-1, 1):
        for y, z, h in [(0.014, 0.009, 0.031), (0.012, 0.059, 0.021)]:
            corners = np.array(list(itertools.product([0, 0.01], [-y, y], [-h, h])))
            corners[:, 0] = side * (width / 2 + corners[:, 0])
            corners[:, 2] += cal["tcp"] - z
            p = corners @ T[:3, :3].T + T[:3, 3]
            if np.any(p[:, 2] <= 0):
                continue
            uv = cv2.projectPoints(
                p,
                np.zeros(3),
                np.zeros(3),
                np.array(cal["K"], float),
                np.array(cal["D"]),
            )[0]
            cv2.fillConvexPoly(mask, cv2.convexHull(np.int32(uv)), 1)
    return mask


def evaluate(args):
    cal = (
        calibration(args.output / "camera.yaml")
        if (args.output / "camera.yaml").exists()
        else None
    )
    sam = None
    rows = []
    for ep in sorted(args.dataset.glob("episode_*")):
        file = args.output / (ep.name + "_jaw_box.png")
        if not file.exists():
            if sam is None:
                sam = Sam(args.sam, args.device)
            cap = cv2.VideoCapture(str(ep / "video.mp4"))
            ok, im = cap.read()
            cap.release()
            if not ok:
                raise ValueError(ep)
            mask = np.zeros((480, 640), np.uint8)
            width = load_episode(ep, calibration())["video_actions"][0, 6]
            u = int(345 - 2200 * width)
            boxes = [
                [[max(0, u - 180), 280, u, 479], [640 - u, 280, min(639, 820 - u), 479]]
            ]
            with sam.torch.inference_mode():
                inputs = sam.processor(
                    images=im[:, :, ::-1].copy(), input_boxes=boxes, return_tensors="pt"
                ).to(sam.device)
                result = sam.processor.post_process_instance_segmentation(
                    sam.model(**inputs), threshold=0.25, target_sizes=[(480, 640)]
                )[0]
                for m in result["masks"]:
                    if m[:220].sum() < 100:
                        mask |= m.cpu().numpy().astype("uint8")
            cv2.imwrite(str(file), mask * 255)
        if not cal:
            continue
        m = cv2.imread(str(file), 0) > 0
        valid = m[:, :320].sum() > 500 and m[:, 320:].sum() > 500
        row = dict(episode=ep.name, valid=bool(valid))
        excluded = calibration(args.output / (ep.name + "_excluded.yaml"))
        for label, c in [("old", calibration()), ("new", cal), ("excluded", excluded)]:
            p = render(c, load_episode(ep, c)["video_actions"][0, 6])
            row[label] = float((p & m).sum() / max(1, (p | m).sum())) if valid else None
        rows.append(row)
    if rows:
        res = dict(frames=rows, valid=sum(r["valid"] for r in rows))
        for label in ["old", "new", "excluded"]:
            values = [r[label] for r in rows if r["valid"]]
            res[label] = float(np.median(values)) if values else None
        (args.output / "jaw_iou.json").write_text(json.dumps(res, indent=2))
        print(res)
        return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sam", required=True)
    p.add_argument("--device", default="cuda:0")
    evaluate(p.parse_args())
