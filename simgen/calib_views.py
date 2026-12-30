"""Independent image measurements for wrist calibration."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .data import calibration, events, fk, load_episode


def sample(ep):
    tr = load_episode(ep, calibration())
    end = events(tr)["close"]
    if end is None or end <= 10:
        raise ValueError(f"No pre-contact interval in {ep}")
    q = tr["video_actions"]
    G = fk(q[: end - 10, :6])
    ids = [0]
    for i, g in enumerate(G):
        last = G[ids[-1]]
        if np.linalg.norm(g[:3, 3] - last[:3, 3]) > 0.009 or np.trace(
            g[:3, :3].T @ last[:3, :3]
        ) < 1 + 2 * np.cos(0.04):
            ids.append(i)
    if len(ids) < 8:
        raise ValueError(f"Too little motion in {ep}")
    ids = np.array(ids)[np.linspace(0, len(ids) - 1, min(42, len(ids)), dtype=int)]
    cap = cv2.VideoCapture(str(ep / "video.mp4"))
    frames = []
    for i in range(ids[-1] + 1):
        if not cap.grab():
            raise ValueError(f"Missing frame {ep}/{i}")
        if i in ids:
            frames.append(cap.retrieve()[1])
    cap.release()
    if np.shape(frames)[1:] != (480, 640, 3):
        raise ValueError("Expected 640x480")
    return tr, ids, np.array(frames)


def signature(ep):
    return {
        name: [(ep / name).stat().st_size, (ep / name).stat().st_mtime_ns]
        for name in ("states.jsonl", "camera.jsonl", "video.mp4", "meta.json")
    }


def manifest(args, eps):
    return dict(
        episodes={ep.name: signature(ep) for ep in eps},
        models={k: getattr(args, k) for k in ("sam", "geo", "da3")},
    )


def prepare(args, eps):
    # Cache only image measurements. Never feed FK or prior camera poses to DA3.
    import torch

    from .vision import Sam

    da = None
    if args.da3:
        from depth_anything_3.api import DepthAnything3

        da = DepthAnything3.from_pretrained(args.da3).to(args.device).eval()
    geo = None
    if args.geo:
        sys.path.insert(0, str(Path(".models/code/GeoCalib-main").resolve()))
        from geocalib import GeoCalib

        geo = GeoCalib(weights=args.geo).to(args.device)
    for ep in eps:
        tr, ids, frames = sample(ep)
        sel = np.linspace(0, len(ids) - 1, min(10, len(ids)), dtype=int)
        focal = []
        if geo:
            for im in frames[sel[::3]]:
                res = geo.calibrate(
                    torch.tensor(im[:, :, ::-1].copy(), device=args.device)
                    .permute(2, 0, 1)
                    .float()
                    / 255
                )
                focal.append(float(res["camera"].f.mean()))
        poses = []
        if da:
            pred = da.inference(
                image=[im[:, :, ::-1].copy() for im in frames[sel]], process_res=336
            )
            poses = np.tile(np.eye(4), (len(sel), 1, 1))
            poses[:, :3] = pred.extrinsics[:, :3]
            poses = np.linalg.inv(poses)
        np.savez(
            args.output / (ep.name + ".npz"), ids=ids, sel=sel, focal=focal, poses=poses
        )
        print(ep.name, focal, flush=True)
    del da, geo
    torch.cuda.empty_cache()
    if args.sam:
        sam = Sam(args.sam, args.device)
        for ep in eps:
            tr, ids, frames = sample(ep)
            masks = []
            for im in frames:
                mask = np.zeros(im.shape[:2], np.uint8)
                for label, m in sam(im, labels=("leaves", "fruit")):
                    mask |= m
                masks.append(mask)
            np.savez_compressed(args.output / (ep.name + "_masks.npz"), masks=masks)
            print("SAM", ep.name, flush=True)

    (args.output / "measurements.json").write_text(
        json.dumps(manifest(args, eps), indent=2)
    )
