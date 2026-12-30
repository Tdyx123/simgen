"""Sample wrist observations independently of the simulated scene."""

import cv2
import numpy as np

from .data import calibration, events, load_episode
from .vision import Sam


def cup_frames(tr, ev):
    n = len(tr["video_t"])
    j = ev["release"]
    if j is None:
        return np.linspace(0, n - 1, 48, dtype=int).tolist()
    return sorted(
        set(np.arange(max(0, j - 150), min(n, j + 121), 6).tolist() + [n - 1])
    )


def jaw_frames(g):
    return sorted(
        set(
            [0] + [int(np.argmin(abs(g - w))) for w in np.linspace(g.min(), g.max(), 5)]
        )
    )


def jaw_mask(sam, im, width):
    u = int(345 - 2200 * width)
    boxes = [[[max(0, u - 180), 280, u, 479], [640 - u, 280, min(639, 820 - u), 479]]]
    mask = np.zeros(im.shape[:2], np.uint8)
    with sam.torch.inference_mode():
        inp = sam.processor(
            images=im[:, :, ::-1].copy(), input_boxes=boxes, return_tensors="pt"
        ).to(sam.device)
        pred = sam.processor.post_process_instance_segmentation(
            sam.model(**inp), threshold=0.25, target_sizes=[mask.shape]
        )[0]
        for m in pred["masks"]:
            if m[:220].sum() < 100:
                mask |= m.cpu().numpy().astype("uint8")
    return mask


def sample(ep, cal, out, sam, extra=False):
    tr = load_episode(ep, cal)
    ev = events(tr)
    g = tr["video_actions"][:, 6]
    jaws = jaw_frames(g)
    cups = cup_frames(tr, ev) if extra else []
    fruits = (
        list(range(max(0, (ev["close"] or 0) - 24), ev["release"] or len(g), 30))
        if extra
        else []
    )
    out.mkdir(exist_ok=True, parents=True)
    cap = cv2.VideoCapture(str(ep / "video.mp4"))
    try:
        for i in range(max(jaws + cups + fruits) + 1):
            if not cap.grab():
                raise ValueError(ep)
            if i not in jaws + cups + fruits:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise ValueError(i)
            if i in jaws:
                mask = jaw_mask(sam, im, g[i])
                cv2.imwrite(str(out / f"{i}_jaw.png"), mask * 255)
                cv2.imwrite(str(out / f"{i}_raw.jpg"), im)
            if i in cups or i in fruits:
                im = cv2.undistort(
                    im, np.array(cal["K"], float), np.array(cal["D"], float)
                )
                cv2.imwrite(str(out / f"{i}.jpg"), im)
                labels = [
                    k for k, ids in [("cup", cups), ("fruit", fruits)] if i in ids
                ]
                for j, (label, m) in enumerate(sam(im, labels)):
                    cv2.imwrite(str(out / f"{i}_{label}_{j}.png"), m * 255)
    finally:
        cap.release()
    print(ep.name, flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    for k in ["dataset", "calibration", "output", "sam"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    sam = Sam(a.sam, a.device)
    for ep in sorted(a.dataset.glob("episode_*")):
        sample(
            ep,
            calibration(a.calibration / (ep.name + "_excluded.yaml")),
            a.output / ep.name,
            sam,
            True,
        )
