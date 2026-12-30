"""Build short static point tracks and fingertip edge observations."""

import cv2
import numpy as np

from .calib_views import sample
from .vision import colors


def static_mask(im, mask, width):
    excluded = mask.copy()
    for _, m in colors(im):
        excluded |= m
    # PIPER-X wrist image, both jaw envelopes at all apertures.
    u = int(np.clip(365 - 2250 * width, 165, 320))
    cv2.fillPoly(
        excluded,
        [
            np.int32([[0, 270], [u, 270], [u + 45, 480], [0, 480]]),
            np.int32([[640, 270], [640 - u, 270], [595 - u, 480], [640, 480]]),
        ],
        1,
    )
    return 1 - cv2.dilate(excluded, np.ones((9, 9), np.uint8))


def tracks(images, masks, widths):
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    valid = [static_mask(im, m, w) for im, m, w in zip(images, masks, widths)]
    out = []
    for start in range(0, len(gray) - 5, 3):
        p = cv2.goodFeaturesToTrack(
            gray[start], 160, 0.003, 10, mask=valid[start], blockSize=5
        )
        if p is None:
            continue
        history = [p[:, 0]]
        for i in range(start + 1, min(start + 10, len(gray))):
            a, b = gray[i - 1 : i + 1]
            q, s, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None)
            back, t, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None)
            x, y = np.rint(q[:, 0]).astype(int).T
            ok = (s & t).ravel().astype(bool) & (
                np.linalg.norm((back - p)[:, 0], axis=1) < 0.75
            )
            ok &= (
                (x > 6)
                & (x < 633)
                & (y > 6)
                & (y < 473)
                & (valid[i][y.clip(0, 479), x.clip(0, 639)] > 0)
            )
            history = [v[ok] for v in history] + [q[ok, 0]]
            p = q[ok]
            if not len(p):
                break
            if len(history) in (6, 10):
                sel = np.linspace(0, len(history) - 1, 6, dtype=int)
                uv = np.stack(history, axis=1)[:, sel]
                for row in uv[np.linalg.norm(uv[:, 0] - uv[:, -1], axis=1) > 9][:25]:
                    out.append(np.c_[sel + start, row])
    return np.array(out).reshape(-1, 6, 3)


def jaw_edges(im, width):
    # Visible inner edge near the distal corner of each finger.
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    result = []
    y, x = np.mgrid[-12:23, -28:14]
    template = np.float32((y >= 0) & (x <= y * 0.1) & (x >= -18 - y * 1.5))
    u = int(335 - 2200 * width)
    if not 110 < u < 300:
        return []
    for side in [gray, gray[:, ::-1]]:
        roi = side[258:323, u - 57 : u + 43]
        score = cv2.matchTemplate(
            255 - roi.astype(np.float32), template, cv2.TM_CCOEFF_NORMED
        )
        _, best, _, (a, b) = cv2.minMaxLoc(score)
        if best < 0.73:
            return []
        result.append([u - 29 + a, 270 + b])
    result[1][0] = 639 - result[1][0]
    if (
        abs(result[0][1] - result[1][1]) > 10
        or abs(sum(p[0] for p in result) - 640) > 24
    ):
        return []
    return result


def extract(ep, root):
    tr, ids, frames = sample(ep)
    raw = np.load(root / (ep.name + ".npz"))
    if not np.array_equal(ids, raw["ids"]):
        raise ValueError("Keyframe mismatch")
    path = root / (ep.name + "_masks.npz")
    masks = (
        np.load(path)["masks"]
        if path.exists()
        else np.zeros(frames.shape[:3], np.uint8)
    )
    if masks.shape != frames.shape[:3]:
        raise ValueError("Mask shape mismatch")
    widths = tr["video_actions"][ids, 6]
    data = tracks(frames, masks, widths)
    jaws = []
    for i, im in enumerate(frames):
        pair = jaw_edges(im, widths[i])
        if pair:
            jaws.append([i, *np.ravel(pair)])
    print(ep.name, len(data), "tracks", len(jaws), "jaw pairs", flush=True)
    np.savez(
        root / (ep.name + "_tracks.npz"),
        tracks=data,
        jaws=np.array(jaws).reshape(-1, 5),
    )
