"""Compare two wrist renders against the exact same pre-grasp observations."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import yaml

from .environment import StrawberryEnv


def maps(cal):
    # MuJoCo renders an ideal pinhole image. Sample it at raw sensor pixels.
    K = np.array(cal["K"], float)
    grid = np.indices((480, 640), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    return cv2.undistortPoints(
        grid.reshape(-1, 1, 2), K, np.array(cal["D"], float), P=K
    ).reshape(grid.shape)


def predictions(path, ids):
    env = StrawberryEnv(path)
    try:
        tr = np.load(path / "trajectory.npz")
        geom = (
            env.model.geom(env.target + "_visual").id
            if env.fruit.get("visual")
            else env.fid
        )
        lookup = maps(env.scene["calibration"])
        out = {}
        for i in ids:
            env.set_pose(tr["video_actions"][i])
            seg = env.render(segmentation=True)
            m = (seg[:, :, 0] == geom) & (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)
            out[i] = cv2.remap(m.astype(np.uint8), lookup, None, cv2.INTER_NEAREST)
        return out
    finally:
        env.close()


def compare(base, new):
    s, t = [yaml.safe_load((p / "scene.yaml").read_text()) for p in (base, new)]
    if s["episode"] != t["episode"] or not (base / "video.mp4").samefile(
        new / "video.mp4"
    ):
        raise ValueError("Need two reconstructions of the same recording")
    target = next(f for f in s["fruits"] if f["id"] == s["task"]["target"])
    end = min(json.loads((p / "events.json").read_text())["close"] for p in (base, new))
    ids = {
        int(v.split("_")[0]): v for v in target["views"] if int(v.split("_")[0]) < end
    }
    if not ids:
        raise ValueError("No reference views")
    pred = [predictions(p, ids) for p in (base, new)]
    ref = maps(s["calibration"])
    panels = []
    rows = []
    take = set(
        np.array(sorted(ids))[np.linspace(0, len(ids) - 1, min(4, len(ids)), dtype=int)]
    )
    for i, file in sorted(ids.items()):
        m = cv2.imread(str(base / "reconstruction" / file), 0)
        mask = cv2.remap(m, ref, None, cv2.INTER_NEAREST) > 0
        row = dict(frame=i)
        pair = []
        for label, p in zip(["old", "new"], pred):
            row[label] = float((mask & p[i]).sum() / max(1, (mask | p[i]).sum()))
            if i in take:
                im = cv2.imread(str(base / "reconstruction" / f"{i}.jpg"))
                im = cv2.remap(im, ref, None, cv2.INTER_LINEAR)
                for v, color in [(mask, (90, 245, 90)), (p[i], (0, 152, 255))]:
                    contours = cv2.findContours(
                        v.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )[0]
                    cv2.drawContours(im, contours, -1, color, 2)
                cv2.rectangle(im, (0, 0), (640, 35), (40, 35, 29), -1)
                cv2.putText(
                    im,
                    f"{label.upper()}     frame {i}      IoU {row[label]:.3f}",
                    (15, 24),
                    0,
                    0.62,
                    (246, 246, 246),
                    1,
                    cv2.LINE_AA,
                )
                pair.append(im)
        rows.append(row)
        if pair:
            panels.append(np.hstack(pair))
    result = dict(
        frames=rows,
        **{k: float(np.median([r[k] for r in rows])) for k in ["old", "new"]},
    )
    (new / "paired.json").write_text(json.dumps(result, indent=2))
    cv2.imwrite(str(new / "paired.jpg"), np.vstack(panels))
    print(len(rows), result["old"], result["new"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--scene", type=Path, required=True)
    a = p.parse_args()
    compare(a.baseline, a.scene)
