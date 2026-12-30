"""Prepare masked object crops and build reusable, metric visual meshes."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .vision import project


def candidates(label, obj, obs, rec, tr, cal, close):
    K = np.asarray(cal["K"])
    position = np.array(obj["position"])
    if label == "pot":
        position[2] += obj["height"] / 2
    views = []
    for o in obs:
        i = o["frame"]
        if o["label"] != label or (close is not None and i >= close):
            continue
        if label == "fruit" and o["mask"] not in obj.get("views", []):
            continue
        mask = cv2.imread(str(rec / o["mask"]), 0)
        x, y, w, h = cv2.boundingRect(mask)
        if min(w, h) < 12 or min(x, y, 640 - x - w, 480 - y - h) < 2:
            continue
        pose = tr["poses"][i]
        dist = np.linalg.norm(project(position, pose, K) - o["center"])
        if label == "pot" and (dist > 0.65 * max(w, h) or o["center"][1] > 400):
            continue
        im = cv2.imread(str(rec / f"{i}.jpg"))
        sharp = np.std(
            cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F)[mask > 0]
        )
        score = (
            min(w, h)
            * np.sqrt(mask.sum() / 255 / w / h)
            * (1 + min(sharp, 40) / 80)
            / (1 + dist / o["radius"])
        )
        views.append((score, o))
    return [o for _, o in sorted(views, key=lambda v: -v[0])]


def prepare(scene, rec, obs, tr, close):
    cache = rec.parent / "sam3d"
    cache.mkdir(exist_ok=True)
    selected = {}
    for name, obj in [(f["id"], f) for f in scene["fruits"]] + [("pot", scene["pot"])]:
        label = "pot" if name == "pot" else "fruit"
        views = candidates(label, obj, obs, rec, tr, scene["calibration"], close)
        if not views:
            scene["warnings"].append(f"No complete mask for {name}; using primitive.")
            continue
        o = views[0]
        im = cv2.imread(str(rec / f"{o['frame']}.jpg"))
        alpha = cv2.imread(str(rec / o["mask"]), 0)
        rgba = np.dstack((im, alpha))
        tag = name + "_" + hashlib.sha256(rgba.tobytes()).hexdigest()[:12]
        path = cache / f"{tag}.png"
        cv2.imwrite(str(path), rgba)
        selected[name] = dict(
            name=name,
            rgba=str(path.resolve()),
            output=str(path.with_suffix(".npz").resolve()),
            mask=o["mask"],
            frame=o["frame"],
        )
    return selected


def infer(selected, rec, root, device):
    cache = rec.parent / "sam3d"
    jobs = [item for item in selected.values() if not Path(item["output"]).is_file()]
    if not jobs:
        return
    manifest = cache / "inputs.json"
    manifest.write_text(json.dumps(jobs, indent=2))
    idx = device.split(":")[-1] if ":" in device else "0"
    with (cache / "inference.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("sam3d_worker.py")),
                str(root),
                str(manifest),
                idx,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def complete(scene, rec, obs, tr, close, root, device):
    from .mesh import export

    selected = prepare(scene, rec, obs, tr, close)
    if root:
        try:
            infer(selected, rec, root, device)
        except (OSError, subprocess.CalledProcessError) as exc:
            scene["warnings"].append(
                f"SAM 3D worker failed ({exc}); see sam3d/inference.log"
            )
    out = rec.parent / "assets"
    out.mkdir(exist_ok=True)
    for name, obj in [(f["id"], f) for f in scene["fruits"]] + [("pot", scene["pot"])]:
        if name not in selected:
            continue
        raw = Path(selected[name]["output"])
        label = "pot" if name == "pot" else "fruit"
        views = candidates(label, obj, obs, rec, tr, scene["calibration"], close)
        sources = [raw, None] if root and raw.is_file() else [None]
        for source in sources:
            try:
                export(
                    out,
                    name,
                    obj,
                    rec,
                    views,
                    tr,
                    np.array(scene["calibration"]["K"]),
                    source,
                )
                break
            except (
                ImportError,
                ValueError,
                RuntimeError,
                OSError,
                KeyError,
                IndexError,
            ) as exc:
                scene["warnings"].append(f"Rejected {name} mesh ({source}): {exc}")
    return selected
