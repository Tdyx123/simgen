"""Build a portable scene with a frozen camera and versioned physical models."""

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .compiler import compile_scene
from .data import ASSETS, calibration, events, load_episode
from .layout import reconstruct_layout
from .physical_views import cup_frames
from .vision import observe, keyframes, sparse_cloud, write_cloud


def configuration(args, ep):
    models = yaml.safe_load((args.model_config or ASSETS / "models.yaml").read_text())
    if models["version"] != 1:
        raise ValueError("Unsupported model version")
    sizes = [models[k]["radius"] for k in ("pot", "cup", "fruit")]
    sizes.extend(
        [
            models["pot"]["height"],
            models["cup"]["height"],
            models["fruit"]["mass"],
            models["robot"]["tcp"],
        ]
    )
    if not np.isfinite(sizes).all() or min(sizes) <= 0:
        raise ValueError("Invalid model dimensions")
    path = args.calibration or ASSETS / "camera.yaml"
    if args.holdout:
        if not json.loads((args.holdout / "observability.json").read_text())["passed"]:
            raise ValueError("Calibration validation failed")
        path = args.holdout / (ep.name + "_excluded.yaml")
    raw = yaml.safe_load(path.read_text())
    if not {"K", "hand_eye", "D"} <= raw.keys():
        raise ValueError("Incomplete camera calibration")
    cal = calibration(path)
    if args.holdout:
        cal.update(excluded=ep.name, robot_mask=False)
    elif not cal["calibrated"]:
        raise ValueError("Unvalidated camera calibration")
    cal.update(models["robot"])
    for k in ("pot", "cup", "fruit"):
        for field in ("radius", "height"):
            if field in models[k]:
                cal[k + "_" + field] = models[k][field]
    return models, cal


def fingerprint(ep, cal, models, ids, args):
    h = hashlib.sha256()
    for name in ("states.jsonl", "camera.jsonl", "meta.json", "video.mp4"):
        with (ep / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
    files = []
    if args.sam:
        root = Path(args.sam)
        files = [
            (str(p), p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        ]
    h.update(
        json.dumps(
            [
                ep.name,
                cal,
                models,
                ids,
                getattr(args, "frames", 48),
                args.sam,
                files,
                args.da3,
            ],
            sort_keys=True,
        ).encode()
    )
    for name in ("vision", "data", "physical_views", "build"):
        h.update(Path(__file__).with_name(name + ".py").read_bytes())
    return h.hexdigest()


def run(ep, out, args, segment):
    models, cal = configuration(args, ep)
    tr = load_episode(ep, cal)
    ev = events(tr)
    rec = out / "reconstruction"
    primary = keyframes(tr, ev, args.frames)
    ids = sorted(set(primary + cup_frames(tr, ev)))
    token = fingerprint(ep, cal, models, ids, args)
    manifest = rec / "fingerprint"
    if args.reuse:
        if not manifest.exists() or manifest.read_text() != token:
            raise ValueError("Observation cache mismatch")
        obs = json.loads((rec / "observations.json").read_text())
    else:
        manifest.unlink(missing_ok=True)
        obs = observe(
            ep / "video.mp4", rec, ids, cal, segment, cup_only=set(ids) - set(primary)
        )
        (rec / "keyframes.json").write_text(json.dumps(ids))
        manifest.write_text(token)
    end = ev["close"] if ev["close"] is not None else len(tr["tcp"])
    cloud = sparse_cloud(rec, ids, tr["poses"], np.array(cal["K"]), end)
    write_cloud(rec / "pointcloud.ply", cloud)
    dense = {}
    if args.da3 and sum(i < end for i in ids) >= 3:
        from .dense import reconstruct

        dense = reconstruct(
            rec, ids, tr, cal, ev, args.da3, args.device, include_cup=True
        )
    fit = {}
    try:
        scene = reconstruct_layout(
            tr,
            cal,
            ev,
            obs,
            ep.name,
            models,
            cloud,
            dense,
            rec,
            ids,
            fit,
            ep / "video.mp4",
        )
    finally:
        (out / "reconstruction.json").write_text(
            json.dumps(fit, indent=2, allow_nan=False)
        )
    if args.gripper:
        gripper = yaml.safe_load(args.gripper.read_text())
        if any(cal[k] != v for k, v in gripper["camera"].items()) or not (
            gripper.get("all_folds_converged")
            and gripper.get("heldout_iou", 0) >= 0.85
            and gripper.get("valid", 0) >= 3
            and gripper.get("boundary_px", np.inf) <= 4
        ):
            raise ValueError("Unvalidated or incompatible gripper")
        scene["gripper"] = gripper
    if args.contact:
        contact = yaml.safe_load(args.contact.read_text())
        if not contact.get("validated"):
            raise ValueError("Unvalidated contact model")
        scene["contact"] = contact
    if args.rigid:
        scene.pop("flex")
    if args.fracture:
        from .fracture import read_model

        scene["task"]["fracture"] = read_model(args.fracture)
    compile_scene(scene, out)
    np.savez_compressed(out / "trajectory.npz", **tr)
    (out / "events.json").write_text(json.dumps(ev))
    (out / "calibration.yaml").write_text(yaml.safe_dump(cal))
    return scene


def main(batch=False):
    from .pipeline import main as pipeline

    pipeline(build=True, batch=batch)


if __name__ == "__main__":
    main()
