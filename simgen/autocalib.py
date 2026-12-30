"""Targetless wrist calibration with leave-one-episode-out validation."""

import argparse
import csv
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .calib_solve import Bundle, Episode, prior, unpack
from .calib_tracks import extract
from .calib_views import manifest, sample


def camera(x, passed=False):
    f = float(x[7])
    return dict(
        source="targetless",
        calibrated=passed,
        offset=float(x[6]),
        hand_eye=unpack(x).tolist(),
        K=[[f, 0, 320], [0, f, 240], [0, 0, 1]],
        D=[float(x[8]), float(x[9]), 0.0, 0.0, 0.0],
    )


def measure(b, x):
    err, z = b.error(x, True)
    distances = np.linalg.norm(err[:, 2], axis=-1)
    invalid = (z.min(1) < 0.035) | (z.max(1) > 5)
    distances[invalid] = 800
    return distances, err[:, 2], invalid


def fold(job):
    eps, k, args = job
    x, diag = Bundle(eps[:k] + eps[k + 1 :]).solve(args)
    e = eps[k]
    b = Bundle([e], 10000)
    old, _, _ = measure(b, prior())
    d, _, bad = measure(b, x)
    row = dict(
        episode=e.name,
        tracks=len(d),
        invalid=int(bad.sum()),
        prior_px=float(np.median(old)),
        median_px=float(np.median(d)),
        p90_px=float(np.percentile(d, 90)),
        offset_ms=x[6] * 1000,
        focal=x[7],
        converged=diag["converged"],
        bounds_hit=diag["bounds_hit"],
    )
    return x, row, d, old


def validation_video(root, eps, solutions, dataset):
    w = cv2.VideoWriter(
        str(root / "validation.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (640, 480)
    )
    if not w.isOpened():
        raise RuntimeError("Video encoder unavailable")
    try:
        for e, x in zip(eps, solutions):
            b = Bundle([e], 10000)
            d, v, bad = measure(b, x)
            _, _, frames = sample(dataset / e.name)
            for i in np.unique(b.indices[:, 2]):
                im = frames[i]
                use = b.indices[:, 2] == i
                for p, delta, skip in zip(b.obs[use, 2], v[use], bad[use]):
                    if skip:
                        continue
                    cv2.circle(im, tuple(np.int32(p)), 3, (40, 240, 55), -1)
                    cv2.drawMarker(
                        im,
                        tuple(np.int32(p + delta)),
                        (0, 140, 255),
                        cv2.MARKER_CROSS,
                        10,
                        2,
                    )
                cv2.rectangle(im, (0, 0), (640, 33), (24, 27, 33), -1)
                cv2.putText(
                    im,
                    f"{e.name[-6:]}   {e.ids[i]}    observed / + predicted    median {np.median(d[use]):.2f} px",
                    (10, 22),
                    0,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                w.write(im)
    finally:
        w.release()


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in args.dataset.glob("episode_*") if p.is_dir())
    if len(paths) < 3:
        raise ValueError("Need at least three independent episodes")
    cache = root / "measurements.json"
    if args.reuse:
        if not cache.exists():
            raise ValueError("Missing measurement manifest")
        prior_run = json.loads(cache.read_text())
        if prior_run["episodes"] != manifest(args, paths)["episodes"]:
            raise ValueError("Episodes changed since measurement extraction")
        for key, value in prior_run["models"].items():
            if getattr(args, key) and getattr(args, key) != value:
                raise ValueError("Model mismatch")
            setattr(args, key, value)
    if not args.reuse:
        if any(root.glob("episode_*.npz")):
            raise ValueError("Use a fresh output directory or --reuse")
        if args.da3 or args.geo or args.sam:
            from .calib_views import prepare

            prepare(args, paths)
        else:
            for ep in paths:
                _, ids, _ = sample(ep)
                np.savez(root / (ep.name + ".npz"), ids=ids, sel=[], poses=[], focal=[])
            cache.write_text(json.dumps(manifest(args, paths), indent=2))
    for ep in paths:
        if args.sam and not (root / (ep.name + "_masks.npz")).exists():
            raise ValueError(f"Missing SAM masks for {ep}")
        extract(ep, root)
    eps = [Episode(ep, root) for ep in paths]
    if any(len(e.tracks) < 10 for e in eps):
        raise ValueError("Insufficient static tracks in a validation episode")
    bundle = Bundle(eps)
    x, diag = bundle.solve(args)
    print("Full estimate", x, diag, flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(fold, [(eps, i, args) for i in range(len(eps))]))
    solutions, rows, dist, old = zip(*results)
    for v, row in zip(solutions, rows):
        row["change_mm"] = float(np.linalg.norm(v[3:6] - x[3:6]) * 1000)
        row["change_deg"] = float(
            np.rad2deg(
                Rotation.from_matrix(
                    unpack(v)[:3, :3].T @ unpack(x)[:3, :3]
                ).magnitude()
            )
        )
        (root / (row["episode"] + "_excluded.yaml")).write_text(
            yaml.safe_dump(camera(v))
        )
    with (root / "reprojection_errors.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    d = np.concatenate(dist)
    diag.update(
        median_px=float(np.median(d)),
        p90_px=float(np.percentile(d, 90)),
        prior_median_px=float(np.median(np.concatenate(old))),
        tracks=len(d),
        max_change_mm=max(r["change_mm"] for r in rows),
        max_change_deg=max(r["change_deg"] for r in rows),
        jaw_pairs=len(bundle.jaws),
        jaw_median_px=float(np.median(np.linalg.norm(bundle.jaw(x), axis=-1)))
        if len(bundle.jaws)
        else None,
    )
    passed = bool(
        diag["rank"] == diag["parameters"]
        and diag["condition"] < 1e4
        and diag["converged"]
        and not diag["bounds_hit"]
        and diag["max_change_mm"] < 5
        and diag["max_change_deg"] < 1
        and diag["median_px"] < 2
        and diag["p90_px"] < 5
        and diag["median_px"] < diag["prior_median_px"]
        and all(r["converged"] and not r["bounds_hit"] for r in rows)
    )
    diag["passed"] = passed
    cal = camera(x, passed)
    cal["robot_mask"] = False
    (root / "camera.yaml").write_text(yaml.safe_dump(cal))
    if args.sam:
        from .calib_jaws import evaluate

        jaw = evaluate(args)
        cal["robot_mask"] = bool(
            passed and jaw["valid"] >= 3 and jaw["excluded"] >= 0.85
        )
        diag["jaw_iou"] = jaw["excluded"]
        (root / "camera.yaml").write_text(yaml.safe_dump(cal))
    (root / "intrinsics.yaml").write_text(
        yaml.safe_dump({k: cal[k] for k in ("K", "D")})
    )
    for name, obj in [
        ("observability", diag),
        ("hand_eye", cal["hand_eye"]),
        (
            "time_offsets",
            dict(
                shared_seconds=cal["offset"],
                excluded_ms={r["episode"]: r["offset_ms"] for r in rows},
            ),
        ),
    ]:
        (root / (name + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False))
    print(diag, flush=True)
    validation_video(root, eps, solutions, args.dataset)
    report(root, rows, diag, x)


def report(root, rows, d, x):
    page = f"""<!doctype html><meta charset="utf-8"><title>腕部相机自标定</title>
    <style>body{{font:16px system-ui;max-width:990px;margin:40px auto;color:#183944}}td,th{{padding:8px 14px;text-align:right;border-bottom:1px solid #ddd}}video{{width:640px}}</style>
    <h1>腕部相机 · 逐轨迹留出验证</h1>
    <p>内部一致性检查{"通过" if d["passed"] else "未通过，参数只供实验使用"}。无实测外参，无法确定绝对定位误差。</p>
    <p>共 {d["tracks"]} 组观测。旧参数中位误差 {d["prior_median_px"]:.2f} px，留出预测中位误差 {d["median_px"]:.2f} px，P90 为 {d["p90_px"]:.2f} px。</p>
    <p>全量焦距 {x[7]:.1f} px，机器人时间减视频时间 {x[6] * 1000:.1f} ms。主点固定，方形像素。外参以标称安装几何为弱先验。</p>
    <p>每次留出一条完整轨迹，用其余轨迹估计相机。每组六帧用五帧重建静态点，预测第三帧。无效深度计 800 px。重叠窗口中的点可能重复。</p>
    <table><tr><th>留出轨迹<th>点组<th>无效<th>原值 px<th>中位 px<th>P90 px<th>平移变化 mm<th>旋转变化 °</tr>"""
    for r in rows:
        page += (
            f"<tr><td>{r['episode'][-6:]}<td>{r['tracks']}<td>{r['invalid']}"
            + "".join(
                f"<td>{r[k]:.2f}"
                for k in ["prior_px", "median_px", "p90_px", "change_mm", "change_deg"]
            )
            + "</tr>"
        )
    page += '</table><p>变化相对全量解。绿色为跟踪观测，橙色十字为预测。无效点未绘制。</p><video controls src="validation.mp4"></video><p><a href="observability.json">诊断数据</a> · <a href="reprojection_errors.csv">逐条结果</a></p>'
    if (root / "jaw_iou.json").exists():
        jaw = json.loads((root / "jaw_iou.json").read_text())
        if jaw["valid"]:
            page += f"<p>夹爪首帧轮廓 IoU 中位数，旧参数 {jaw['old']:.3f}，留出解 {jaw['excluded']:.3f}，全量解 {jaw['new']:.3f}。参考轮廓来自 SAM 3 框提示，夹爪几何为近似模型。低于 0.85 时关闭仿真遮罩。</p>"
    (root / "report.html").write_text(page)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sam")
    p.add_argument("--da3")
    p.add_argument("--geo", help="GeoCalib local pinhole checkpoint")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--gripper", action=argparse.BooleanOptionalAction, default=True)
    for name in ("estimate-intrinsics", "estimate-time-offset", "reuse"):
        p.add_argument("--" + name, action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(2)
    run(args)


if __name__ == "__main__":
    main()
