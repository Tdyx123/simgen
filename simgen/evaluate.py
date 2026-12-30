"""Visual alignment diagnostic on observed pre-grasp frames and batch summary."""

import argparse
import html
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import yaml

from .environment import StrawberryEnv


def visual_metrics(root):
    rec = root / "reconstruction"
    observations = json.loads((rec / "observations.json").read_text())
    end = json.loads((root / "events.json").read_text())["close"]
    tr = np.load(root / "trajectory.npz")
    env = StrawberryEnv(root)
    result = []
    try:
        frames = sorted({o["frame"] for o in observations if o["label"] == "fruit"})
        for i in frames:
            if end is None or i >= end or i >= len(tr["video_actions"]):
                continue
            env.set_pose(tr["video_actions"][i])
            seg = env.render(segmentation=True)
            fid = (
                env.model.geom(env.target + "_visual").id
                if env.fruit.get("visual")
                else env.fid
            )
            pred = (seg[:, :, 0] == fid) & (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)
            scores = []
            for o in observations:
                if o["frame"] == i and o["label"] == "fruit":
                    if "views" in env.fruit and o["mask"] not in env.fruit["views"]:
                        continue
                    mask = cv2.imread(str(rec / o["mask"]), 0) > 0
                    scores.append(
                        float(np.sum(pred & mask) / max(np.sum(pred | mask), 1))
                    )
            if scores:
                result.append(dict(frame=i, iou=max(scores)))
    finally:
        env.close()
    metric = dict(
        views=len(result),
        median_iou=float(np.median([x["iou"] for x in result])) if result else None,
        frames=result,
    )
    (root / "visual_metrics.json").write_text(json.dumps(metric, indent=2))
    return metric


def report(root, visual=False):
    paths = (
        [root]
        if (root / "scene.xml").exists()
        else sorted(p.parent for p in root.glob("*/scene.xml"))
    )
    if not paths:
        raise ValueError("No scene bundles")
    rows = []
    for path in paths:
        scene = yaml.safe_load((path / "scene.yaml").read_text())
        metrics = path / "physics_metrics.json"
        if not metrics.exists():
            raise ValueError(f"Run physics replay first for {path}")
        m = json.loads(metrics.read_text())
        visual_result = visual_metrics(path) if visual else None
        rows.append(
            dict(
                episode=scene["episode"],
                rmse_rad=m["rmse_rad"],
                events_s=m["events_s"],
                success=m["success"],
                median_iou=visual_result["median_iou"] if visual else None,
                warnings=scene["warnings"],
            )
        )
    count = sum(r["success"] for r in rows)
    summary = dict(episodes=len(rows), successes=count, results=rows)
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    page = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SimGen 回放</title>
    <style>body{font:16px system-ui;margin:5%;color:#15312c}td,th{padding:10px;border-bottom:1px solid #ccc}
    table{border-collapse:collapse}th{text-align:left;background:#edf6ea}video{width:100%}</style>
    <h1>SimGen · 草莓采摘动力学回放</h1>""",
        f"<h2>{count} / {len(rows)} 条达到稳定入杯条件</h2>",
        "<p>场景拟合使用原轨迹的抓取与释放位置。这里统计仿真回放结果，真实演示尚无成功标注。时间单位为秒。IoU 使用闭合前与目标果实关联的掩码，旧场景使用每帧最匹配的掩码。</p>",
        "<table><tr><th>轨迹</th><th>关节 RMSE (rad)</th><th>抓住</th><th>脱离</th><th>稳定入杯</th><th>草莓 IoU 中位数</th><th>提示</th></tr>",
    ]
    for r in rows:
        values = [r["episode"], round(r["rmse_rad"], 5)]
        values.extend(
            round(r["events_s"][k], 2) if k in r["events_s"] else "—"
            for k in ["grasped", "detached", "success"]
        )
        values += [
            round(r["median_iou"], 3) if r["median_iou"] is not None else "—",
            " ".join(r["warnings"]),
        ]
        page.append(
            "<tr>"
            + "".join("<td>" + html.escape(str(v)) + "</td>" for v in values)
            + "</tr>"
        )
    page.append("</table>")
    if (root / "versions.mp4").exists():
        page.append(
            '<p>同一腕部视角从左到右为真实视频、原版刚性场景和新版柔性场景。</p><video controls src="versions.mp4"></video>'
        )
    video = (
        "comparison.mp4"
        if (root / "comparison.mp4").exists()
        else "physics_comparison.mp4"
    )
    if (root / video).exists():
        page.append(
            f'<p>从左到右依次为真实视频、仿真腕部相机、仿真外部相机。</p><video controls src="{video}"></video>'
        )
    (root / "report.html").write_text("".join(page) + "</html>")
    print(count, len(rows), root / "report.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--visual", action="store_true")
    args = p.parse_args()
    report(args.scene, args.visual)
