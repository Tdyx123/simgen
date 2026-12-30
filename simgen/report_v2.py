"""Combine paired physics runs and one full-resolution asset evaluation."""

import argparse
import csv
import html
import json
import os
from pathlib import Path

import yaml


def render(root, example):
    with (root / "comparison.csv").open() as handle:
        rows = list(csv.DictReader(handle))

    def read(name):
        return json.loads((example / name).read_text())

    scene = yaml.safe_load((example / "scene.yaml").read_text())
    task = read("physics_metrics.json")
    visual = read("visual_metrics.json")
    assets = scene["fruits"] + [scene["pot"]]
    generated = sum(o.get("visual", {}).get("source") == "sam3d" for o in assets)
    rel = html.escape(os.path.relpath(example, root))
    out = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>SimGen · 多果实采摘验证</title>
    <style>body{max-width:1160px;margin:auto;padding:24px 4%;font:16px/1.65 system-ui;color:#162f2c;background:#fafbf8}
    header{font:600 14px monospace;letter-spacing:2px;color:#147665}h1{font-size:32px;margin:.3em 0}h2{margin:1.7em 0 .2em}
    video{width:100%;border-radius:10px;background:#183832}section{display:flex;gap:14px;flex-wrap:wrap}
    article{flex:1;min-width:145px;padding:15px;background:#e4f0e8;border-radius:10px}
    strong{display:block;font-size:28px}td,th{text-align:left;padding:.42em .8em;border-bottom:1px solid #d9dfdc}
    th{background:#e9efed}table{width:100%;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums}
    div{overflow:auto}aside{background:#fff0db;color:#794215;padding:1em;border-left:4px solid #b76e28}
    a{color:#146556}.fail{color:#ab3729;font-weight:bold}</style>
    <header>SIMGEN / MUJOCO · PIPER-X</header><h1>多果实采摘验证</h1><section>"""
    ]

    def stat(label, value):
        out.append(f"<article>{label}<strong>{value}</strong></article>")

    for mode, title in [("rigid", "刚性场景入杯"), ("flex", "柔性场景入杯")]:
        stat(
            title, f"{sum(r[mode + '_success'] == 'True' for r in rows)} / {len(rows)}"
        )
    stat("样例 SAM 3D 网格", f"{generated} / {len(assets)}")
    stat("样例目标轮廓 IoU", f"{visual['median_iou']:.3f}" if visual["views"] else "—")
    out.append(f"""</section><h2>演示 {html.escape(scene["episode"][-6:])}</h2>
    <p>从左到右为真实腕部视频、原版单果场景、新版多果柔性场景。三个画面使用相同的观测时间。</p>
    <video src="{rel}/versions.mp4" poster="{rel}/preview.jpg" controls muted preload="metadata"></video>
    <p><a href="{rel}/versions.mp4">打开对比视频</a> · <a href="{rel}/scene.yaml">查看场景参数</a> · <a href="comparison.csv">下载成对回放数据</a></p>""")

    def table(head, items):
        out.append(
            "<div><table><tr>" + "".join(f"<th>{x}</th>" for x in head) + "</tr>"
        )
        for row in items:
            out.append(
                "<tr>"
                + "".join(
                    '<td class="fail">未通过</td>'
                    if x == "未通过"
                    else "<td>" + html.escape(str(x)) + "</td>"
                    for x in row
                )
                + "</tr>"
            )
        out.append("</table></div>")

    def event(name, k):
        return round(task["fruits"][name][k], 2) if k in task["fruits"][name] else "—"

    table(
        [
            "实例",
            "关联帧数",
            "抓取 (s)",
            "脱离 (s)",
            "稳定入杯 (s)",
            "夹持期间仿真峰值 (N)",
        ],
        [
            [
                f["id"],
                len(f.get("views", [])),
                *[
                    event(f["id"], k)
                    for k in ["grasped", "detached", "success", "peak_force_n"]
                ],
            ]
            for f in scene["fruits"]
        ],
    )
    out.append(
        f"<p>轮廓 IoU 使用闭合前 {visual['views']} 个关联帧的中位数。物体分割、形状拟合和评估使用同一演示。</p>"
    )
    if not scene["calibration"]["calibrated"]:
        out.append(
            "<aside>相机安装位姿来自轨迹估计。花盆的投影位置和遮挡关系仍有误差，杯位使用先验。没有实测力曲线时采用位移脱离条件，表中仿真力值不能当作实测断裂力。</aside>"
        )
    out.append(
        "<h2>刚性与柔性对照</h2><p>每组采用同一轨迹、轻量分割和同一布局，切换枝叶与果梗关节。上方视频另用 SAM 3 与 DA3，因此识别出的候选数量可能不同。结果按原始录制时间统计，额外静置 0.5 秒的数据单列于 CSV。</p>"
    )
    table(
        [
            "轨迹",
            "候选数",
            "刚性入杯",
            "柔性入杯",
            "最大弯曲 (rad)",
            "柔性跟踪 RMSE (rad)",
        ],
        [
            [
                r["episode"][-6:],
                r["fruit_count"],
                *[
                    "通过" if r[m + "_success"] == "True" else "未通过"
                    for m in ("rigid", "flex")
                ],
                round(float(r["flex_bend_rad"]), 3),
                round(float(r["flex_rmse_rad"]), 5),
            ]
            for r in rows
        ],
    )
    out.append(
        "<p>场景初始化利用了原始抓取和释放位置。回放通过率不能用于推断真实成功率或新策略泛化能力。</p>"
    )
    for mode, title in (("rigid", "刚性"), ("flex", "柔性")):
        others = []
        for row in rows:
            folder = root / mode / row["episode"]
            target = yaml.safe_load((folder / "scene.yaml").read_text())["task"][
                "target"
            ]
            events = json.loads((folder / "physics_metrics.json").read_text())["fruits"]
            others.extend(v for k, v in events.items() if k != target)
        out.append(
            f"<p>{title}组共有 {len(others)} 颗非目标候选果实，其中 {sum('detached' in v for v in others)} 颗脱离。</p>"
        )
    variants = [
        json.loads(p.read_text())
        for p in (root / "variants").glob("*/physics_metrics.json")
    ]
    if variants:
        out.append(
            f"<h2>随机布局测试</h2><p>共 {len(variants)} 次变体回放，{sum('detached' in m['events_s'] for m in variants)} 次成功摘下，{sum(m['success'] for m in variants)} 次稳定入杯。这部分单独统计。</p>"
        )
    if (example / "sam3d/inputs.metrics.json").exists():
        metrics = read("sam3d/inputs.metrics.json")
        out.append("<h2>SAM 3D 推理资源</h2>")
        sec = sum(m["seconds"] for m in metrics.values())
        peak = max(m["peak_mib"] for m in metrics.values()) / 1024
        out.append(
            f"<p>分阶段累计 {sec:.1f} 秒，PyTorch 单卡峰值分配 {peak:.2f} GiB。统计包含模型加载和 CPU 网格提取，不含先前失败重试、分割、场景编译或回放。</p>"
        )
        table(
            ["阶段", "耗时 (s)", "峰值显存 (MiB)"],
            [
                [k, round(v["seconds"], 2), round(v["peak_mib"])]
                for k, v in metrics.items()
            ],
        )
    (root / "report.html").write_text("".join(out) + "</html>")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--example", required=True, type=Path)
    args = p.parse_args()
    render(args.root, args.example)
