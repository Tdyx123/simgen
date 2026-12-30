"""Render the held-out diagnostics without requiring an external plotting library."""

import argparse
import csv
import json
import os
from html import escape
from pathlib import Path

import cv2
import numpy as np
import yaml

from .calib_jaws import render
from .gripper_fit import score, render as render_profile


def chart(path, x, series, xlabel, ylabel):
    im = np.full((350, 720, 3), 255, np.uint8)
    x = np.asarray(x)
    ymax = max(1, max(float(np.max(y)) for y in series.values()))

    def label(txt, pt, color=(65, 65, 65)):
        cv2.putText(im, txt, pt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    label(ylabel, (12, 22))
    label(xlabel, (350, 340))
    for i in range(6):
        y = 300 - i * 50
        cv2.line(im, (60, y), (690, y), (225, 225, 225))
        label(f"{ymax * i / 5:.1f}", (4, y + 4))
        label(f"{x.min() + np.ptp(x) * i / 5:.2f}", (45 + i * 126, 321))
    for j, (name, v) in enumerate(series.items()):
        color = [(30, 140, 90), (180, 85, 55), (40, 110, 225)][j]
        label(name, (215 + 165 * j, 22), color)
        pts = np.c_[
            60 + 630 * (x - x.min()) / max(0.001, np.ptp(x)),
            300 - 250 * np.array(v) / ymax,
        ]
        cv2.polylines(im, [pts.astype("i")], False, color, 2, cv2.LINE_AA)
    cv2.imwrite(str(path), im)


def check_landmarks(root, rows):
    by_frame = {(r["episode"], r["frame"]): r for r in rows}
    cache = {}
    errors = []
    with (root / "landmarks.csv").open() as f:
        for pt in csv.DictReader(f):
            key = pt["episode"], int(pt["frame"])
            if key not in cache:
                g = yaml.safe_load(
                    (root / "gripper" / (key[0] + "_excluded.yaml")).read_text()
                )
                m = render_profile(
                    g["profile_mm"], g["camera"], by_frame[key]["width_m"]
                )
                edge = cv2.morphologyEx(
                    m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
                )
                cache[key] = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5)
            errors.append(cache[key][int(pt["y"]), int(pt["x"])])
    return len(cache), len(errors), np.percentile(errors, [50, 90])


def paired(results, mode):
    base = {r["episode"]: r["transport"] for r in results if r["mode"] == "baseline"}
    pairs = [
        (base[r["episode"]], r["transport"])
        for r in results
        if r["mode"] == mode and r["transport"] and base.get(r["episode"])
    ]
    return f"{sum(a == 'True' for a, b in pairs)} → {sum(b == 'True' for a, b in pairs)} / {len(pairs)}"


def compare_traces(root, episodes, mode):
    data = []
    for ep in episodes:
        paths = [
            root / "ablation" / m / ep / "contacts.csv" for m in ("baseline", mode)
        ]
        if not all(p.exists() for p in paths):
            continue
        left, right = [
            np.genfromtxt(p, names=True, delimiter=",", usecols=("time_s", "bilateral"))
            for p in paths
        ]
        if not np.array_equal(left["time_s"], right["time_s"]):
            raise ValueError("Contact timelines differ")
        diff = np.flatnonzero(left["bilateral"] != right["bilateral"])

        def last(trace):
            t = trace["time_s"][trace["bilateral"] > 0]
            return f"{t[-1]:.3f}" if len(t) else "—"

        data.append(
            [
                ep[-6:],
                f"{left['time_s'][diff[0]]:.3f}" if len(diff) else "—",
                last(left),
                last(right),
            ]
        )
    return data


def shared_cup(positions):
    # Test the fixed-cup hypothesis out of sample. Never promote a prior to a measurement.
    checks = {}
    for name in positions:
        training = np.array([p[:2] for k, p in positions.items() if k != name])
        if len(training) < 3:
            continue
        center = np.median(training, axis=0)
        checks[name] = float(np.linalg.norm(center - positions[name][:2]))
    return checks


def check_render(root, scenes, rows):
    """Compare the actual dilated robot mask with undistorted finger projections."""
    from .environment import StrawberryEnv

    records = []
    for d in sorted(scenes.glob("episode_*")):
        env = StrawberryEnv(d)
        try:
            with np.load(d / "trajectory.npz") as tr:
                actions = tr["video_actions"]
            g = env.scene["gripper"]
            cal = dict(g["camera"], D=[0.0] * 5)
            for row in rows:
                if row["episode"] != d.name:
                    continue
                frame = row["frame"]
                mask = env.robot_mask(actions[frame]).astype("uint8")
                pred = render_profile(g["profile_mm"], cal, row["width_m"])
                iou, err = score(mask, pred)
                records.append(
                    dict(episode=d.name, frame=frame, iou=iou, boundary_px=err)
                )
        finally:
            env.close()
    if len(records) != len(rows):
        raise ValueError("Missing scenes for rendered mask check")
    (root / "render_check.json").write_text(json.dumps(records, indent=2))
    return records


def report(root, scenes, render_check=False):
    def read(p):
        return yaml.safe_load(p.read_text())

    grip = read(root / "gripper/gripper.yaml")
    rows = json.loads((root / "gripper/validation.json").read_text())
    contact = read(root / "contact/contact.yaml")
    tracks = json.loads((root / "contact/validation.json").read_text())
    results = list(csv.DictReader((root / "comparison.csv").open()))
    for row in rows:
        name = row["episode"]
        m = cv2.imread(str(root / "views" / name / f"{row['frame']}_jaw.png"), 0) // 255
        _, cc, stats, _ = cv2.connectedComponentsWithStats(m)
        m = np.isin(cc, 1 + np.argsort(stats[1:, 4])[-2:]).astype("uint8")
        c = read(root / "gripper" / (name + "_excluded.yaml"))["camera"]
        row["legacy_iou"] = score(render(c, row["width_m"]), m)[0]
    with (root / "jaw.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    def table(head, data):
        return (
            "<table><tr>"
            + "".join(f"<th>{v}</th>" for v in head)
            + "</tr>"
            + "".join(
                "<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in data
            )
            + "</table>"
        )

    def link(path, title):
        return (
            f'<a href="{escape(os.path.relpath(path, root))}">{title}</a>'
            if path and path.exists()
            else "—"
        )

    def fmt(x):
        return "—" if x is None else f"{x:.2f}"

    html = [
        """<!doctype html><meta charset="utf-8"><title>采摘仿真验证</title>
 <style>body{max-width:1080px;margin:50px auto;font:16px/1.65 sans-serif;color:#162b37}td,th{padding:7px 13px;border-bottom:1px solid #ddd;text-align:right}th{background:#e8f4ef}a{color:#08786b}h2{margin-top:40px}img{max-width:100%}</style>
 <h1>草莓采摘 · 留段验证</h1><p>按演示留出相机和夹爪拟合数据。杯位在段内轮流留出每三帧中的一帧。结果反映视频一致性，无独立尺寸、力或任务成功真值。</p>"""
    ]
    html.append(
        f"<h2>夹指轮廓</h2><p>同一批 {len(rows)} 帧的旧模型 IoU 中位数为 {np.median([r['legacy_iou'] for r in rows]):.4f}，拟合后为 {grip['heldout_iou']:.4f}。边界误差 {grip['boundary_px']:.2f} px。机器人遮罩{'启用' if grip['robot_mask'] else '关闭'}。绿色为分割，橙色为投影。<a href='jaw.csv'>逐帧结果</a></p>"
    )
    if (root / "landmarks.csv").exists():
        frames, n, (med, p90) = check_landmarks(root, rows)
        html.append(
            f'<p>抽查 {frames} 帧、{n} 个可见边界点。目视标点到投影边缘的距离中位数为 {med:.2f} px，P90 为 {p90:.2f} px。抽查不参与拟合。<a href="landmarks.csv">标点</a></p>'
        )
    if render_check:
        rendered = check_render(root, scenes, rows)
        html.append(
            f'<p>实际渲染遮罩与去畸变夹指投影的 IoU 中位数为 {np.median([r["iou"] for r in rendered]):.3f}。渲染遮罩包含整台机器人并外扩两像素。这项检查只验证两个投影流程的一致性。<a href="render_check.json">逐帧记录</a></p>'
        )
    groups = []
    for lo, hi in [(0, 35), (35, 55), (55, 75), (75, 101)]:
        subset = [r for r in rows if lo <= 1000 * r["width_m"] < hi]
        if subset:
            groups.append(
                [
                    f"{lo}–{hi}",
                    len(subset),
                    *[
                        f"{np.median([r[k] for r in subset]):.3f}"
                        for k in ("legacy_iou", "iou", "boundary_px")
                    ],
                ]
            )
    html.append(table(["开度 mm", "帧数", "原 IoU", "新 IoU", "边界 px"], groups))
    html.append("<h2>等效滑动摩擦</h2>")
    if "grid" in contact:
        chart(
            root / "loss.png",
            contact["grid"],
            {"pixel loss": contact["loss_px"]},
            "friction",
            "error (px)",
        )
        html.append(
            f"""<p>有效段数 {contact["episodes"]}。候选范围 {contact["interval"][0]:.2f}–{contact["interval"][1]:.2f}，包含近优值与按段重采样区间。基线误差 {contact["baseline_px"]:.2f} px，留段误差 {contact["heldout_px"]:.2f} px。{"通过验证" if contact["validated"] else "未通过验证，生产构建保留默认值"}。仅辨识滑动摩擦，果实旋转缺少可靠观测。</p><img src="loss.png">"""
        )
        html.append(
            table(
                ["扰动", "平均误差 px"],
                [
                    (name, fmt(contact["sensitivity_px"][k]))
                    for name, k in [
                        ("质量 +20%", "mass"),
                        ("驱动力上限 −20%", "force"),
                        ("果实半径 −5%", "radius"),
                    ]
                ],
            )
        )
    else:
        html.append("<p>可用片段不足，保留默认值。</p>")
    if (root / "contact/abc.json").exists():
        abc = json.loads((root / "contact/abc.json").read_text())
        weights = np.array(abc["weights"])
        grid = np.array(abc["grid"])
        html.append(
            f'<h3>近似贝叶斯计算</h3><p>{len(grid)} 组中保留 {np.count_nonzero(weights)} 组。按折内权重平均的留出位移损失为 {abc["heldout_expected_px"]:.2f} px。该分布仅用于诊断。<a href="contact/abc.json">联合权重与相关性</a></p>'
        )
        html.append(
            table(
                ["滑动摩擦", "边际权重"],
                [
                    (f"{m:.2f}", f"{weights[grid[:, 0] == m].sum():.1%}")
                    for m in np.unique(grid[:, 0])
                ],
            )
        )
    positions = {}
    details = []
    motion_rows = []
    for d in sorted(scenes.glob("episode_*")):
        name = d.name
        s = read(d / "scene.yaml")
        cup = s["fit"]["cup"]
        if cup["source"] == "rim":
            positions[name] = cup["visual_position"]
        track = tracks[name]
        plot = None
        if len(track["track"]) >= 2:
            data = np.asarray(track["track"])
            times = np.load(d / "trajectory.npz")["video_t"][data[:, 0].astype(int)]
            disp = data[:, 1:] - np.median(data[:3, 1:], axis=0)
            speed = np.linalg.norm(np.diff(disp, axis=0), axis=1) / np.diff(times)
            # Tracking loss alone is not evidence of a dropped fruit.
            departed = np.linalg.norm(disp, axis=1) > 60
            run = np.flatnonzero(departed[2:] & departed[1:-1] & departed[:-2])
            motion_rows.append(
                [
                    name,
                    len(data),
                    float(times[-1] - times[0]),
                    float(np.median(speed)),
                    float(np.max(np.linalg.norm(disp, axis=1))),
                    int(data[run[0], 0]) if len(run) else "",
                ]
            )

        if track["valid"] and "pred" in track:
            plot = root / "contact" / (name + ".png")
            data = np.array(track["track"])

            def displacement(a):
                return np.minimum(
                    100, np.linalg.norm(a - np.median(a[:3], axis=0), axis=1)
                )

            chart(
                plot,
                data[:, 0],
                {
                    "observed": displacement(data[:, 1:]),
                    "baseline": displacement(np.array(track["baseline"])),
                    "held-out": displacement(np.array(track["pred"])),
                },
                "frame",
                "motion (px)",
            )
        shift = cup.get("subset_shift_m")
        details.append(
            [
                name[-6:],
                link(next((root / "gripper").glob(name + "_*.jpg"), None), "夹爪"),
                link(plot, "滑移"),
                fmt(track.get("heldout_px")),
                link(next((d / "cup_diagnostics").glob("rim_*.jpg"), None), "杯口")
                if cup["source"] == "rim"
                else escape(cup.get("fallback", "回退")),
                cup.get("heldout_views", 0),
                fmt(cup.get("heldout_px")),
                fmt(shift * 1000 if shift is not None else None),
                link(root / "ablation/all" / name / "contacts.csv", "接触"),
                link(root / "ablation/all" / name / "physics_comparison.mp4", "视频"),
            ]
        )
    html.append(
        "<h2>逐段证据</h2><p>位移图按初始三帧居中，显示上限 100 px。子集偏移是各次拟合相对全量解的位置变化。回退段不参与杯口精度统计。</p>"
    )
    html.append(
        table(
            [
                "演示",
                "轮廓",
                "位移",
                "滑移 px",
                "杯位",
                "留出帧",
                "杯口 px",
                "子集偏移 mm",
                "接触",
                "回放",
            ],
            details,
        )
    )
    with (root / "motion.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "episode",
                "samples",
                "observed_span_s",
                "median_speed_px_s",
                "max_displacement_px",
                "possible_exit_frame",
            ]
        )
        writer.writerows(motion_rows)
    html.append(
        '<p><a href="motion.csv">相对滑移与可见时长</a>。连续三个采样点偏离初始位置超过 60 px 时标为可能离开。遮挡或跟踪中断时无法确定是否掉落。</p>'
    )
    offsets = shared_cup(positions)
    (root / "cup_consistency.json").write_text(json.dumps(offsets, indent=2))
    html.append(f"<p>杯口验证通过 {len(positions)}/{len(details)} 段。")
    if offsets:
        maximum = max(offsets.values()) * 1000
        html.append(
            f'逐段留出后，杯心相对其余段 XY 中位数的最大偏移为 {maximum:.1f} mm。未使用共享杯位替换回退值。<a href="cup_consistency.json">偏移数据</a>'
        )
    html.append("</p>")
    summary = []
    modern = any(r["mode"] == "mesh" for r in results)
    for mode, title in [
        ("baseline", "原始"),
        ("gripper", "夹爪"),
        ("cup", "杯位"),
        ("mesh", "轮廓网格碰撞"),
        ("pair_default", "显式接触 μ=2.0"),
        ("pair_low", "显式接触 μ=1.3"),
        ("friction", "摩擦" if modern else "夹爪和摩擦"),
        ("gripper+cup", "夹爪和杯位"),
        ("gripper+friction", "夹爪和摩擦"),
        ("cup+friction", "杯位和摩擦"),
        ("all", "全部"),
    ]:
        group = [r for r in results if r["mode"] == mode]

        if not group:
            continue

        def count(k, group=group):
            return (
                f"{sum(r[k] == 'True' for r in group)}/{sum(bool(r[k]) for r in group)}"
            )

        summary.append(
            [
                title,
                paired(results, mode),
                *[
                    count(k)
                    for k in [
                        "grasped",
                        "detached",
                        "transport",
                        "early_drop",
                        "in_cup",
                        "success",
                    ]
                ],
                f"{np.mean([float(r['rmse_rad']) for r in group]):.5f}",
            ]
        )
    html.append(
        '<h2>消融回放</h2><p>实验使用留出模型。无法辨识摩擦时保留默认接触。显式接触两组只用于独立比较固定摩擦值。搬运和提前掉落仅统计有释放事件且满足判断条件的片段。成功要求稳定入杯 0.5 秒。<a href="comparison.csv">数据表</a></p>'
    )
    html.append(
        table(
            [
                "方案",
                "共同段保持（基线 → 实验）",
                "夹住",
                "摘下",
                "搬运保持",
                "提前掉落",
                "入杯",
                "成功",
                "RMSE rad",
            ],
            summary,
        )
    )
    for folder, mode, label in [
        (root, "all", "联合模型"),
        (root / "previous", "mesh", "上一版网格"),
    ]:
        comparisons = compare_traces(folder, tracks, mode)
        if comparisons:
            html.append(f"<h2>双侧接触时间 · {label}</h2>")
            html.append(
                table(
                    ["片段", "首次状态差异 s", "基线末次 s", "实验末次 s"], comparisons
                )
            )
    (root / "report.html").write_text("\n".join(html))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--render-check", action="store_true")
    a = p.parse_args()
    report(a.root, a.scenes, a.render_check)
