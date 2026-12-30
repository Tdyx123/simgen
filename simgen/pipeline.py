"""Single and batch reconstruction, independent simulation checks and replay."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import html
import json
import tempfile
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from .build import run
from .environment import StrawberryEnv
from .replay import replay
from .vision import Sam, colors


def validate(path):
    env = StrawberryEnv(path)
    try:
        env.reset()
        penetration = max([0.0, *(-float(c.dist) for c in env.data.contact)])
        mj.mj_step(env.model, env.data, nstep=250)
        drift = {
            k: float(np.linalg.norm(env.data.body(k).xpos - v["position"]))
            for k, v in env.fruits.items()
        }
        if env.data.time < 0.499 or np.any(env.data.warning.number):
            raise ValueError("MuJoCo reported an unstable simulation")
        env.reset()
        obs, *_ = env.step(env.scene["initial_action"])
        if (
            not env.observation_space.contains(obs)
            or not np.isfinite(list(drift.values())).all()
        ):
            raise ValueError("Invalid simulation state")
        return dict(
            penetration_m=penetration,
            drift_m=drift,
            stable=penetration <= 0.0005 and max(drift.values()) < 0.015,
        )
    finally:
        env.close()


def process(ep, out, args, segment):
    out.mkdir(parents=True, exist_ok=True)
    row = dict(
        episode=ep.name,
        generated=False,
        low_confidence=None,
        fruit_source=None,
        cup_source=None,
        pot_source=None,
        table_source=None,
        stable=None,
        fruit_px=None,
        cup_px=None,
        penetration_mm=None,
        drift_mm=None,
        replayed=None,
        grasped=None,
        detached=None,
        transport=None,
        in_cup=None,
        success=None,
        error="",
    )
    result = {"episode": ep.name, "stage": "build"}
    try:
        if out.resolve() == ep.resolve():
            raise ValueError("Output cannot be the raw episode directory")
        # Keep previous results separate, including when the next attempt fails.
        if (out / "validation.json").exists():
            previous = Path(tempfile.mkdtemp(prefix="previous-", dir=out))
            for name in (
                "scene.yaml",
                "scene.xml",
                "assets",
                "physics_metrics.json",
                "trajectory.npz",
                "events.json",
                "calibration.yaml",
                "reconstruction.json",
                "validation.json",
                "video.mp4",
            ):
                item = out / name
                if item.exists() or item.is_symlink():
                    if name != "video.mp4" or item.is_symlink():
                        item.rename(previous / name)
            if not args.reuse and (out / "reconstruction").is_dir():
                (out / "reconstruction").rename(previous / "reconstruction")
        # Publish simulation files only after validation.
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp)
            cache = out / "reconstruction"
            cache.mkdir(exist_ok=True)
            (stage / "reconstruction").symlink_to(cache.resolve())
            try:
                scene = run(ep, stage, args, segment)
            finally:
                if (stage / "reconstruction.json").exists():
                    (stage / "reconstruction.json").replace(out / "reconstruction.json")
            row.update(
                low_confidence=bool(scene["warnings"]),
                **{
                    key + "_source": scene["fit"][key]["source"]
                    for key in ("fruit", "cup", "pot", "table")
                },
                fruit_px=scene["fit"]["fruit"].get("median_px"),
                cup_px=scene["fit"]["cup"].get("heldout_px"),
            )
            result["stage"] = "validation"
            check = validate(stage)
            result.update(check)
            row.update(
                stable=check["stable"],
                penetration_mm=check["penetration_m"] * 1000,
                drift_mm=max(check["drift_m"].values()) * 1000,
            )
            if not check["stable"]:
                raise ValueError("Unstable initial state")
            (out / "assets").mkdir(exist_ok=True)
            for item in (stage / "assets").iterdir():
                item.replace(out / "assets" / item.name)
            for item in stage.iterdir():
                if item.is_file():
                    item.replace(out / item.name)
            video = out / "video.mp4"
            if video.is_symlink():
                video.unlink()
            if not video.exists():
                video.symlink_to((ep / "video.mp4").resolve())
            row["generated"] = True
        if not args.build_only:
            row["replayed"] = False
            result["stage"] = "replay"
            metrics = replay(out)
            row.update(
                replayed=True,
                transport=metrics["transport"],
                success=metrics["success"],
            )
            for k in ("grasped", "detached", "in_cup"):
                row[k] = k in metrics["events_s"]
        result["stage"] = "complete"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    result.update(row)
    (out / "validation.json").write_text(json.dumps(result, indent=2))
    print(ep.name, result["stage"], row["error"], flush=True)
    return row


def report(root, rows, baseline):
    if baseline:
        with baseline.open() as f:
            old = {
                r["episode"]: r
                for r in csv.DictReader(f)
                if r.get("mode", "baseline") == "baseline"
            }
        for row in rows:
            for key in ("grasped", "detached", "transport", "in_cup", "success"):
                row["old_" + key] = old.get(row["episode"], {}).get(key)
    with (root / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    def rate(key):
        values = [str(r[key]) for r in rows if str(r[key]) in ("True", "False")]
        return f"{values.count('True')} / {len(values)}" if values else "—"

    def cell(v):
        if v is None or v == "":
            return "—"
        if str(v) in ("True", "False"):
            return "是" if str(v) == "True" else "否"
        return html.escape(f"{v:.2f}" if isinstance(v, float) else str(v))

    page = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><title>SimGen · 轨迹验证</title>
    <style>body{font:15px system-ui;color:#173b42;max-width:1200px;margin:48px auto;padding:0 25px}
    th,td{padding:10px;border-bottom:1px solid #d9e4e5;text-align:right;white-space:nowrap}
    th{background:#eef5f5}th:first-child,td:first-child{text-align:left}
    div{overflow:auto}table{border-collapse:collapse;width:100%}a{color:#086860}p{line-height:1.7}</style>
    <h1>SimGen · 环境生成与回放</h1><a href="summary.csv">下载逐条结果 CSV</a>"""
    ]
    page.append(
        f"<p>共 {len(rows)} 条记录，生成 {rate('generated')}，静置通过 {rate('stable')}，完成回放 {rate('replayed')}，含低置信度估计 {rate('low_confidence')}。</p>"
    )
    page.append(
        "<h2>任务结果</h2><p>仅统计可评估记录。成功要求果实脱离后稳定入杯。历史基线仅供对照。</p><table><tr><th>指标</th><th>当前</th>"
        + ("<th>历史基线</th>" if baseline else "")
        + "</tr>"
    )
    for key, label in zip(
        ("grasped", "detached", "transport", "in_cup", "success"),
        ("抓取", "拉脱", "搬运", "入杯", "稳定投放"),
    ):
        old = f"<td>{rate('old_' + key)}</td>" if baseline else ""
        page.append(f"<tr><td>{label}</td><td>{rate(key)}</td>{old}</tr>")
    page.append(
        "</table><h2>逐条诊断</h2><p>果实误差为多视角重投影中位数，杯沿误差使用留出视角。横线表示无可用观测或未评估。低置信度包括用植株高度推算桌高、用动作估计位置等情况。</p>"
    )
    fields = {
        "episode": "记录",
        "generated": "生成",
        "fruit_source": "目标依据",
        "cup_source": "杯位依据",
        "low_confidence": "低置信度",
        "fruit_px": "果实 px",
        "cup_px": "杯沿 px",
        "penetration_mm": "穿透 mm",
        "drift_mm": "漂移 mm",
        "replayed": "回放",
        "success": "成功",
        "error": "异常",
    }
    page.append(
        "<div><table><tr>" + "".join(f"<th>{k}</th>" for k in fields.values()) + "</tr>"
    )
    for row in rows:
        page.append(
            "<tr>" + "".join(f"<td>{cell(row[k])}</td>" for k in fields) + "</tr>"
        )
    (root / "report.html").write_text("".join(page) + "</table></div></html>")


def cpu_job(ep, args):
    cv2.setNumThreads(2)
    return process(ep, args.output / ep.name, args, colors)


def main(build=False, batch=False):
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--episode", type=Path)
    src.add_argument("--dataset", type=Path)
    p.add_argument("--output", required=True, type=Path)
    camera = p.add_mutually_exclusive_group()
    camera.add_argument("--calibration", type=Path)
    camera.add_argument("--holdout", type=Path)
    for name in ("model-config", "gripper", "contact", "fracture", "baseline"):
        p.add_argument("--" + name, type=Path)
    for name in ("sam", "da3"):
        p.add_argument("--" + name)
    p.add_argument("--cup-fit", choices=["multiview"], default="multiview")
    p.add_argument("--device", default="cuda")
    p.add_argument("--frames", type=int, default=48)
    p.add_argument("--workers", type=int, default=1, help="CPU batch processes")
    for name in ("rigid", "reuse", "build-only"):
        p.add_argument("--" + name, action="store_true")
    args = p.parse_args()
    args.build_only |= build
    episodes = (
        sorted(e for e in args.dataset.glob("episode_*") if e.is_dir())
        if args.dataset
        else [args.episode]
    )
    if (
        args.episode
        and args.output.resolve() == args.episode.resolve()
        or args.dataset
        and args.output.resolve() == args.dataset.resolve()
    ):
        p.error("Input and output must be separate")
    if not episodes:
        p.error("No episodes")
    cv2.setNumThreads(2)
    if args.workers > 1:
        if args.sam or args.da3 or not args.dataset:
            p.error("Parallel workers require a CPU dataset run")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(cpu_job, episodes, [args] * len(episodes)))
    else:
        segment = Sam(args.sam, args.device) if args.sam and not args.reuse else colors
        rows = []
        for ep in episodes:
            out = args.output / ep.name if args.dataset else args.output
            rows.append(process(ep, out, args, segment))
    report(args.output, rows, args.baseline)
    if any(r["error"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
