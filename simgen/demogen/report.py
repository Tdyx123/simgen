"""Offline rendering from recorded states. Rendering cannot affect control execution."""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import cv2
import h5py
import mujoco as mj
import numpy as np

from ..environment import StrawberryEnv

PHASES = ["接近", "抓取", "拉脱", "搬运", "释放", "稳定"]


def render(path, appearance=0):
    env = StrawberryEnv(path / "scene")
    m, d = env.model, env.data
    group = f"appearance_{appearance}/" if appearance else ""
    if appearance:
        rng = np.random.default_rng(appearance)
        m.light_diffuse[:] *= rng.uniform(0.85, 1.15, m.light_diffuse.shape)
        m.geom("wall").rgba[:3] = rng.uniform(0.45, 0.95, 3)
        m.geom("table").rgba[:3] = rng.uniform(0.45, 0.95, 3)
        m.cam_pos[m.camera("wrist").id] += rng.uniform(-0.001, 0.001, 3)
    video = path / ("preview.mp4" if not appearance else f"preview_{appearance}.mp4")
    writer = None
    try:
        with h5py.File(path / "demo.hdf5", "r+") as f:
            if group + "camera_indices" in f and video.exists():
                return
            t = f["timestamps"][:]
            times = np.arange(int(np.floor(t[-1] * 30)) + 1) / 30
            idx = np.rint(times * 100).astype(int)
            qpos = f["states/qpos"][:]
            eq = f["states/eq_active"][:]
            phase = f["annotations/phase"][:]
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480)
            )
            if not writer.isOpened():
                raise RuntimeError("Cannot encode preview")
            for key in ("obs/wrist_rgb", "camera_indices", "camera_timestamps"):
                if group + key in f:
                    del f[group + key]
            images = f.create_dataset(
                group + "obs/wrist_rgb",
                (len(idx), 480, 640, 3),
                "u1",
                chunks=(1, 480, 640, 3),
                compression="lzf",
            )
            for j, i in enumerate(idx):
                d.qpos[:] = qpos[i]
                d.eq_active[:] = eq[i]
                for name in env.fruits:
                    m.tendon_rgba[m.tendon(name).id, 3] = float(
                        d.eq_active[m.equality(name).id]
                    )
                mj.mj_forward(m, d)
                rgb = env.render()
                images[j] = rgb
                frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.putText(
                    frame,
                    f"{times[j]:5.2f} s   S{phase[min(i, len(phase) - 1)]}",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 255),
                    2,
                )
                writer.write(frame)
            f.create_dataset(group + "camera_timestamps", data=times)
            f.create_dataset(group + "camera_indices", data=idx)
    finally:
        if writer is not None:
            writer.release()
        env.close()

    if shutil.which("ffmpeg"):
        output = video.with_suffix(".h264.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video),
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )
        output.replace(video)


def plot(path):
    with h5py.File(path / "demo.hdf5", "r") as f:
        p = f["privileged"]
        t = f["timestamps"][:]
        curves = [(p["distance"][:] * 1000, "#bb5c23")]
        for name, color in [("left_force_n", "#16776a"), ("right_force_n", "#5357aa")]:
            if name in p:
                curves.append((p[name][:], color))
        phase = f["annotations/phase"][:]
    svg = ['<svg viewBox="0 0 900 184" xmlns="http://www.w3.org/2000/svg">']
    for k in range(6):
        ids = np.flatnonzero(phase == k)
        if len(ids):
            x = 900 * ids[0] / len(phase)
            w = 900 * len(ids) / len(phase)
            svg.append(
                f'<rect x="{x}" y="0" width="{w}" height="160" fill="{["#edf3f5", "#dae9ed"][k % 2]}"/>'
            )
    for j, (values, color) in enumerate(curves):
        cap = 100 if not j else 10
        pts = " ".join(
            f"{900 * i / (len(t) - 1):.1f},{158 - 150 * min(1, values[i] / cap):.2f}"
            for i in range(0, len(t), 3)
        )
        svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{pts}"/>'
        )
    for i in range(0, int(t[-1]), 5):
        svg.append(f'<text x="{900 * i / t[-1]}" y="179" font-size="13">{i}s</text>')
    (path / "contacts.svg").write_text("".join(svg) + "</svg>")


def report(root):
    rows = list(map(json.loads, (root / "attempts.jsonl").read_text().splitlines()))
    paths = sorted(p.parent for p in root.glob("episode_*/metadata.json"))
    metas = [json.loads((p / "metadata.json").read_text()) for p in paths]
    stats = {
        "attempts": len(rows),
        "published": len(paths),
        "failures": Counter(r["failure"] for r in rows if r["failure"]),
        "grades": Counter(m["grade"] for m in metas),
        "sources": Counter(m["source"] for m in metas),
        "layouts": Counter(m["layout"] for m in metas),
        "levels": Counter(m["level"] for m in metas),
        "fruit_count": Counter(len(m["fruit_ids"]) for m in metas),
        "localization": Counter(
            m["confidence"]["fruit_source"] + "/" + m["confidence"]["cup_source"]
            for m in metas
        ),
        "planned_paths": sum(m.get("planned", 0) for m in metas),
        "multi_source": sum(len(set(m["sources"])) > 1 for m in metas),
        "superseded": sum("supersedes" in row for row in rows),
        "perturbation_results": Counter(
            v or "success" for m in metas for v in m.get("perturbations", [])
        ),
    }
    episodes = []
    for path, meta in zip(paths, metas):
        if not (path / "contacts.svg").exists():
            plot(path)
        trials = meta.get("perturbations", [])
        video = next(iter(sorted(path.glob("preview*.mp4"))), None)
        episodes.append(
            {
                **{
                    k: meta[k]
                    for k in ("level", "method", "layout", "source", "grade", "fruit")
                },
                "id": path.name,
                "events": meta["metrics"]["events"],
                "error": meta["replay_error"],
                "video": video.name if video else None,
                "hits": trials.count(None),
                "trials": len(trials),
                "distance": meta["metrics"]["max_distance_m"],
            }
        )
    stats["visual_count"] = sum(bool(e["video"]) for e in episodes)
    stats["max_replay_error"] = max((m["replay_error"] for m in metas), default=None)
    stats["attempts_by_level"] = Counter(r["level"] for r in rows)
    (root / "summary.json").write_text(json.dumps(stats, indent=2))
    extended = None
    extra = root / "extended_settle.json"
    if extra.exists():
        diag = json.loads(extra.read_text())["summary"]
        extended = {"total": sum(diag.values()), "success": diag.get("success", 0)}
    payload = json.dumps(
        {"stats": stats, "episodes": episodes, "extended": extended}
    ).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    (root / "report.html").write_text(template.replace("__PAYLOAD__", payload))
    print(json.dumps(stats, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--render", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--episode", nargs="+", help="Render only these published directory names"
    )
    p.add_argument("--appearance", type=int, default=0)
    args = p.parse_args()
    if args.render:
        paths = [
            p.parent
            for p in sorted(args.root.glob("episode_*/demo.hdf5"))
            if not args.episode or p.parent.name in args.episode
        ]
        if args.episode and set(args.episode) - {p.name for p in paths}:
            p.error("Unknown episode")
        paths = paths[: args.limit]
        with ProcessPoolExecutor(args.workers) as pool:
            for i, _ in enumerate(pool.map(render, paths, repeat(args.appearance))):
                if i % 10 == 9:
                    print("rendered", i + 1, flush=True)
    report(args.root)


if __name__ == "__main__":
    main()
