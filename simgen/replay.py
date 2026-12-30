import argparse
import csv

import mujoco as mj
import json
from pathlib import Path

import cv2
import numpy as np

from .environment import StrawberryEnv


def contact_sample(env, t, previous):
    d = env.data
    tcp = d.site("tcp")
    fruit = d.body(env.target)
    rel = tcp.xmat.reshape(3, 3).T @ (fruit.xpos - tcp.xpos)
    row = dict(
        time_s=t,
        width_m=d.qpos[6:8].sum(),
        distance_m=np.linalg.norm(rel),
        relative_speed_m_s=0
        if previous is None
        else np.linalg.norm(rel - previous) / 0.01,
    )
    row.update(zip(("qw", "qx", "qy", "qz"), fruit.xquat))
    forces = {side: [] for side in ("left", "right")}
    for i, c in enumerate(d.contact):
        if env.fid not in c.geom or c.dist > 0:
            continue
        side = env.fingers.get(c.geom[0] if c.geom[1] == env.fid else c.geom[1])
        if side:
            f = np.zeros(6)
            mj.mj_contactForce(env.model, d, i, f)
            normal = c.frame[:3] * (1 if c.geom[1] == env.fid else -1)
            forces[side].append((f[0], normal))
    for side, items in forces.items():
        row[side + "_count"] = len(items)
        total = sum(f for f, _ in items)
        row[side + "_force_n"] = total
        normal = sum((f * n for f, n in items), np.zeros(3)) / max(total, 1e-12)
        row.update({side + "_n" + axis: v for axis, v in zip("xyz", normal)})
    row["bilateral"] = int(all(forces.values()))
    return row, rel


def replay(
    scene,
    mode="physics",
    compare=False,
    stride=1,
    baseline=None,
    settle=0.0,
    trace=False,
):
    if stride < 1:
        raise ValueError("Stride must be positive")
    env = StrawberryEnv(scene)
    path = env.root
    old = StrawberryEnv(baseline) if baseline else None
    if old and old.scene["episode"] != env.scene["episode"]:
        raise ValueError("The baseline must use the same episode")
    label = "versions" if old else mode
    tr = np.load(path / "trajectory.npz")
    times = tr["video_t"] + env.scene["calibration"]["offset"]
    timeline = np.arange(tr["t"][0], tr["t"][-1] + 0.005, 0.01)
    actions = np.array([np.interp(timeline, tr["t"], v) for v in tr["actions"].T]).T
    writer = None
    cap = None
    if compare or old:
        cap = cv2.VideoCapture(str(path / "video.mp4"))
        if not cap.isOpened():
            raise ValueError("Comparison needs the source episode video")
        writer = cv2.VideoWriter(
            str(path / f"{label}_comparison.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            len(times) / (times[-1] - times[0]) / stride,
            (1920, 480),
        )
        if not writer.isOpened():
            raise RuntimeError("MP4 encoder unavailable")
    i = 0
    events_file = path / "events.json"
    release = (
        json.loads(events_file.read_text()).get("release")
        if events_file.exists()
        else None
    )
    transport = early_drop = None
    errors = []
    transitions = {}
    samples = []
    previous = None
    fruit_events = {name: {} for name in env.fruits}
    max_bend = 0.0
    hinges = [
        env.model.jnt_qposadr[i]
        for i in range(8, env.model.njnt)
        if env.model.jnt_type[i] == 3
    ]
    try:
        for t, a in zip(timeline, actions):
            if old:
                old.step(a) if mode == "physics" else old.set_pose(a)
            if mode == "physics":
                _, _, _, _, info = env.step(a)
                if np.any(env.data.warning.number) or not np.all(
                    np.isfinite(env.data.qpos)
                ):
                    raise ValueError(f"Unstable physics at {t:.3f}s")
                if trace:
                    row, previous = contact_sample(env, t, previous)
                    samples.append(row)
                if (
                    release is not None
                    and t < times[release] - 0.1
                    and info["detached"]
                ):
                    separated = (
                        np.linalg.norm(
                            env.data.site("tcp").xpos - env.data.body(env.target).xpos
                        )
                        > 0.06
                    )
                    early_drop = bool(early_drop or separated)
                    if t >= times[release] - 0.3:
                        transport = bool(info["grasped"] and not early_drop)
                if hinges:
                    max_bend = max(
                        max_bend, float(np.max(np.abs(env.data.qpos[hinges])))
                    )
                for name, state in info["fruits"].items():
                    for event in ("grasped", "detached", "in_cup", "success"):
                        if state[event]:
                            fruit_events[name].setdefault(event, float(t))
                    fruit_events[name]["peak_force_n"] = state["peak_force_n"]
                for key in ("grasped", "detached", "in_cup", "success"):
                    if info[key]:
                        transitions.setdefault(key, float(t))
            else:
                env.set_pose(a)
            errors.append(env.data.qpos[:6] - a[:6])
            while writer and i < len(times) and times[i] <= t + 0.005:
                if i % stride == 0:
                    # Read the original frame by index, including variable-rate timestamps.
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("Missing original video")
                    frames = [
                        frame,
                        old.render()[:, :, ::-1] if old else env.render()[:, :, ::-1],
                        env.render("wrist" if old else "front")[:, :, ::-1],
                    ]
                    canvas = np.hstack(frames)
                    if old:
                        for j, title in enumerate(
                            ["REAL", "V1   /   RIGID", "V2   /   FLEXIBLE"]
                        ):
                            x = 640 * j
                            cv2.rectangle(
                                canvas, (x, 0), (x + 639, 32), (33, 31, 24), -1
                            )
                            cv2.putText(
                                canvas,
                                title,
                                (x + 15, 23),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.56,
                                (238, 238, 238),
                                1,
                                cv2.LINE_AA,
                            )
                    writer.write(canvas)
                elif not cap.grab():
                    raise ValueError("Missing frame")
                i += 1
        # Keep any extra observation window separate from the recorded segment.
        settled = None
        if mode == "physics" and settle > 0:
            settled = False
            for _ in range(round(settle * 100)):
                _, _, done, _, _ = env.step(actions[-1])
                settled |= done
        result = dict(
            mode=mode,
            rmse_rad=float(np.sqrt(np.mean(np.square(errors)))),
            events_s=transitions,
            transport=transport,
            early_drop=early_drop,
            fruits=fruit_events,
            max_bend_rad=max_bend,
            extra_hold_s=settle,
            success_during_hold=settled,
            success=bool("success" in transitions) if mode == "physics" else None,
        )
        if samples:
            with (path / "contacts.csv").open("w") as f:
                log = csv.DictWriter(f, fieldnames=samples[0].keys())
                log.writeheader()
                log.writerows(samples)
        (path / f"{mode}_metrics.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        if writer:
            writer.release()
            if cap is not None:
                cap.release()
        env.close()
        if old:
            old.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--mode", choices=["physics", "kinematic"], default="physics")
    parser.add_argument("--compare-video", action="store_true")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--baseline", type=Path, help="Write a real/previous/current wrist comparison"
    )
    parser.add_argument(
        "--settle",
        type=float,
        default=0.0,
        help="Optional extra hold, scored separately",
    )
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    print(
        replay(
            args.scene,
            args.mode,
            args.compare_video,
            args.stride,
            args.baseline,
            args.settle,
            args.trace,
        )
    )
