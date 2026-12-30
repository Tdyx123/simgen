import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).with_name("assets")
URDF = ET.parse(ASSETS / "piper.urdf")
JOINTS = URDF.findall("joint[@type='revolute']")


def xyz(node, key):
    return np.fromstring(node.get(key), sep=" ")


def transform(rotation, translation):
    shape = np.broadcast_shapes(rotation.shape[:-2], np.shape(translation)[:-1])
    out = np.broadcast_to(np.eye(4), (*shape, 4, 4)).copy()
    out[..., :3, :3] = rotation
    out[..., :3, 3] = translation
    return out


def origin(joint):
    node = joint.find("origin")
    return transform(
        Rotation.from_euler("xyz", xyz(node, "rpy")).as_matrix(), xyz(node, "xyz")
    )


def fk(q):
    poses = np.eye(4)
    for j, angle in zip(JOINTS, np.asarray(q).T):
        poses = (
            poses
            @ origin(j)
            @ transform(Rotation.from_euler("z", angle).as_matrix(), [0] * 3)
        )
    return poses


def calibration(path=None):
    # Nominal mount geometry for initialization only. Builds use a frozen camera.
    defaults = dict(
        K=[[500, 0, 320], [0, 500, 240], [0, 0, 1]],
        D=[0.0] * 5,
        hand_eye=transform(
            Rotation.from_euler("x", -np.pi / 6).as_matrix(), [0, -0.08, 0.05]
        ).tolist(),
        offset=0.0,
        tcp=0.14,
        joint_offsets=[0.0] * 6,
        calibrated=False,
        table_z=None,
        pot_radius=0.083,
        pot_height=0.135,
        cup_radius=0.045,
        cup_height=0.075,
        fruit_radius=0.016,
    )
    if path:
        defaults.update(yaml.safe_load(Path(path).read_text()))
    return defaults


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_episode(path, cal):
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    if meta["arm"] != "PIPER-X":
        raise ValueError("Expected PIPER-X")
    states = read_jsonl(path / "states.jsonl")
    camera = read_jsonl(path / "camera.jsonl")
    t = np.array([r["t"] for r in states])
    tc = np.array([r["t"] for r in camera])
    a = np.array([r["q"] + [r["grip"] * 0.001] for r in states], float)
    if a.shape != (len(t), 7) or not np.isfinite(t).all() or not np.isfinite(tc).all():
        raise ValueError("Expected six joints and finite timestamps")
    a[:, :6] += cal["joint_offsets"]
    if (
        [r["i"] for r in camera] != list(range(len(tc)))
        or min(len(t), len(tc)) < 2
        or not np.isfinite(a).all()
        or not all(np.all(np.diff(x) > 0) for x in (t, tc))
    ):
        raise ValueError("Invalid camera indices, actions or timestamps")
    ac = np.stack([np.interp(tc + cal["offset"], t, col) for col in a.T], axis=1)
    flange = fk(ac[:, :6])
    return dict(
        t=t,
        actions=a,
        video_t=tc,
        video_actions=ac,
        poses=flange @ cal["hand_eye"],
        tcp=flange[:, :3, 3] + cal["tcp"] * flange[:, :3, 2],
    )


def events(tr):
    # Rank sustained closing/opening pairs by change in aperture.
    g = tr["video_actions"][:, 6]
    t = tr["video_t"]
    candidates = []
    for i in np.where(np.diff(g) < -0.0001)[0]:
        before = g[max(0, i - 90) : i + 1].max()
        k = i + np.argmin(g[i : i + 45])
        opening = np.where(g[k:] > g[k] + 0.009)[0]
        if before - g[k] > 0.008:
            j = int(k + opening[0]) if opening.size else None
            duration = t[j if j is not None else -1] - t[k]
            if duration < 0.25:
                continue
            # A wide pre-shape may precede a second, actual grasp. Prefer
            # sustained closure near the narrowest aperture before release.
            score = (
                min(before - g[k], 0.04)
                + 0.002 * min(duration, 6)
                - 2 * max(0, g[k] - 0.032)
            )
            candidates.append((score, int(k), j))
    if not candidates:
        return dict(close=None, release=None)
    _, k, j = max(candidates, key=lambda c: (c[0], c[1]))
    return dict(close=k, release=j)
