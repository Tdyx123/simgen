"""Compile a portable MJCF bundle with the official arm meshes."""

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .data import ASSETS, JOINTS, URDF, origin


def attr(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return " ".join(f"{x:.10g}" for x in value)
    return str(value)


def add(parent, tag, **kwargs):
    return ET.SubElement(parent, tag, {k: attr(v) for k, v in kwargs.items()})


def quat(R):
    return np.roll(Rotation.from_matrix(R).as_quat(), 1)


def robot(root, world, cal, gripper=None):
    assets = add(root, "asset")
    actuators = add(root, "actuator")
    parent = world
    for i, name in enumerate(["base_link"] + [f"link{k}" for k in range(1, 7)]):
        add(assets, "mesh", name=name, file=f"assets/{name}.stl")
        T = origin(JOINTS[i - 1]) if i else np.eye(4)
        parent = add(
            parent, "body", name=name, pos=T[:3, 3], quat=quat(T[:3, :3]), gravcomp=1
        )
        add(
            parent,
            "geom",
            type="mesh",
            mesh=name,
            rgba=".27 .32 .37 1" if i % 2 else ".8 .83 .86 1",
            contype=2,
            conaffinity=1,
        )
        if i:
            link = URDF.find(f"link[@name='{name}']/inertial")
            inertia = link.find("inertia")
            add(
                parent,
                "inertial",
                mass=link.find("mass").get("value"),
                pos=link.find("origin").get("xyz"),
                fullinertia=" ".join(
                    inertia.get(k) for k in "ixx iyy izz ixy ixz iyz".split()
                ),
            )
            limit = JOINTS[i - 1].find("limit")
            limits = limit.get("lower") + " " + limit.get("upper")
            add(
                parent,
                "joint",
                axis="0 0 1",
                name=f"q{i}",
                range=limits,
                armature=0.03,
                damping=1,
            )
            add(
                actuators,
                "position",
                joint=f"q{i}",
                kp=cal.get("arm_kp", 1000),
                dampratio=1,
                ctrlrange=limits,
                forcerange="-100 100",
            )
    cam = np.asarray(cal["hand_eye"])
    K = np.asarray(cal["K"])
    add(
        parent,
        "camera",
        name="wrist",
        pos=cam[:3, 3],
        quat=quat(cam[:3, :3] @ np.diag([1, -1, -1])),
        resolution="640 480",
        sensorsize="640 480",
        focalpixel=[K[0, 0], K[1, 1]],
        principalpixel=[K[0, 2] - 320, K[1, 2] - 240],
    )
    tcp = cal["tcp"]
    add(parent, "site", name="tcp", pos=[0, 0, tcp], size=0.001, rgba="0 0 0 0")
    add(
        parent,
        "geom",
        type="box",
        pos="0 0 .032",
        size=".049 .027 .032",
        mass=0.25,
        rgba=".12 .14 .16 1",
        contype=2,
        conaffinity=1,
    )
    if gripper and gripper.get("collision", "mesh") not in ("box", "mesh"):
        raise ValueError("Unknown gripper collision model")
    for name, sign in [("left", 1), ("right", -1)]:
        finger = add(parent, "body", name=name, gravcomp=1)
        add(
            finger,
            "joint",
            name=name,
            type="slide",
            axis=[sign, 0, 0],
            range="0 .05",
            armature=0.012,
        )
        box = gripper and gripper.get("collision") == "box"
        if gripper:
            from .gripper_fit import pieces

            for k, vertices in enumerate(pieces(gripper["profile_mm"], tcp, sign)):
                part = name + ("_pad", "", "_heel", "_root")[k]
                add(assets, "mesh", name=part, vertex=vertices.ravel())
                add(
                    finger,
                    "geom",
                    type="mesh",
                    mesh=part,
                    mass=0,
                    rgba=".07 .08 .1 1",
                    contype=0,
                    conaffinity=0,
                )
                if box:
                    continue
                # Separate convex collision pieces retain a flat pad and a flared heel.
                add(
                    finger,
                    "geom",
                    name=part,
                    type="mesh",
                    mesh=part,
                    mass=[0.009, 0.011, 0.01, 0.012][k],
                    rgba="0 0 0 0",
                    condim=4,
                    friction=cal.get("finger_friction", "2 .004 .0001"),
                    contype=2,
                    conaffinity=1,
                )
        if not gripper or box:
            add(
                finger,
                "geom",
                name=name,
                type="box",
                size=[0.005, 0.014, 0.031],
                pos=[sign * 0.005, 0, tcp - 0.009],
                mass=0.03,
                rgba="0 0 0 0" if box else ".06 .07 .08 1",
                condim=4,
                friction=cal.get("finger_friction", "2 .004 .0001"),
                contype=2,
                conaffinity=1,
            )
            add(
                finger,
                "geom",
                type="box",
                size=".005 .012 .021",
                pos=[sign * 0.005, 0, tcp - 0.059],
                mass=0.012,
                rgba="0 0 0 0" if box else ".12 .13 .15 1",
                contype=2,
                conaffinity=1,
            )
        add(
            actuators,
            "position",
            joint=name,
            kp=cal.get("finger_kp", 1800),
            kv=cal.get("finger_kv", 17),
            forcerange="-12 12",
            ctrlrange="0 .05",
        )


def ring(world, center, r, h, color, n=24):
    for a in np.arange(n) * 2 * np.pi / n:
        add(
            world,
            "geom",
            type="box",
            pos=center + [(r + 0.002) * np.cos(a), (r + 0.002) * np.sin(a), h / 2],
            size=[0.002, (r + 0.004) * np.tan(np.pi / n), h / 2],
            euler=[0, 0, a],
            rgba=color,
        )
    add(
        world,
        "geom",
        type="cylinder",
        pos=center + [0, 0, 0.002],
        size=[r, 0.002],
        rgba=color,
    )


def flexible_branch(world, name, base, stiffness, damping):
    body = add(world, "body", pos=base, name=name, gravcomp=1)
    for suffix, axis in [("x", "1 0 0"), ("y", "0 1 0")]:
        add(
            body,
            "joint",
            name=name + "_" + suffix,
            axis=axis,
            range="-.9 .9",
            stiffness=stiffness,
            damping=damping,
            armature=0.00004,
        )
    return body


def visual_mesh(root, parent, name, pos):
    assets = root.find("asset")
    add(assets, "mesh", name=name, file=f"assets/{name}.obj")
    add(assets, "texture", type="2d", name=name, file=f"assets/{name}.png")
    add(assets, "material", name=name, texture=name, specular=0.1)
    add(
        parent,
        "geom",
        type="mesh",
        name=name + "_visual",
        mesh=name,
        material=name,
        pos=pos,
        contype=0,
        conaffinity=0,
        mass=0,
    )


def plant(root, world, s):
    pot = s["pot"]
    base = np.array(pot["position"])
    r, h = pot["radius"], pot["height"]
    add(
        world,
        "geom",
        type="cylinder",
        pos=base + [0, 0, h / 2],
        size=[r, h / 2],
        rgba=".56 .19 .09 1" if not pot.get("visual") else "0 0 0 0",
    )
    top = base + [0, 0, h]
    if pot.get("visual"):
        visual_mesh(root, world, "pot", base + [0, 0, h / 2])
    add(
        world,
        "geom",
        type="cylinder",
        pos=top,
        size=[r * 0.96, 0.002],
        rgba=".16 .09 .04 1",
    )
    visual = dict(contype=0, conaffinity=0, mass=0)
    flex = s.get("flex")
    for i in range(s["leaf_count"]):
        a = 2.4 * i
        p = top + [
            np.cos(a) * r * 0.87,
            np.sin(a) * r * 0.87,
            s.get("leaf_height", 0.055) + 0.018 * (i % 4),
        ]
        if s.get("leaf_offsets"):
            offset = s["leaf_offsets"][i]
            p = top + offset
            a = np.arctan2(offset[1], offset[0])
        parent = world
        origin = np.zeros(3)
        if flex:
            parent = flexible_branch(
                world, f"leaf_{i}", top, flex["leaf_stiffness"], flex["leaf_damping"]
            )
            origin = top
            # Only the robot (bit 2) interacts with these light leaf proxies.
            add(
                parent,
                "geom",
                type="capsule",
                fromto=np.r_[0.45 * (p - top), p - top],
                size=0.004,
                mass=0.003,
                contype=0,
                conaffinity=2,
                rgba="0 0 0 0",
                solref=".025 1",
            )
        add(
            parent,
            "geom",
            type="capsule",
            fromto=np.r_[top - origin, p - origin],
            size=0.002,
            rgba=".26 .4 .08 1",
            **visual,
        )
        for tilt in (-0.65, 0, 0.65):
            b = a + tilt
            leaf = p + [0.021 * np.cos(b), 0.021 * np.sin(b), 0.005 * tilt]
            add(
                parent,
                "geom",
                type="ellipsoid",
                size=".037 .016 .002",
                pos=leaf - origin,
                euler=[tilt * 0.35, 0.16 * (i % 5 - 2), b],
                rgba=[0.1, 0.25 + 0.033 * (i % 5), 0.065, 1],
                **(
                    dict(contype=0, conaffinity=2, mass=0.0008, solref=".025 1")
                    if flex
                    else visual
                ),
            )
    eq = add(root, "equality")
    tendons = add(root, "tendon")
    for f in s["fruits"]:
        name = f["id"]
        center = np.array(f["position"])
        rad = f["radius"]
        anchor = center + [0, 0, rad * 1.1]
        branch = anchor + [0, 0, 0.048]
        support = world
        pivot = np.zeros(3)
        if flex:
            pivot = top
            support = flexible_branch(
                world,
                name + "_stem",
                pivot,
                flex["stem_stiffness"],
                flex["stem_damping"],
            )
        add(
            support,
            "geom",
            type="capsule",
            fromto=np.r_[top - pivot, branch - pivot],
            size=0.0017,
            rgba=".3 .42 .1 1",
            **(dict(contype=0, conaffinity=2, mass=0.006) if flex else visual),
        )
        add(support, "site", name=name + "_branch", pos=branch - pivot, size=0.001)
        add(
            support,
            "site",
            name=name + "_anchor",
            pos=anchor - pivot,
            size=0.001,
            rgba="0 0 0 0",
        )
        body = add(world, "body", pos=center, name=name)
        add(body, "freejoint", name=name)
        add(
            body,
            "geom",
            name=name,
            type="ellipsoid",
            size=[rad, rad, rad * 1.15],
            mass=f["mass"],
            rgba=".84 .025 .04 1" if not f.get("visual") else "0 0 0 0",
            condim=6,
            friction=f.get("friction", "1.3 .004 .0008"),
        )
        add(
            body,
            "geom",
            type="ellipsoid",
            pos=[0, 0, rad],
            size=[rad * 0.75, rad * 0.75, 0.003],
            rgba=".14 .4 .06 1",
            **visual,
        )
        if f.get("visual"):
            visual_mesh(root, body, name, [0, 0, 0])
        for k in range(0 if f.get("visual") else 45):
            z = 1.8 * (k + 0.5) / 45 - 0.9
            x = np.sqrt(1 - z * z)
            pos = rad * np.array([x * np.cos(k * 2.4), x * np.sin(k * 2.4), z * 1.15])
            add(
                body,
                "geom",
                type="sphere",
                pos=pos,
                size=0.00062,
                rgba=".98 .64 .2 1",
                **visual,
            )
        add(body, "site", name=name + "_tip", pos=anchor - center, size=0.001)
        line = add(tendons, "spatial", name=name, width=0.0014, rgba=".31 .44 .1 1")
        add(line, "site", site=name + "_branch")
        add(line, "site", site=name + "_tip")
        add(
            eq,
            "connect",
            name=name,
            body1=name,
            **({"body2": name + "_stem"} if flex else {}),
            anchor=anchor - center,
            solref=".04 1",
            solimp=".65 .8 .02",
        )


def compile_scene(s, out):
    out = Path(out)
    (out / "assets").mkdir(exist_ok=True, parents=True)
    for src in [*ASSETS.glob("*.stl"), ASSETS / "LICENSE"]:
        dest = out / "assets" / src.name
        if not dest.exists():
            try:
                dest.hardlink_to(src)
            except OSError:
                shutil.copy2(src, dest)
    root = ET.Element("mujoco", model="strawberry")
    add(root, "compiler", angle="radian", autolimits="true")
    add(
        root,
        "option",
        timestep=0.002,
        cone="elliptic",
        impratio=20,
        integrator="implicitfast",
    )
    visual = add(root, "visual")
    add(visual, "global", offwidth=640, offheight=480)
    add(visual, "map", znear=0.002)
    world = add(root, "worldbody")
    add(world, "light", pos=".4 -.35 1.4", dir="-.2 0 -1", directional="true")
    add(
        world,
        "light",
        pos="-.6 .1 .9",
        dir=".4 -.6 -.5",
        diffuse=".45 .45 .45",
        castshadow="false",
    )
    add(
        world,
        "camera",
        name="front",
        pos=".83 -.64 .72",
        xyaxes=".25 .97 0 -.43 .11 .9",
        fovy=48,
    )
    robot(root, world, s["calibration"], s.get("gripper"))
    z = s["table_z"]
    table = s.get("models", {}).get("table", {})
    x, y = table.get("center", [0, -0.61])
    dx, dy, dz = table.get("half_size", [0.62, 0.34, 0.022])
    add(
        world,
        "geom",
        type="box",
        size=".17 .17 .04",
        pos="0 0 -.04",
        rgba=".3 .32 .35 1",
        contype=0,
        conaffinity=0,
    )
    add(
        world,
        "geom",
        type="plane",
        size="0 0 .2",
        pos="0 0 -.55",
        rgba=".51 .54 .57 1",
        contype=0,
        conaffinity=0,
    )
    add(
        world,
        "geom",
        name="table",
        type="box",
        size=[dx, dy, dz],
        pos=[x, y, z - dz],
        rgba=".84 .83 .79 1",
    )
    add(
        world,
        "geom",
        name="wall",
        type="box",
        size=[dx + 0.01, 0.01, 0.42],
        pos=[x, y - dy, z + 0.42],
        rgba=".78 .79 .8 1",
    )
    cup = s["cup"]
    ring(
        world, np.array(cup["position"]), cup["radius"], cup["height"], ".97 .89 .77 1"
    )
    plant(root, world, s)
    if s.get("contact"):
        contact = add(root, "contact")
        cfg = s["contact"]
        mu = cfg["sliding"]
        twist = cfg.get("torsional", 0.004)
        if not (0 < mu <= 10 and 0 < twist <= 0.1):
            raise ValueError("Invalid contact parameters")
        for side in ("left", "right"):
            for suffix in (
                ("", "_pad")
                if s.get("gripper") and s["gripper"].get("collision") != "box"
                else ("",)
            ):
                for fruit in s["fruits"]:
                    add(
                        contact,
                        "pair",
                        geom1=side + suffix,
                        geom2=fruit["id"],
                        condim=6,
                        friction=[mu, mu, twist, 0.0008, 0.0008],
                    )
    ET.indent(root)
    xml = ET.tostring(root, encoding="unicode")
    files = {node.get("file") for node in root.find("asset") if node.get("file")}
    mujoco.MjModel.from_xml_string(
        xml, assets={file: (out / file).read_bytes() for file in files}
    )
    (out / "scene.xml").write_text(xml)
    (out / "scene.yaml").write_text(yaml.safe_dump(s, sort_keys=False))
