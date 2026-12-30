from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np
import yaml


class StrawberryEnv(gym.Env):
    """Position control at 100 Hz. Contacts and release evaluated at 500 Hz."""

    def __init__(self, scene, camera_names=(), control_mode="joint_position"):
        if control_mode != "joint_position":
            raise ValueError("Only joint_position is supported")
        path = Path(scene)
        self.root = path if path.is_dir() else path.parent
        self.scene = yaml.safe_load((self.root / "scene.yaml").read_text())
        self.model = m = mj.MjModel.from_xml_path(str(self.root / "scene.xml"))
        self.data = mj.MjData(m)
        self.cameras = tuple(camera_names)
        self.renderer = None
        self.seg_renderer = None
        self.fingers = {
            m.geom(side + suffix).id: side
            for side in ("left", "right")
            for suffix in (
                ("", "_pad")
                if mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, side + "_pad") >= 0
                else ("",)
            )
        }
        self.fruits = {f["id"]: f for f in self.scene["fruits"]}
        self.geom_names = {m.geom(k).id: k for k in self.fruits}
        self.anchors = {
            k: mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, k + "_anchor")
            for k in self.fruits
        }
        self.action_space = gym.spaces.Box(
            np.r_[m.jnt_range[:6, 0], 0.0],
            np.r_[m.jnt_range[:6, 1], 0.1],
            dtype=np.float64,
        )
        obs = {
            k: gym.spaces.Box(-np.inf, np.inf, (n,), dtype=np.float64)
            for k, n in [
                ("joint_positions", 6),
                ("joint_velocities", 6),
                ("gripper_width", 1),
                ("tcp_pose", 7),
            ]
        }
        for name in self.cameras:
            m.camera(name)
            obs[name + "_rgb"] = gym.spaces.Box(0, 255, (480, 640, 3), dtype=np.uint8)
        self.observation_space = gym.spaces.Dict(obs)
        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mj.mj_resetData(self.model, self.data)
        self.target = (options or {}).get("target", self.scene["task"]["target"])
        if self.target not in self.fruits:
            raise ValueError(
                f"Unknown target {self.target}. Choose from {list(self.fruits)}"
            )
        self.fruit = self.fruits[self.target]
        self.fid = self.model.geom(self.target).id
        self.eq = self.model.equality(self.target).id
        self.states = {}
        for name in self.fruits:
            self.model.tendon_rgba[self.model.tendon(name).id, 3] = 1.0
            self.states[name] = dict(
                touch_time=0.0,
                pull_time=0.0,
                cup_time=0.0,
                grasped=False,
                ever_grasped=False,
                picked=False,
                detached=False,
                in_cup=False,
                success=False,
                force_n=0.0,
                peak_force_n=0.0,
            )
        self.set_pose(self.scene["initial_action"])
        return self.observe(), self.info()

    def control(self, a):
        a = np.asarray(a, float)
        if a.shape != (7,) or not np.isfinite(a).all():
            raise ValueError("Expected six angles and metric gripper width")
        a = np.clip(a, self.action_space.low, self.action_space.high)
        self.data.ctrl[:6] = a[:6]
        self.data.ctrl[6:] = a[6] / 2

    def set_pose(self, a):
        self.control(a)
        self.data.qpos[:8] = self.data.ctrl
        self.data.qvel[:8] = 0
        mj.mj_forward(self.model, self.data)

    def update_task(self):
        m, d = self.model, self.data
        dt = m.opt.timestep
        touches = {k: set() for k in self.fruits}
        for c in d.contact:
            if c.dist > 0:
                continue
            for g in c.geom:
                name = self.geom_names.get(g)
                if name:
                    touches[name].update(
                        self.fingers[g] for g in c.geom if g in self.fingers
                    )
        # For a connect constraint MuJoCo returns three Cartesian multipliers.
        rows = d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY
        task = self.scene["task"]
        cup = self.scene["cup"]
        for name, f in self.fruits.items():
            state = self.states[name]
            eq = m.equality(name).id
            fingers = touches[name]
            state["touch_time"] = state["touch_time"] + dt if len(fingers) == 2 else 0.0
            state["grasped"] = state["touch_time"] >= task.get("grasp_s", 0.04)
            state["ever_grasped"] |= state["grasped"]
            tip = d.site(name + "_tip").xpos
            anchor_id = self.anchors[name]
            anchor = (
                d.site_xpos[anchor_id]
                if anchor_id >= 0
                else np.array(f["position"]) + [0, 0, 1.1 * f["radius"]]
            )
            force = float(np.linalg.norm(d.efc_force[rows & (d.efc_id == eq)]))
            state["force_n"] = force
            if state["grasped"]:
                state["peak_force_n"] = max(state["peak_force_n"], force)
            law = f.get("fracture", task.get("fracture"))
            loaded = (
                force >= law["break_force_n"]
                if law
                else np.linalg.norm(tip - anchor) > task["extension"]
            )
            pulling = state["grasped"] and loaded and d.eq_active[eq]
            state["pull_time"] = state["pull_time"] + dt if pulling else 0.0
            if pulling and state["pull_time"] >= (
                law.get("hold_s", 0.006) if law else task["hold"]
            ):
                d.eq_active[eq] = False
                m.tendon_rgba[m.tendon(name).id, 3] = 0.0
                state["picked"] = True
            state["detached"] = not d.eq_active[eq]
            v = d.body(name).xpos - cup["position"]
            r = f["radius"]
            state["in_cup"] = bool(
                state["detached"]
                and not fingers
                and np.linalg.norm(v[:2]) + r <= cup["radius"] + 0.001
                and r * 0.8 < v[2] < cup["height"] - r
                and np.linalg.norm(d.joint(name).qvel[:3])
                < task.get("settle_speed", 0.035)
            )
            state["cup_time"] = state["cup_time"] + dt if state["in_cup"] else 0.0
            state["success"] = state["cup_time"] >= task.get("settle_s", 0.5)

    def step(self, action):
        self.control(action)
        for _ in range(5):
            mj.mj_step(self.model, self.data)
            self.update_task()
        info = self.info()
        return self.observe(), float(info["success"]), info["success"], False, info

    def info(self):
        return dict(
            **self.states[self.target],
            target=self.target,
            fruits={
                k: dict(v, pose=self.data.joint(k).qpos.copy())
                for k, v in self.states.items()
            },
            fruit_pose=self.data.joint(self.target).qpos.copy(),
            cup_pose=np.r_[self.scene["cup"]["position"], 1.0, 0.0, 0.0, 0.0],
        )

    def observe(self):
        d = self.data
        q = np.empty(4)
        mj.mju_mat2Quat(q, d.site("tcp").xmat)
        obs = dict(
            joint_positions=d.qpos[:6].copy(),
            joint_velocities=d.qvel[:6].copy(),
            gripper_width=np.array([d.qpos[6:8].sum()]),
            tcp_pose=np.r_[d.site("tcp").xpos, q],
        )
        for name in self.cameras:
            obs[name + "_rgb"] = self.render(name)
        return obs

    def render(self, camera="wrist", segmentation=False):
        if segmentation:
            if self.seg_renderer is None:
                # MSAA blends neighbouring RGB-encoded object IDs, occasionally
                # producing indices beyond the MuJoCo segmentation lookup table.
                quality = self.model.vis.quality
                samples = quality.offsamples
                try:
                    quality.offsamples = 0
                    self.seg_renderer = mj.Renderer(self.model, height=480, width=640)
                    self.seg_renderer.enable_segmentation_rendering()
                finally:
                    quality.offsamples = samples
            renderer = self.seg_renderer
        else:
            if self.renderer is None:
                self.renderer = mj.Renderer(self.model, height=480, width=640)
            renderer = self.renderer
        renderer.update_scene(self.data, camera=camera)
        return renderer.render()

    def robot_mask(self, a):
        import cv2

        self.set_pose(a)
        seg = self.render(segmentation=True)
        ids = np.flatnonzero(self.model.geom_contype == 2)
        if self.scene.get("gripper"):
            ids = np.union1d(
                ids,
                np.flatnonzero(
                    np.isin(
                        self.model.geom_bodyid,
                        [self.model.body(k).id for k in ("left", "right")],
                    )
                ),
            )
        mask = (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM) & np.isin(seg[:, :, 0], ids)
        return cv2.dilate(mask.astype("uint8"), np.ones((5, 5), np.uint8)).astype(bool)

    def close(self):
        if self.seg_renderer is not None:
            self.seg_renderer.close()
            self.seg_renderer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
