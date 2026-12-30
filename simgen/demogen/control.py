"""Event-driven feedback. All movement goes through the joint target interface."""

import mujoco as mj
import numpy as np

from .motion import TrackingDMP, smooth
from .segment import tcp


def limit(x, r):
    return x * min(1, r / max(1e-9, np.linalg.norm(x)))


class Controller:
    def __init__(self, a, marks, length, dynamic=False, source_sag=None):
        self.actions = a
        self.g, self.d, self.r = marks
        self.sag = np.zeros(3) if source_sag is None else np.asarray(source_sag)
        self.approach = np.zeros(3)
        self.extension = np.zeros(3)
        self.align = np.zeros(3)
        self.dq = np.zeros(6)
        self.retry = self.extra = 0
        self.tighten = 0.0
        self.initial = None
        self.slow = False
        self.events = []
        pose = tcp(a[:, :6], length)
        start = max(1, self.g - 300)
        self.dmp = (
            TrackingDMP(pose[start - 1 : self.g - 25, :3, 3]) if dynamic else None
        )
        pull = pose[self.d, :3, 3] - pose[self.g, :3, 3]
        self.axis = pull / max(1e-8, np.linalg.norm(pull))

    def step(self, i, env, obs, info):
        a = self.actions[i].copy()
        g, d, r = self.g, self.d, self.r
        advance = True
        fruit = info["fruit_pose"][:3]
        offset = fruit - obs["tcp_pose"][:3]
        if max(1, g - 300) <= i < g - 25 and not info["ever_grasped"]:
            err = limit(fruit - env.fruit["position"] - self.sag, 0.01)
            # Account for static sag without following the fingers into contact.
            if self.dmp:
                self.approach = limit(self.dmp.step(err), 0.01) * smooth(
                    (i - g + 300) / 150
                )
            elif i % 10 == 0:
                self.approach = 0.8 * self.approach + 0.2 * err
        if i == min(g + 30, d) and not info["ever_grasped"]:
            if self.retry >= 80:
                raise ValueError("grasp")
            k = self.retry % 40
            if k == 0:
                self.events.append([i, "regrasp"])
                self.shift = limit(offset, 0.003)
            if 10 <= k < 30:
                self.approach = limit(self.approach + self.shift / 20, 0.01)
            a[6] = min(0.1, a[6] + 0.012 * np.sin(np.pi * k / 40) ** 2)
            self.retry += 1
            advance = False
        if i == d + 15 and not info["detached"]:
            if not info["grasped"] or self.extra >= 60:
                raise ValueError("detach")
            if self.extra % 20 == 0:
                self.events.append([i, "extend"])
            self.extension += self.axis * 0.00015
            self.extra += 1
            advance = False
        if info["detached"] and i < r - 25:
            if self.initial is None:
                self.initial = np.linalg.norm(offset)
            slip = np.linalg.norm(offset) - self.initial
            if np.linalg.norm(offset) > 0.06:
                raise ValueError("early_drop")
            if slip > 0.005:
                if self.tighten == 0:
                    self.events.append([i, "slip"])
                self.tighten = min(0.002, self.tighten + 0.0001)
                self.slow = not self.slow
                advance = not self.slow
        if r - 120 <= i < r - 25 and i % 5 == 0:
            delta = np.subtract(env.scene["cup"]["position"], fruit)
            delta[2] = 0
            self.align = limit(self.align + 0.16 * delta, 0.02)
        a[6] = max(0, a[6] - self.tighten * (1 - smooth((i - r + 25) / 25)))
        goal = (self.approach + self.extension) * (
            1 - smooth((i - d) / max(1, r - d - 120))
        ) + self.align
        if np.any(goal) or np.any(self.dq):
            if i % 3 == 0 or not advance:
                jac = np.zeros((6, env.model.nv))
                mj.mj_jacSite(
                    env.model, env.data, jac[:3], jac[3:], env.model.site("tcp").id
                )
                j = jac[:, :6]
                desired = np.linalg.solve(j.T @ j + 0.0001 * np.eye(6), j[:3].T @ goal)
                self.dq += np.clip(desired - self.dq, -0.002, 0.002)
            a[:6] += self.dq
        return a, advance
