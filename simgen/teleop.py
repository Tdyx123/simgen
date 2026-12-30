"""Keyboard joint control with independent wrist and external cameras."""

import argparse

import cv2
import numpy as np

from .environment import StrawberryEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--controller", choices=["keyboard"], default="keyboard")
    p.add_argument("--target", help="Fruit ID (Tab cycles targets and resets)")
    args = p.parse_args()
    env = StrawberryEnv(args.scene)
    targets = list(env.fruits)
    target = args.target or env.target
    env.reset(options={"target": target})
    a = np.array(env.scene["initial_action"])
    try:
        while True:
            for _ in range(4):
                _, _, _, _, info = env.step(a)
            view = np.hstack([env.render("front"), env.render()])[:, :, ::-1].copy()
            status = (
                target
                + "  "
                + "  ".join(
                    k for k in ["grasped", "detached", "in_cup", "success"] if info[k]
                )
            )
            cv2.putText(
                view,
                "123456 + / qwerty -   [ ] grip   space reset   Esc quit   " + status,
                (8, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (25, 220, 255),
                2,
            )
            cv2.imshow("SimGen", view)
            key = cv2.waitKey(20) & 255
            if key == 27:
                break
            if key in (9, 32):
                if key == 9:
                    target = targets[(targets.index(target) + 1) % len(targets)]
                env.reset(options={"target": target})
                a = np.array(env.scene["initial_action"])
            for keys, sign in [("123456]", 1), ("qwerty[", -1)]:
                if chr(key) in keys:
                    j = keys.index(chr(key))
                    a[j] += sign * (0.002 if j == 6 else 0.01)
            a = np.clip(a, env.action_space.low, env.action_space.high)
    finally:
        env.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
