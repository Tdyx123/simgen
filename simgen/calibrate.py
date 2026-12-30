"""Estimate intrinsics and link6_T_camera from a stationary ChArUco board."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .data import calibration, fk, load_episode, transform


def solve(poses, objects, pixels):
    err, K, D, rvec, tvec = cv2.calibrateCamera(objects, pixels, (640, 480), None, None)
    # Solve AX=XB for all relative pairs. Some OpenCV builds omit calibrateHandEye.
    camera_board = transform(
        Rotation.from_rotvec(np.array(rvec).reshape(-1, 3)).as_matrix(),
        np.array(tvec).reshape(-1, 3),
    )
    i, j = np.triu_indices(len(poses), 1)
    A = np.linalg.inv(poses)[i] @ poses[j]
    B = camera_board[i] @ np.linalg.inv(camera_board)[j]
    a = Rotation.from_matrix(A[:, :3, :3]).as_rotvec()
    b = Rotation.from_matrix(B[:, :3, :3]).as_rotvec()
    if np.linalg.svd(a, compute_uv=False)[1] < 0.1:
        raise ValueError("Need rotation about at least two axes")
    R = Rotation.align_vectors(a, b)[0].as_matrix()
    lhs = (A[:, :3, :3] - np.eye(3)).reshape(-1, 3)
    rhs = (B[:, :3, 3] @ R.T - A[:, :3, 3]).ravel()
    t = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    if (
        not np.isfinite(R).all()
        or abs(np.linalg.det(R) - 1) > 0.001
        or np.linalg.norm(t) > 0.5
    ):
        raise ValueError(
            "Degenerate hand-eye solution; use rotations about multiple axes"
        )
    hand_eye = transform(R, t.ravel())
    boards = poses @ hand_eye @ camera_board
    spread = np.linalg.norm(
        boards[:, :3, 3] - np.median(boards[:, :3, 3], axis=0), axis=1
    )
    return dict(
        K=K.tolist(),
        D=D.ravel().tolist(),
        hand_eye=hand_eye.tolist(),
        rms_px=float(err),
        board_spread_m=float(np.median(spread)),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--squares", type=int, nargs=2, default=(7, 5))
    p.add_argument("--square", type=float, default=0.03)
    p.add_argument("--marker", type=float, default=0.022)
    p.add_argument("--offset", type=float, default=0.0)
    p.add_argument("--stride", type=int, default=15)
    args = p.parse_args()
    cal = calibration()
    cal["offset"] = args.offset
    tr = load_episode(args.dataset, cal)
    board = cv2.aruco.CharucoBoard(
        tuple(args.squares),
        args.square,
        args.marker,
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
    )
    detector = cv2.aruco.CharucoDetector(board)
    cap = cv2.VideoCapture(str(args.dataset / "video.mp4"))
    poses, objects, pixels = [], [], []
    for i, a in enumerate(tr["video_actions"]):
        if not cap.grab():
            break
        if i % args.stride:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        corners, ids, *_ = detector.detectBoard(frame)
        if ids is None or len(ids) < 8:
            continue
        pose = fk(a[:6])
        if any(np.linalg.norm(pose[:3] - other[:3]) < 0.04 for other in poses):
            continue
        obj, img = board.matchImagePoints(corners, ids)
        poses.append(pose)
        objects.append(obj)
        pixels.append(img)
    cap.release()
    if len(poses) < 10:
        raise ValueError("Need at least 10 distinct board views")
    results = solve(np.array(poses), objects, pixels)
    cal.update(results)
    cal["calibrated"] = results["rms_px"] <= 2 and results["board_spread_m"] <= 0.01
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(cal))
    print(len(poses), "views", results)
    if not cal["calibrated"]:
        raise ValueError(
            "Calibration outside tolerance. Check board geometry and time offset."
        )


if __name__ == "__main__":
    main()
