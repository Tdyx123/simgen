"""Historical baseline for ablation scripts only."""

import numpy as np
from .association import associate
from .vision import fit_object


def infer_scene(tr, cal, ev, obs, episode, dense=None):
    tcp = tr["tcp"]
    close, release = ev["close"], ev["release"]
    warnings = []
    if cal.get("source") == "targetless":
        warnings.append("Targetless estimate. Absolute metric accuracy unverified.")
        if not cal["calibrated"]:
            warnings.append(
                "Calibration validation incomplete or failed. Experimental scene."
            )
        elif not cal.get("robot_mask", False):
            warnings.append("Gripper silhouette unverified. Robot masking disabled.")
    elif not cal["calibrated"]:
        warnings.append("Nominal camera prior. No measured hand-eye calibration.")
    if close is None:
        close = int(np.argmin(tr["video_actions"][:, 6]))
        warnings.append("No complete closing/opening pair. Target is uncertain.")
    if release is None:
        warnings.append(
            "No opening detected after the grasp. Cup starts from template location."
        )
    fruit = tcp[close].copy()
    cup = tcp[release].copy() if release is not None else fruit + [-0.17, 0, 0]
    if np.linalg.norm(cup[:2] - fruit[:2]) < 0.115:
        cup = fruit + [-0.17, 0, 0]
        warnings.append("No reliable transport. Using template cup location.")
    z = cal["table_z"] if cal["table_z"] is not None else float(fruit[2] - 0.165)
    cup[2] = z + cal["cup_height"] / 2
    pot = fruit + [0.015, -cal["pot_radius"] - 0.028, 0]
    pot[2] = z + cal["pot_height"] / 2
    results = {}
    for kind, seed, radius, end, bound in [
        (
            "fruit",
            fruit,
            cal["fruit_radius"],
            close,
            # Cross-validation checks image consistency, not absolute TCP accuracy.
            0.012 if cal["calibrated"] and cal.get("source") != "targetless" else 0.004,
        ),
        ("pot", pot, cal["pot_radius"], close, 0.05),
        ("cup", cup, cal["cup_radius"], len(tcp), 0.04),
    ]:
        pos, stats = fit_object(
            obs, tr["poses"], cal["K"], kind, seed, radius, end, bound
        )
        results[kind] = stats
        if kind == "fruit":
            fruit[:] = pos
        else:
            seed[:2] = pos[:2]
            seed[2] = z
    # Enforce clearance around the target and between both containers.
    clearance = cal["pot_radius"] + cal["fruit_radius"] + 0.009
    if np.linalg.norm(pot[:2] - fruit[:2]) < clearance:
        pot[1] = fruit[1] - clearance
    if (
        np.linalg.norm(pot[:2] - cup[:2])
        < cal["pot_radius"] + cal["cup_radius"] + 0.012
    ):
        cup[0] = pot[0] - cal["pot_radius"] - cal["cup_radius"] - 0.03
        warnings.append("Cup displaced to remove penetration.")
    leaves = {}
    for o in obs:
        if o["label"] == "leaves" and o["frame"] < close:
            leaves[o["frame"]] = leaves.get(o["frame"], 0) + 1
    scene = dict(
        episode=episode,
        units="m",
        calibration=cal,
        table_z=z,
        leaf_count=int(np.clip(max(leaves.values(), default=12), 6, 22)),
        pot=dict(
            position=pot.tolist(), radius=cal["pot_radius"], height=cal["pot_height"]
        ),
        cup=dict(
            position=cup.tolist(), radius=cal["cup_radius"], height=cal["cup_height"]
        ),
        fruits=[
            dict(
                id="fruit_01",
                position=fruit.tolist(),
                radius=cal["fruit_radius"],
                mass=0.02,
            )
        ],
        task=dict(target="fruit_01", destination="cup", extension=0.012, hold=0.06),
        initial_action=tr["actions"][0].tolist(),
        flex=dict(
            leaf_stiffness=0.036,
            leaf_damping=0.0035,
            stem_stiffness=2.0,
            stem_damping=0.047,
        ),
        fit=results,
        warnings=warnings,
    )
    if dense:
        from .dense import refine

        refine(scene, dense)
    associate(scene, obs, tr["poses"], close)
    return scene
