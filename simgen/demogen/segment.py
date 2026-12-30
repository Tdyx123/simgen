"""100 Hz time alignment, physical event boundaries and transport diagnostics."""

import numpy as np

from ..data import events, fk


def align(tr, offset):
    t = np.arange(tr["t"][0], tr["t"][-1] + 0.005, 0.01)
    a = np.column_stack([np.interp(t, tr["t"], v) for v in tr["actions"].T])
    indices = {
        k: None if i is None else int(np.argmin(abs(t - tr["video_t"][i] - offset)))
        for k, i in events(tr).items()
    }
    return t, a, indices


def tcp(q, length):
    pose = fk(q)
    pose[..., :3, 3] += length * pose[..., :3, 2]
    return pose


def phases(n, ev, release):
    # Event indices refer to post-action states. Phase labels index actions.
    g = ev.get("grasped", n)
    bounds = [
        max(0, g - 100),
        g,
        ev.get("detached", n),
        max(0, release - 10),
        ev.get("released", n),
    ]
    return np.searchsorted(np.maximum.accumulate(bounds), np.arange(n), side="right")


def assess(trace, release):
    ev = {}
    for name in ("grasped", "detached", "in_cup", "success"):
        ids = np.flatnonzero(trace[name])
        if len(ids):
            ev[name] = int(ids[0])
    n = len(trace["success"])
    d = ev.get("detached", n)
    r = n if release is None else release
    end = max(0, r - 10)
    lost = np.flatnonzero(~trace["touch"][max(d, end) :])
    if len(lost):
        ev["released"] = int(lost[0] + max(d, end))
    dist = trace["distance"][d:end]
    # A sustained complete loss of contact also rejects a catch after a short drop.
    gaps = np.diff(np.r_[False, ~trace["touch"][d:end], False].astype(int))
    gap = int((np.flatnonzero(gaps == -1) - np.flatnonzero(gaps == 1)).max(initial=0))
    drop = bool(np.any(dist > 0.06) or gap >= 4)
    held = bool(d < end < n and trace["grasped"][end - 1] and not drop)
    failure = next(
        (
            k
            for k, v in [
                ("missing_release", release is None),
                ("grasp", "grasped" not in ev),
                ("detach", "detached" not in ev),
                ("wrong_fruit", trace["wrong"].any()),
                ("collision", trace["collision"].any()),
                ("early_drop", drop),
                ("transport", held is False),
                ("release", "released" not in ev),
                ("settle", "success" not in ev or not trace["success"][-1]),
                (
                    "order",
                    not (
                        ev.get("grasped", n)
                        <= d
                        < end
                        <= ev.get("released", n)
                        <= ev.get("in_cup", -1)
                    ),
                ),
            ]
            if v
        ),
        None,
    )
    return {
        "events": ev,
        "transport": held,
        "early_drop": drop,
        "max_contact_gap_s": gap * 0.01,
        "failure": failure,
        "max_distance_m": float(dist.max(initial=0)),
    }
