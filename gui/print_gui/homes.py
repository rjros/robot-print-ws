"""Suggest home poses that keep the arm clear of the work table. Kinematics only (no ROS, no Qt, no meshes).

Clearance = smallest distance from points along the links (joint origins and points between them) to the table box,
minus a link radius. It is an estimate for choosing a home pose, not a collision check: MoveIt still decides.
"""
import time

import numpy as np

from print_gui.reach import Chain, fixed_yaw_rotation, solve_ik

LINK_RADIUS = 0.06          # m, generous for an xArm link
MIN_CLEARANCE = 0.03        # m left after the radius
MIN_MARGIN = np.radians(10.0)


def _static_links(model):
    """Links fixed to the root (through fixed joints only), plus the first moving link's tower: their distance to the table
    does not depend on the pose, and Setup already warns about it."""
    static, stack = {model.root}, [model.root]
    while stack:
        for j in model.by_parent.get(stack.pop(), []):
            if j.type == "fixed" and j.child not in static:
                static.add(j.child)
                stack.append(j.child)
    return static


def link_points(model, q, per_link=4):
    """Points along every moving parent -> child joint segment of the arm in the world frame (static base excluded)."""
    T = model.fk(q)
    static = _static_links(model)
    first = {j.name for lk in static for j in model.by_parent.get(lk, []) if j.type != "fixed"}   # the base-to-shoulder tower
    pts = []
    for j in model.joints.values():
        if j.child in static or j.name in first:
            continue
        if j.parent in T and j.child in T:
            a, b = T[j.parent][:3, 3], T[j.child][:3, 3]
            if np.linalg.norm(b - a) > 1e-4:
                for t in np.linspace(0.0, 1.0, per_link):
                    pts.append(a + t * (b - a))
    return np.array(pts) if pts else np.zeros((0, 3))


def box_distance(points, bench):
    """Distance from points (world) to the table box; negative inside."""
    if len(points) == 0:
        return np.zeros(0)
    Tinv = np.linalg.inv(bench.T_world_table())
    p = (Tinv @ np.c_[points, np.ones(len(points))].T).T[:, :3]
    half = np.array([bench.table_length / 2.0, bench.table_width / 2.0, bench.table_height / 2.0])
    d = np.abs(p - np.array([0.0, 0.0, -bench.table_height / 2.0])) - half
    return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(np.max(d, axis=1), 0.0)


def table_clearance(model, q, bench, radius=LINK_RADIUS):
    """Smallest gap between the arm (links thickened by `radius`) and the table, metres (negative = touching)."""
    pts = link_points(model, q)
    if len(pts) == 0:
        return float("inf")
    return float(np.min(box_distance(pts, bench)) - radius)


def _entry(label, chain, model, q, bench, note):
    qd = dict(zip(chain.names, [float(v) for v in q]))
    tip = chain.fk(np.asarray(q))[:3, 3]
    return dict(label=label, q=qd, tip=[float(v) for v in tip], clearance=table_clearance(model, qd, bench),
                margin=float(chain.margin(np.asarray(q))), note=note)


def suggest(model, profile, bench, budget_s=3.0, seed=0):
    """Candidate home poses: [{label, q (dict), tip, clearance, margin, note}], best first. May be empty."""
    chain = Chain(model, profile["tip_link"], profile["joint_names"])
    rng = np.random.default_rng(seed)
    downs = [fixed_yaw_rotation(np.diag([1.0, -1.0, -1.0]), (np.cos(a), np.sin(a), 0.0))
             for a in np.radians([0.0, 90.0, 180.0, -90.0])]          # tool down; the yaw is free for a home pose
    seeds = [np.zeros(len(chain.names))] + [rng.uniform(chain.lo, chain.hi) * 0.25 for _ in range(3)]   # near-zero branches
    t0 = time.monotonic()
    out = []

    def attempt(target, tries):
        """The solution with the smallest joint angles over the tool yaws and seeds, or None."""
        best = None
        for R in downs:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, target
            for s in seeds[:tries]:
                if time.monotonic() - t0 > budget_s:
                    return None if best is None else best[1]
                q = solve_ik(chain, T, s)
                if q is not None:
                    n = float(np.linalg.norm(q))
                    if best is None or n < best[0]:
                        best = (n, q)
                    break
        return None if best is None else best[1]

    # 1. tool down above the middle of the table (a ready pose for starting a print)
    c = bench.T_world_table()[:3, 3]
    q = attempt(np.array([c[0], c[1], bench.top_z + 0.18]), 4)
    if q is not None:
        out.append(_entry("Above the table centre", chain, model, q, bench, "tool down, 180 mm above the table top"))

    # 2. tool down on a ring around the base, away from the table: the best-clearance pose found
    best = None
    for r in (0.25, 0.35):
        for ang in range(0, 360, 45):
            for z in (0.25, 0.40):
                tgt = np.array([r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang)), z])
                q = attempt(tgt, 3)
                if q is None:
                    continue
                e = _entry("Clear of the table", chain, model, q, bench, "tool down near the base, %d deg, r %.2f, z %.2f" % (ang, r, z))
                if e["clearance"] < MIN_CLEARANCE or e["margin"] < MIN_MARGIN:
                    continue
                score = min(e["clearance"], 0.20) * 3.0 + min(e["margin"], 0.8) - 0.3 * float(np.linalg.norm(list(e["q"].values())))   # prefer natural poses
                if best is None or score > best[0]:
                    best = (score, e)
    if best is not None:
        out.append(best[1])

    # 3. all zero, for reference
    out.append(_entry("All joints zero", chain, model, np.zeros(len(chain.names)), bench, "reference"))
    return out
