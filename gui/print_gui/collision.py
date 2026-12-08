"""Quick collision check along a reach result: the arm and tool against the work table and the part printed so far.

No ROS, no Qt, no meshes. It is an estimate for comparing placements, not the MoveIt check:
  * arm links are capsules along the joint-origin segments (one radius for all links; the base tower and everything past
    the last arm joint are left out),
  * the tool is a nozzle capsule (tip at the path point, flat end approximated by a sphere resting on the tip) and a
    thicker body from the nozzle to the last arm link,
  * the table is its box, the printed part is a set of small boxes along the deposit points of all layers BELOW the
    point's layer (the current layer is what the nozzle is printing, so it is not an obstacle).
Self-collision, cables, the extruder hardware and the gripper fingers of the simulation are not modelled.
"""
from dataclasses import dataclass

import numpy as np

from print_gui import homes

NONE, TABLE, PART, BOTH, BLOCKED = 0, 1, 2, 3, 4          # BLOCKED: set by the MoveIt check (fullcheck.py)
KIND_TEXT = {NONE: "free", TABLE: "table", PART: "printed part", BOTH: "table and printed part",
             BLOCKED: "obstacles (MoveIt found no collision-free IK)"}


@dataclass
class Params:
    link_radius: float = 0.06       # m, every arm link
    body_radius: float = 0.04       # m, tool body between nozzle and last arm link
    nozzle_radius: float = 0.008    # m
    nozzle_length: float = 0.05     # m, from the tip upwards
    margin: float = 0.0005          # m, required clearance; below it counts as a collision
    sample_step: float = 0.02       # m, spacing of the points checked along a capsule
    cell: float = 0.006             # m, downsampling of the printed deposit points


def _descendants(model, link):
    out, stack = {link}, [link]
    while stack:
        for j in model.by_parent.get(stack.pop(), []):
            if j.child not in out:
                out.add(j.child)
                stack.append(j.child)
    return out


def arm_segments(model, chain):
    """[(parent link, child link)] of the arm that is checked as capsules: moving joints up to the last arm joint, without
    the static base and its first tower (Setup warns about those) and without anything at or beyond the wrist link."""
    last = max(i for i, j in enumerate(chain.seq) if j.name in chain.index)
    wrist = chain.seq[last].child
    beyond = _descendants(model, wrist)
    static = homes._static_links(model)
    tower = {j.name for lk in static for j in model.by_parent.get(lk, []) if j.type != "fixed"}
    segs = []
    for j in model.joints.values():
        if j.child in static or j.name in tower or j.child in beyond:
            continue
        segs.append((j.parent, j.child))
    return segs, wrist


def _along(a, b, step):
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
    return a + (b - a) * (np.arange(n + 1) / n)[:, None]


def printed_cloud(contract, T_world_part, p, bead_w, layer_h):
    """(points world, layers) of the downsampled deposit points sorted by layer, and the box half sizes (xy, z)."""
    dep = contract.deposit if hasattr(contract, "deposit") else np.ones(len(contract), bool)
    pos = np.asarray(contract.position)[dep]
    layer = np.asarray(contract.layer)[dep]
    if len(pos) == 0:
        return np.zeros((0, 3)), np.zeros(0, int), 0.0, 0.0
    T = np.asarray(T_world_part, float)
    w = (T @ np.c_[pos, np.ones(len(pos))].T).T[:, :3]
    key = np.c_[np.floor(w / p.cell).astype(int), layer]
    _, first = np.unique(key, axis=0, return_index=True)
    w, layer = w[first], layer[first]
    order = np.argsort(layer, kind="stable")
    return w[order], layer[order], bead_w / 2.0 + p.cell / 2.0, layer_h / 2.0


def box_clearance(samples, cloud, rxy, rz):
    """Distance from each sample point to the nearest cloud box (half sizes rxy, rxy, rz); inf for an empty cloud."""
    if len(cloud) == 0 or len(samples) == 0:
        return np.full(len(samples), np.inf), np.zeros(len(samples), int)
    best = np.full(len(samples), np.inf)
    arg = np.zeros(len(samples), int)
    half = np.array([rxy, rxy, rz])
    for s in range(0, len(cloud), 4000):
        c = cloud[s:s + 4000]
        d = np.maximum(np.abs(samples[:, None, :] - c[None, :, :]) - half, 0.0)
        dist = np.linalg.norm(d, axis=2)
        k = dist.argmin(axis=1)
        m = dist[np.arange(len(samples)), k]
        better = m < best
        best[better], arg[better] = m[better], k[better] + s
    return best, arg


class ArmShapes:
    """The collision capsules of an arm for given joint values: [(a, b, radius, label, group)], group = link | body | nozzle."""

    def __init__(self, model, chain):
        self.model, self.chain = model, chain
        self.segs, self.wrist = arm_segments(model, chain)

    def capsules(self, q, p):
        """q: dict joint -> value (missing = 0). World frame = the robot base frame."""
        T = self.model.fk(q)
        out = []
        for a, b in self.segs:
            if a in T and b in T:
                pa, pb = T[a][:3, 3], T[b][:3, 3]
                if np.linalg.norm(pb - pa) > 1e-4:
                    out.append((pa, pb, p.link_radius, b, "link"))
        tip = T[self.chain.seq[-1].child]
        pt, up = tip[:3, 3], -tip[:3, 2]                     # the tool z axis points at the work; up runs towards the flange
        rn = p.nozzle_radius
        n0, n1 = pt + up * rn, pt + up * max(p.nozzle_length, rn)
        out.append((n0, n1, rn, "nozzle", "nozzle"))
        wrist = T[self.wrist][:3, 3]
        if np.linalg.norm(wrist - n1) > 0.01:
            out.append((n1, wrist, p.body_radius, "tool body", "body"))
        return out


class CollisionRun:
    """Incremental run over a finished (or still filling) ReachRun: call step(budget_s) until it returns True."""

    def __init__(self, reach_run, model, bench, params=None):
        self.reach = reach_run
        self.model, self.bench = model, bench
        self.p = params or Params()
        self.chain = reach_run.chain
        self.shapes = ArmShapes(model, self.chain)
        c = reach_run.contract
        meta = getattr(c, "meta", {}) or {}
        self.layer_h = float(meta.get("layer_height_m", 0.003))
        self.bead_w = float(meta.get("bead_width_m", 0.006))
        self.cloud, self.cloud_layer, self.rxy, self.rz = printed_cloud(c, reach_run.T, self.p, self.bead_w, self.layer_h)
        n = reach_run.total
        self.layers = np.asarray(c.layer)[reach_run.idx]
        self.table_clr = np.full(n, np.nan)
        self.part_clr = np.full(n, np.nan)
        self.kind = np.zeros(n, np.int8)
        self.where = [""] * n
        self.hit = np.full((n, 3), np.nan)
        self.k = 0

    @property
    def total(self):
        return self.reach.total

    @property
    def coll(self):
        return self.kind != NONE

    def _samples(self, q):
        """(points, radii, labels) of the arm and tool for the joint values q (array in chain order)."""
        qd = dict(zip(self.chain.names, [float(v) for v in q]))
        pts, rad, lab = [], [], []
        for a, b, r, label, _g in self.shapes.capsules(qd, self.p):
            s = _along(a, b, self.p.sample_step)
            pts.append(s)
            rad.append(np.full(len(s), r))
            lab.extend([label] * len(s))
        return np.vstack(pts), np.concatenate(rad), lab

    def check_pose(self, q, layer):
        """(table clearance, part clearance, label, position) of the closest approach for one pose, metres."""
        pts, rad, lab = self._samples(q)
        t = homes.box_distance(pts, self.bench) - rad
        nb = int(np.searchsorted(self.cloud_layer, layer, side="left"))
        d, _ = box_clearance(pts, self.cloud[:nb], self.rxy, self.rz)
        pc = d - rad
        it, ip = int(np.argmin(t)), int(np.argmin(pc))
        return float(t[it]), float(pc[ip]), (lab[it], pts[it]), (lab[ip], pts[ip])

    def step(self, budget_s=0.03):
        import time
        t0 = time.perf_counter()
        r = self.reach
        while self.k < min(self.total, r.k) and time.perf_counter() - t0 < budget_s:
            i = self.k
            if r.ok[i]:
                tc, pc, (tl, tp), (pl, pp) = self.check_pose(r.q[i], self.layers[i])
                self.table_clr[i], self.part_clr[i] = tc, pc
                kind = (TABLE if tc < self.p.margin else 0) | (PART if pc < self.p.margin else 0)
                self.kind[i] = kind
                if kind & PART and (pc <= tc or not kind & TABLE):
                    self.where[i], self.hit[i] = pl, pp
                elif kind & TABLE:
                    self.where[i], self.hit[i] = tl, tp
            self.k += 1
        return self.k >= self.total

    def summary(self):
        r = self.reach
        done = np.arange(self.total) < self.k
        rows = []
        for layer in sorted(set(self.layers.tolist())):
            s = (self.layers == layer) & done
            rows.append((int(layer), int(s.sum()), int((~r.ok & s).sum()),
                         int(((self.kind & TABLE) > 0)[s].sum()), int(((self.kind & PART) > 0)[s].sum())))
        bad = np.where(self.coll & done)[0]
        first = None
        if len(bad):
            i = int(bad[0])
            first = dict(i=i, point=int(r.idx[i]), layer=int(self.layers[i]), kind=int(self.kind[i]), where=self.where[i])
        ok = done & r.ok
        return dict(points=int(self.k), unreachable=int((done & ~r.ok).sum()), colliding=int((self.coll & done).sum()),
                    table=int(((self.kind & TABLE) > 0)[done].sum()), part=int(((self.kind & PART) > 0)[done].sum()),
                    min_table=float(np.nanmin(self.table_clr[ok])) if ok.any() else float("nan"),
                    min_part=float(np.nanmin(self.part_clr[ok][np.isfinite(self.part_clr[ok])]))
                    if np.isfinite(self.part_clr[ok]).any() else float("nan"),
                    first=first, rows=rows)
