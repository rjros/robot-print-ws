"""Arc-length sampler: contract path -> time-indexed reference P(s(t)).

Pure numpy + ruckig, no ROS. Pipeline per path (one continuous deposit run):

  0. closed paths: choose the seam (start) by `seam_policy`: keep | nearest_prev (nearest to where the
     previous path ended, a corner wins if close) | guide (nearest to an XY point)
  1. corners: vertices whose turn angle exceeds `corner_angle_deg` are rounded so the tip passes
     within `corner_d` of the vertex (d = 0 keeps the exact corner); closed loops are rounded cyclically
  2. resample by distance (`ds`), position linear, orientation nlerp
  3. curvature along the path -> speed limit v <= sqrt(a_lat / kappa)
  4. sections: split at straight/curved changes, then at `section_max_len`
  5. boundary speeds between sections (forward/backward pass with the acceleration limit)
  6. Ruckig per section (jerk limited), sampled every `dt`

Units: metres, seconds. Frame: same as the contract (part).
"""
import argparse
import json
import math
from dataclasses import asdict, dataclass

import numpy as np
from ruckig import InputParameter, Result, Ruckig, Trajectory


@dataclass
class SamplerParams:
    ds: float = 0.002               # m, resample spacing
    dt: float = 0.01                # s, output tick
    v_max: float = 0.025            # m/s, process speed along the path
    a_max: float = 0.05             # m/s^2, along the path
    j_max: float = 0.5              # m/s^3
    a_lat: float = 0.02             # m/s^2, lateral acceleration limit (sets curve and corner speed)
    corner_angle_deg: float = 25.0  # turn angle above which a vertex is a corner
    corner_d: float = 0.002         # m, corner rounding distance (0 = keep exact corner)
    section_max_len: float = 0.3    # m, maximum section length
    straight_radius: float = 0.5    # m, radius above which a run counts as straight
    curv_window: float = 0.02       # m, smoothing window for curvature
    min_section_len: float = 0.01   # m, shorter sections are merged into a neighbour
    closed_tol: float = 1e-6        # m, first/last point closer than this = closed path
    sharp_corner_speed: float = 0.005  # m/s, speed at an exact (unrounded) corner
    seam_policy: str = "nearest_prev"  # closed paths: keep | nearest_prev | guide
    seam_guide: tuple = (0.0, 0.0, 0.0)  # x, y (part frame, m) used by seam_policy "guide"
    seam_corner_pref: float = 0.005  # m, a corner this much farther than the nearest vertex still wins


# ---------------------------------------------------------------- geometry helpers

def _cum(P):
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def _interp(P, Q, s, sq):
    idx = np.clip(np.searchsorted(s, sq, side="right") - 1, 0, len(s) - 2)
    den = s[idx + 1] - s[idx]
    den[den == 0] = 1.0
    t = np.clip((sq - s[idx]) / den, 0.0, 1.0)[:, None]
    pos = P[idx] * (1 - t) + P[idx + 1] * t
    q = Q[idx] * (1 - t) + Q[idx + 1] * t
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return pos, q


def _prepare(P, Q):
    """Drop repeated points, make quaternions sign-continuous."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float).copy()
    keep = np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9])
    P, Q = P[keep], Q[keep]
    for i in range(1, len(Q)):
        if np.dot(Q[i], Q[i - 1]) < 0:
            Q[i] = -Q[i]
    return P, Q


def _rodrigues(v, axis, ang):
    return (v * math.cos(ang) + np.cross(axis, v) * math.sin(ang)
            + axis * np.dot(axis, v) * (1 - math.cos(ang)))


def _cyclic_turns(P):
    a = P - np.roll(P, 1, axis=0)
    b = np.roll(P, -1, axis=0) - P
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    c = np.sum(a * b, axis=1) / (na * nb)
    return np.arccos(np.clip(c, -1, 1))


# ---------------------------------------------------------------- corner rounding

def _round_corners(P, Q, p):
    """Replace each corner by a fillet so the tip passes within d of the vertex.
    Returns points, quaternions, known curvature per point (1/r on fillets, else 0), arc-length key
    of each point along the input polyline, info."""
    n = len(P)
    s0 = _cum(P)
    e = np.diff(P, axis=0)
    Ls = np.linalg.norm(e, axis=1)
    u = e / Ls[:, None]
    turn = np.zeros(n)
    turn[1:-1] = np.arccos(np.clip(np.sum(u[:-1] * u[1:], axis=1), -1, 1))
    thr = math.radians(p.corner_angle_deg)
    all_corners = [i for i in range(1, n - 1) if turn[i] > thr]
    max_round = math.radians(150.0)
    rounded = [i for i in all_corners if turn[i] < max_round] if p.corner_d > 0 else []

    items = []       # (key, pos, quat, kappa)
    removed = np.zeros(n, bool)
    devs, radii = [], []
    for i in rounded:
        k = all_corners.index(i)
        s_prev = s0[all_corners[k - 1]] if k > 0 else 0.0
        s_next = s0[all_corners[k + 1]] if k + 1 < len(all_corners) else s0[-1]
        t_cap = 0.5 * min(s0[i] - s_prev, s_next - s0[i])
        th = turn[i]
        half = (math.pi - th) / 2.0
        r = p.corner_d / (1.0 / math.sin(half) - 1.0)
        t = r / math.tan(half)
        if t > t_cap:
            t = t_cap
            r = t * math.tan(half)
        if t < 1e-6:
            continue
        ein, eout = u[i - 1], u[i]
        T1 = P[i] - ein * t
        b = eout - ein
        b /= np.linalg.norm(b)
        C = P[i] + b * (r / math.sin(half))
        axis = np.cross(ein, eout)
        axis /= np.linalg.norm(axis)
        v0 = T1 - C
        na = max(2, int(math.ceil(th / math.radians(10.0))), int(math.ceil(r * th / p.ds)))
        keys = np.array([s0[i] - t + 2.0 * t * j / na for j in range(na + 1)])
        qs = _interp(P, Q, s0, keys)[1]
        for j in range(na + 1):
            items.append((keys[j], C + _rodrigues(v0, axis, th * j / na), qs[j], 1.0 / r))
        removed |= np.abs(s0 - s0[i]) < t - 1e-12
        devs.append(r * (1.0 / math.sin(half) - 1.0))
        radii.append(r)
    for j in range(n):
        if not removed[j]:
            items.append((s0[j], P[j], Q[j], 0.0))
    items.sort(key=lambda it: it[0])
    Pn = np.array([it[1] for it in items])
    Qn = np.array([it[2] for it in items])
    Kn = np.array([it[3] for it in items])
    keys_out = np.array([it[0] for it in items])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(Pn, axis=0), axis=1) > 1e-9])
    info = dict(n_corners=len(all_corners), n_rounded=len(radii),
                corner_dev_max=max(devs) if devs else 0.0,
                corner_radius_min=min(radii) if radii else None)
    return Pn[keep], Qn[keep], Kn[keep], keys_out[keep], info


# ---------------------------------------------------------------- sections

def _sections(kappa, s, curved, p, forced=(), arc=None):
    """Section boundaries as sample indices [i0, i1, ...] (each section = [b[k], b[k+1]])."""
    n = len(s)
    forced = set(forced)
    seg_curved = curved[:-1] | curved[1:]
    b = [0]
    for i in range(1, n - 1):
        if seg_curved[i] != seg_curved[i - 1] or i in forced:
            b.append(i)
    b.append(n - 1)
    # merge short sections into the previous one (exact corners stay boundaries)
    # The first and last boundary are kept: a closed loop starting at the apex of a fillet has a short
    # half-fillet at each end, and merging it into the neighbouring straight would cap that whole side.
    def at_fillet_edge(i):
        # a boundary next to a rounded corner stays, however short the fillet is: it is the corner speed zone
        if arc is None:
            return False
        w = arc[max(0, i - 2):i + 3]
        return bool(w.any() and not w.all())

    merged = [b[0]]
    last = len(b) - 2
    for k in range(1, len(b) - 1):
        if b[k] in forced or k == 1 or k == last or at_fillet_edge(b[k]) or s[b[k]] - s[merged[-1]] >= p.min_section_len:
            merged.append(b[k])
    if len(merged) > 1 and merged[-1] not in forced and merged[-1] != b[last] and s[b[-1]] - s[merged[-1]] < p.min_section_len:
        merged.pop()
    merged.append(b[-1])
    # split long ones into equal parts
    out = [merged[0]]
    for k in range(len(merged) - 1):
        a, c = merged[k], merged[k + 1]
        parts = max(1, int(math.ceil((s[c] - s[a]) / p.section_max_len)))
        for j in range(1, parts):
            out.append(int(round(a + (c - a) * j / parts)))
        out.append(c)
    return sorted(set(out))


# ---------------------------------------------------------------- timing

def _ruckig_section(L, v_in, v_out, v_c, p):
    inp = InputParameter(1)
    inp.current_position = [0.0]
    inp.current_velocity = [v_in]
    inp.current_acceleration = [0.0]
    inp.target_position = [L]
    inp.target_velocity = [v_out]
    inp.target_acceleration = [0.0]
    inp.max_velocity = [v_c]
    inp.min_velocity = [0.0]
    inp.max_acceleration = [p.a_max]
    inp.min_acceleration = [-p.a_max]
    inp.max_jerk = [p.j_max]
    traj = Trajectory(1)
    res = Ruckig(1).calculate(inp, traj)
    if res not in (Result.Working, Result.Finished):
        return None
    T = traj.duration
    ts = np.linspace(0.0, T, max(20, int(T / 0.005)))
    vel = np.array([traj.at_time(t)[1][0] for t in ts])
    pos_end = traj.at_time(T)[0][0]
    if vel.min() < -1e-9 or abs(pos_end - L) > 1e-6:
        return None
    return traj


def _plan_timing(s, vlim, bounds, p, caps=None):
    m = len(bounds) - 1
    L = np.array([s[bounds[k + 1]] - s[bounds[k]] for k in range(m)])
    vc = np.array([float(np.min(vlim[bounds[k]:bounds[k + 1] + 1])) for k in range(m)])
    vb = np.zeros(m + 1)
    for j in range(1, m):
        vb[j] = min(vc[j - 1], vc[j])
        if caps and bounds[j] in caps:
            vb[j] = min(vb[j], caps[bounds[j]])
    a_eff = 0.8 * p.a_max
    for j in range(m):
        vb[j + 1] = min(vb[j + 1], math.sqrt(vb[j] ** 2 + 2 * a_eff * L[j]))
    for j in range(m - 1, -1, -1):
        vb[j] = min(vb[j], math.sqrt(vb[j + 1] ** 2 + 2 * a_eff * L[j]))
    trajs, v_in = [], 0.0
    for k in range(m):
        tr = None
        for f in (1.0, 0.75, 0.5, 0.25, 0.0):
            v_out = vb[k + 1] * f if k < m - 1 else 0.0
            v_out = min(v_out, vc[k])
            tr = _ruckig_section(L[k], v_in, v_out, vc[k], p)
            if tr is not None:
                break
        if tr is None:
            raise RuntimeError(f"no feasible timing for section {k}: L={L[k]:.4f} v_in={v_in:.4f}")
        trajs.append(tr)
        v_in = v_out
    return trajs, vc, vb


# ---------------------------------------------------------------- seam

def _choose_start(Pc, flags, ref, p):
    """Index of the vertex a closed path should start at. ref = XY target, None keeps the original start.
    The nearest vertex wins, unless a corner is within `seam_corner_pref` of it (a corner hides the seam)."""
    if ref is None or p.seam_policy == "keep":
        return 0
    d = np.linalg.norm(Pc[:, :2] - ref[None, :], axis=1)
    i = int(np.argmin(d))
    if flags.any():
        dc = np.where(flags, d, np.inf)
        j = int(np.argmin(dc))
        if dc[j] <= d[i] + p.seam_corner_pref:
            return j
    return i


# ---------------------------------------------------------------- main entry

def sample_path(P, Q, params=None, prev_end=None):
    """P (N,3) metres, Q (N,4) xyzw. prev_end: where the previous path ended (seam policy nearest_prev).
    Returns (refs dict, info dict)."""
    p = params or SamplerParams()
    P, Q = _prepare(P, Q)
    if len(P) < 2:
        raise ValueError("path needs at least two distinct points")
    closed = len(P) > 3 and np.linalg.norm(P[0] - P[-1]) < p.closed_tol
    seam_shifted = False
    if closed:
        # closed loop: pick the seam, then round corners cyclically (3 copies, keep the middle one)
        Pc, Qc = P[:-1], Q[:-1]
        turns = _cyclic_turns(Pc)
        flags = turns > math.radians(p.corner_angle_deg)
        ref = None
        if p.seam_policy == "nearest_prev" and prev_end is not None:
            ref = np.asarray(prev_end, float)[:2]
        elif p.seam_policy == "guide":
            ref = np.asarray(p.seam_guide, float)[:2]
        r0 = _choose_start(Pc, flags, ref, p)
        seam_shifted = r0 != 0
        Pc, Qc = np.roll(Pc, -r0, axis=0), np.roll(Qc, -r0, axis=0)
        loop_len = float(_cum(np.vstack([Pc, Pc[:1]]))[-1])
        ext_P = np.vstack([Pc, Pc, Pc, Pc[:1]])
        ext_Q = np.vstack([Qc, Qc, Qc, Qc[:1]])
        Pn, Qn, Kn, keys, info = _round_corners(ext_P, ext_Q, p)
        mid = (keys >= loop_len - 1e-9) & (keys < 2 * loop_len - 1e-9)
        Pn, Qn, Kn = Pn[mid], Qn[mid], Kn[mid]
        Pn, Qn, Kn = np.vstack([Pn, Pn[:1]]), np.vstack([Qn, Qn[:1]]), np.append(Kn, Kn[0])
        info["n_corners"] = int(flags.sum())
        info["n_rounded"] = int((turns[flags] < math.radians(150.0)).sum()) if p.corner_d > 0 else 0
    else:
        Pn, Qn, Kn, _, info = _round_corners(P, Q, p)
    s1 = _cum(Pn)
    total = float(s1[-1])
    e1 = np.diff(Pn, axis=0)
    u1 = e1 / np.linalg.norm(e1, axis=1)[:, None]
    turn1 = np.zeros(len(Pn))
    if len(Pn) > 2:
        turn1[1:-1] = np.arccos(np.clip(np.sum(u1[:-1] * u1[1:], axis=1), -1, 1))
    sharp = [i for i in range(1, len(Pn) - 1) if turn1[i] > math.radians(p.corner_angle_deg)]
    brk = [0.0] + [float(s1[i]) for i in sharp] + [total]
    parts, forced = [], []
    for a, b in zip(brk[:-1], brk[1:]):
        m = max(1, int(math.ceil((b - a) / p.ds)))
        parts.append(np.linspace(a, b, m + 1)[:-1])
        forced.append(sum(len(x) for x in parts))
    sq = np.concatenate(parts + [np.array([total])])
    forced = forced[:-1]                      # sample index of each exact corner
    pos, quat = _interp(Pn, Qn, s1, sq)
    idx = np.clip(np.searchsorted(s1, sq, side="right") - 1, 0, len(s1) - 2)
    k_known = np.minimum(Kn[idx], Kn[idx + 1])
    arc = k_known > 0

    # curvature from turn angle, smoothed, exact on fillets
    seg = np.diff(pos, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    uu = seg / seg_len[:, None]
    kap = np.zeros(len(pos))
    if len(pos) > 2:
        turn = np.arccos(np.clip(np.sum(uu[:-1] * uu[1:], axis=1), -1, 1))
        kap[1:-1] = turn / (0.5 * (seg_len[:-1] + seg_len[1:]))
    near = arc.copy()                          # fillet samples and their neighbours: the tangent-join kinks
    for sh in (1, 2):                          # there would smear 'curved' onto the straights when smoothed
        near[sh:] |= arc[:-sh]
        near[:-sh] |= arc[sh:]
    kap[near] = 0.0
    for i in forced:
        kap[i] = 0.0
    w = max(1, int(round(p.curv_window / max(float(np.mean(seg_len)), 1e-9))))
    if w > 1:
        pad = np.pad(kap, (w // 2, w - 1 - w // 2), mode="edge")
        kap = np.convolve(pad, np.ones(w) / w, mode="valid")
    kap[arc] = k_known[arc]
    curved = (kap > 1.0 / p.straight_radius) | arc

    vlim = np.minimum(p.v_max, np.sqrt(p.a_lat / np.maximum(kap, 1e-9)))
    bounds = _sections(kap, sq, curved, p, forced, arc)
    caps = {i: p.sharp_corner_speed for i in forced}
    trajs, vc, vb = _plan_timing(sq, vlim, bounds, p, caps)

    durs = np.array([tr.duration for tr in trajs])
    cum_t = np.concatenate([[0.0], np.cumsum(durs)])
    T = float(cum_t[-1])
    ticks = np.arange(0.0, T, p.dt)
    ticks = np.append(ticks, T)
    sec = np.clip(np.searchsorted(cum_t, ticks, side="right") - 1, 0, len(trajs) - 1)
    s_t = np.zeros(len(ticks))
    v_t = np.zeros(len(ticks))
    a_t = np.zeros(len(ticks))
    for i, (t, k) in enumerate(zip(ticks, sec)):
        pp, vv, aa = trajs[k].at_time(min(t - cum_t[k], durs[k]))
        s_t[i] = sq[bounds[k]] + pp[0]
        v_t[i], a_t[i] = vv[0], aa[0]
    ref_pos, ref_q = _interp(pos, quat, sq, np.clip(s_t, 0.0, total))
    refs = dict(t=ticks, s=s_t, pos=ref_pos, quat=ref_q, vel=v_t, acc=a_t, section=sec,
                deposit=ticks > 0.0)
    info.update(length=total, duration=T, n_ticks=len(ticks), n_sections=len(trajs),
                closed=bool(closed), seam_shifted=seam_shifted, start=[float(x) for x in ref_pos[0]],
                v_peak=float(v_t.max()), v_mean=total / T if T > 0 else 0.0,
                kappa_max=float(kap.max()),
                section_bounds_m=[float(sq[b]) for b in bounds],
                section_speed_limit=[float(x) for x in vc])
    return refs, info


# ---------------------------------------------------------------- contract I/O + CLI

def load_paths(contract):
    """Group contract points by (layer, path), file order kept."""
    paths, key, cur = [], None, None
    for pt in contract["points"]:
        k = (pt["layer"], pt["path"])
        if k != key:
            cur = dict(layer=k[0], path=k[1], P=[], Q=[], speed=[])
            paths.append(cur)
            key = k
        cur["P"].append(pt["position"])
        cur["Q"].append(pt["quaternion"])
        cur["speed"].append(pt.get("speed", 0.0))
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description="Contract JSON -> time-indexed reference (npz + report)")
    ap.add_argument("contract")
    ap.add_argument("--out", default="/tmp/print_refs.npz")
    ap.add_argument("--report", default="/tmp/print_sampler_report.json")
    ap.add_argument("--layers", default="", help="e.g. 1:4 (start:stop, python slice on layer index)")
    d = SamplerParams()
    floats = [k for k, v in asdict(d).items() if isinstance(v, float)]
    for name in floats:
        ap.add_argument("--" + name.replace("_", "-"), type=float, default=None, help=f"default {getattr(d, name)}")
    ap.add_argument("--seam-policy", choices=["keep", "nearest_prev", "guide"], default=None)
    ap.add_argument("--seam-guide", type=float, nargs=2, default=None, metavar=("X", "Y"))
    a = ap.parse_args(argv)

    with open(a.contract) as f:
        contract = json.load(f)
    p = SamplerParams()
    for name in floats:
        v = getattr(a, name)
        if v is not None:
            setattr(p, name, v)
    if a.seam_policy:
        p.seam_policy = a.seam_policy
    if a.seam_guide:
        p.seam_guide = (a.seam_guide[0], a.seam_guide[1], 0.0)
    if a.contract and getattr(a, "v_max") is None:
        speeds = [pt["speed"] for pt in contract["points"] if pt.get("speed")]
        if speeds:
            p.v_max = float(np.median(speeds))
    lo, hi = (None, None)
    if a.layers:
        lo, hi = [int(x) if x else None for x in a.layers.split(":")]

    out = {k: [] for k in ("t", "s", "pos", "quat", "vel", "acc", "section", "deposit", "layer", "path")}
    report = dict(params=asdict(p), paths=[])
    prev_end = None
    for pa in load_paths(contract):
        if (lo is not None and pa["layer"] < lo) or (hi is not None and pa["layer"] >= hi):
            continue
        refs, info = sample_path(pa["P"], pa["Q"], p, prev_end=prev_end)
        prev_end = refs["pos"][-1]
        n = len(refs["t"])
        for k in ("t", "s", "pos", "quat", "vel", "acc", "section", "deposit"):
            out[k].append(refs[k])
        out["layer"].append(np.full(n, pa["layer"]))
        out["path"].append(np.full(n, pa["path"]))
        info.update(layer=pa["layer"], path=pa["path"])
        report["paths"].append(info)
        print(f"layer {pa['layer']:>3} path {pa['path']}: L={info['length']:.3f} m  T={info['duration']:.1f} s  "
              f"corners={info['n_corners']} sections={info['n_sections']} "
              f"v_peak={info['v_peak']*1000:.1f} mm/s  start=({info['start'][0]*1000:.0f},{info['start'][1]*1000:.0f}) mm")
    np.savez(a.out, **{k: np.concatenate(v) for k, v in out.items()})
    with open(a.report, "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {a.out} and {a.report}")


if __name__ == "__main__":
    main()
