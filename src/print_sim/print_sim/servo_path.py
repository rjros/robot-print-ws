"""Time-indexed tool reference for the servo (stage 2b): the contract's paths sampled by print_plan's sampler, joined by lifted
travel moves, in the part frame. Pure numpy; no ROS."""
import numpy as np


def _polyline(points, speed, dt):
    """Points (n,3) traversed at constant speed, sampled every dt. The first point is included."""
    out, carry = [np.asarray(points[0], float)], 0.0
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-9:
            continue
        step = speed * dt
        s = step - carry
        while s < L:
            out.append(a + (b - a) * (s / L))
            s += step
        carry = L - (s - step)
    out.append(np.asarray(points[-1], float))
    return np.array(out)


def travel(a, b, lift, speed, dt):
    """Lift from a, move over, lower to b. Returns samples excluding the first point."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    up = a + [0.0, 0.0, lift]
    top = b + [0.0, 0.0, lift]
    return _polyline([a, up, top, b], speed, dt)[1:]


def build_timeline(contract, params, first=0, count=1, travel_speed=0.03, lift=0.01, layer_hop=False, direct_dist=0.03):
    """contract: the loaded JSON dict. params: print_plan.sampler.SamplerParams (dt, speeds, ...). Layers are taken by index in
    the sorted list of layers: `count` layers from `first` (0 = all the rest). Between paths the tool lifts by `lift`, travels over and lowers
    (a z-hop). A change to the next layer within `direct_dist` (horizontal, m) goes straight to its first point instead, unless `layer_hop`.
    Returns dict(pos (N,3), deposit (N,), layer (N,), dt, duration). pos[0] is the hover point above the first path point."""
    from print_plan import sampler
    paths = sampler.load_paths(contract)
    layers = sorted({p["layer"] for p in paths})
    keep = set(layers[first:] if count <= 0 else layers[first:first + count])
    dt = params.dt
    pos, dep, lay = [], [], []
    prev_end, prev_layer = None, None
    for pa in paths:
        if pa["layer"] not in keep:
            continue
        refs, _ = sampler.sample_path(pa["P"], pa["Q"], params, prev_end=prev_end)
        P = refs["pos"]
        if prev_end is None:
            pre = np.array([P[0] + [0.0, 0.0, lift]])
            seg = _polyline([pre[0], P[0]], travel_speed, dt)
        elif (not layer_hop and pa["layer"] != prev_layer
              and float(np.linalg.norm(np.asarray(P[0], float)[:2] - np.asarray(prev_end, float)[:2])) <= direct_dist):
            seg = _polyline([prev_end, P[0]], travel_speed, dt)[1:]        # layer change right above: no hop
            pre = np.zeros((0, 3))
        else:
            seg = travel(prev_end, P[0], lift, travel_speed, dt)
            pre = np.zeros((0, 3))
        for arr, d in ((pre, False), (seg, False), (P, True)):
            if len(arr):
                pos.append(np.asarray(arr))
                dep.append(np.full(len(arr), d))
                lay.append(np.full(len(arr), pa["layer"]))
        prev_end, prev_layer = P[-1], pa["layer"]
    if not pos:
        raise ValueError("no paths in layers %d.. (count %d)" % (first, count))
    pos = np.vstack(pos)
    return dict(pos=pos, deposit=np.concatenate(dep), layer=np.concatenate(lay), dt=dt, duration=(len(pos) - 1) * dt)


def at(tl, tau):
    """Position and velocity (part frame) at progress time tau, and the sample index."""
    n = len(tl["pos"])
    x = min(max(tau / tl["dt"], 0.0), n - 1.0)
    i = min(int(x), n - 2) if n > 1 else 0
    f = x - i
    if n == 1:
        return tl["pos"][0].copy(), np.zeros(3), 0
    p = tl["pos"][i] * (1 - f) + tl["pos"][i + 1] * f
    v = (tl["pos"][i + 1] - tl["pos"][i]) / tl["dt"] if x < n - 1 else np.zeros(3)
    return p, v, int(round(x))
