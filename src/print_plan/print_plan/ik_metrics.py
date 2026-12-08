"""Joint-space checks for a sampled print path. Pure numpy, no ROS: testable anywhere."""
import math
import xml.etree.ElementTree as ET

import numpy as np


def parse_urdf_limits(urdf_xml, names):
    """{joint name: (lower, upper, velocity)} from a URDF string. Continuous joints get +-inf,
    a missing or zero velocity limit becomes inf."""
    root = ET.fromstring(urdf_xml)
    out = {}
    for j in root.iter("joint"):
        n = j.get("name")
        if n not in names:
            continue
        lim = j.find("limit")
        if j.get("type") == "continuous" or lim is None:
            lo, hi = -math.inf, math.inf
        else:
            lo, hi = float(lim.get("lower", -math.inf)), float(lim.get("upper", math.inf))
        vel = float(lim.get("velocity", 0.0)) if lim is not None else 0.0
        out[n] = (lo, hi, vel if vel > 0 else math.inf)
    return out


def joint_metrics(t, q, lo, hi, vel_lim, jump_thr):
    """t (n,) seconds, q (n, J) radians, rows with NaN = IK failed.
    lo, hi, vel_lim: (J,) arrays. A 'jump' is a step between consecutive solved samples above jump_thr rad.
    The first sample is a seed hand-over, so a jump there is not counted."""
    t, q = np.asarray(t, float), np.asarray(q, float)
    lo, hi, vel_lim = (np.asarray(x, float) for x in (lo, hi, vel_lim))
    ok = ~np.isnan(q).any(axis=1)
    out = dict(n_samples=int(len(t)), n_fail=int((~ok).sum()),
               first_fail=int(np.argmax(~ok)) if (~ok).any() else None)
    qq, tt = q[ok], t[ok]
    if len(qq) == 0:
        return out
    margin = np.minimum(qq - lo, hi - qq)
    i, j = np.unravel_index(np.argmin(margin), margin.shape)
    out.update(limit_margin_min=float(margin.min()), limit_margin_joint=int(j), limit_margin_sample=int(i))
    if len(qq) > 1:
        dt = np.diff(tt)
        dq = np.diff(qq, axis=0)
        v = np.abs(dq) / dt[:, None]
        steps = np.abs(dq).max(axis=1)
        out.update(peak_joint_speed=[float(x) for x in v.max(axis=0)],
                   peak_speed_ratio=float((v / vel_lim).max()),
                   max_step=float(steps.max()),
                   n_jumps=int((steps > jump_thr).sum()),
                   first_jump=int(np.argmax(steps > jump_thr)) if (steps > jump_thr).any() else None)
        if len(dq) > 1:
            acc = np.abs(np.diff(dq / dt[:, None], axis=0)) / np.diff(tt)[1:, None]
            out["peak_joint_acc"] = [float(x) for x in acc.max(axis=0)]
    return out
