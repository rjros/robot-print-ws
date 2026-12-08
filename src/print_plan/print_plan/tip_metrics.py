"""Tip speed, acceleration and jerk from a sampled tip position trace (pure numpy, no ROS)."""
import numpy as np


def _resample(t, pos, rate):
    t = np.asarray(t, float)
    pos = np.asarray(pos, float)
    keep = np.concatenate(([True], np.diff(t) > 1e-6))
    t, pos = t[keep], pos[keep]
    tu = np.arange(t[0], t[-1], 1.0 / rate)
    return tu, np.stack([np.interp(tu, t, pos[:, k]) for k in range(3)], axis=1)


def tip_metrics(t, pos, v_ref, rate=100.0, smooth=5, lo=0.2, hi=1.6):
    """Metrics over the printing part of a trace.

    The trace is resampled to `rate` Hz, smoothed with a moving average of `smooth` samples, and differentiated.
    Printing samples are those with speed between lo*v_ref and hi*v_ref (travels and idle time are excluded).
    """
    tu, p = _resample(t, pos, rate)
    dt = 1.0 / rate
    if smooth > 1:
        k = np.ones(smooth) / smooth
        p = np.stack([np.convolve(p[:, i], k, mode="valid") for i in range(3)], axis=1)
        tu = tu[smooth // 2: smooth // 2 + len(p)]
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    sp = np.linalg.norm(v, axis=1)
    m = (sp > lo * v_ref) & (sp < hi * v_ref)
    # drop the first and last samples of the trace: one-sided differences there
    m[:3] = False
    m[-3:] = False
    if m.sum() < 10:
        return dict(n=int(m.sum()))
    s = sp[m]
    an = np.linalg.norm(a, axis=1)[m]
    jn = np.linalg.norm(j, axis=1)[m]
    return dict(
        n=int(m.sum()), time_s=float(m.sum() * dt),
        speed_median=float(np.median(s)), speed_p5=float(np.percentile(s, 5)), speed_p95=float(np.percentile(s, 95)),
        speed_min=float(s.min()),
        within5=float(np.mean(np.abs(s - v_ref) < 0.05 * v_ref)),
        accel_p99=float(np.percentile(an, 99)), accel_max=float(an.max()),
        jerk_p99=float(np.percentile(jn, 99)), jerk_max=float(jn.max()),
    )


def format_table(named):
    """named: list of (label, metrics dict). Returns text with one column per trace."""
    rows = [("print samples", "time_s", "%.1f s"), ("speed median", "speed_median", "%.1f mm/s"),
            ("speed 5th pct", "speed_p5", "%.1f mm/s"), ("speed 95th pct", "speed_p95", "%.1f mm/s"),
            ("speed min", "speed_min", "%.1f mm/s"), ("within 5% of v_ref", "within5", "%.0f %%"),
            ("accel 99th pct", "accel_p99", "%.0f mm/s2"), ("accel max", "accel_max", "%.0f mm/s2"),
            ("jerk 99th pct", "jerk_p99", "%.0f mm/s3"), ("jerk max", "jerk_max", "%.0f mm/s3")]
    scale = {"speed": 1000.0, "accel": 1000.0, "jerk": 1000.0}
    out = ["%-20s" % "" + "".join("%18s" % lab for lab, _ in named)]
    for name, key, fmt in rows:
        cells = []
        for _, m in named:
            if key not in m:
                cells.append("%18s" % "-")
                continue
            v = m[key]
            if key == "within5":
                v *= 100.0
            elif key != "time_s":
                v *= scale[key.split("_")[0]]
            cells.append("%18s" % (fmt % v))
        out.append("%-20s" % name + "".join(cells))
    return "\n".join(out)
