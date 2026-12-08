#!/usr/bin/env python3
"""Plot servo runs for the simulation figure: world-frame path with the target (table) path, top view relative to the table,
tracking error against time. One column per run (1 to 3 runs).

    cp /tmp/servo_log.csv data/runs/static.csv            # copy each run's log first: the servo node overwrites it on start
    python3 scripts/plot_servo_run.py data/runs/static.csv data/runs/ff_on.csv data/runs/ff_off.csv \\
        --labels "Static table" "Moving table, feedforward on" "Moving table, feedforward off" --out fig_sim.pdf

Columns used from the servo log: t, state, des_*, meas_*, err_*, table_*, deposit. By default only the printing part is shown
(state RUN or TRACK); --all keeps the approach too, --depositing keeps only the rows where material is deposited.
Positions are in mm. "Relative" means minus the table position (x - x_t), so the designed path is a fixed cylinder there.
"""
import argparse
import csv

import numpy as np


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    col = lambda *names: np.array([[float(r[n]) for n in names] for r in rows])  # noqa: E731
    return {"t": col("t")[:, 0], "state": np.array([r["state"] for r in rows]), "ff": col("ff")[:, 0].astype(int),
            "des": 1e3 * col("des_x", "des_y", "des_z"), "meas": 1e3 * col("meas_x", "meas_y", "meas_z"),
            "err": 1e3 * col("err_x", "err_y", "err_z"), "table": 1e3 * col("table_x", "table_y", "table_z"),
            "deposit": col("deposit")[:, 0].astype(int) if "deposit" in rows[0] else np.zeros(len(rows), int)}


def select(d, everything=False, depositing=False):
    """Rows to plot. Default: the running/tracking part. Returns a copy with time starting at 0."""
    m = np.ones(len(d["t"]), bool) if everything else np.isin(d["state"], ["RUN", "TRACK", "DONE"])
    if depositing:
        m &= d["deposit"] == 1
    out = {k: v[m] for k, v in d.items()}
    if len(out["t"]):
        out["t"] = out["t"] - out["t"][0]
    return out


def relative(d):
    """Measured and designed positions in the table frame, and the tracking error norm (all mm)."""
    return d["meas"] - d["table"], d["des"] - d["table"], np.linalg.norm(d["err"], axis=1)


def stats(d):
    _, _, e = relative(d)
    return (float(np.sqrt(np.mean(e ** 2))), float(np.max(e))) if len(e) else (float("nan"), float("nan"))


def axis_stats(d):
    """RMS and max |error| per axis (x, y, z in mm, world frame); z is the vertical (layer height) error."""
    e = d["err"]
    if not len(e):
        return [float("nan")] * 3, [float("nan")] * 3
    return [float(v) for v in np.sqrt(np.mean(e ** 2, axis=0))], [float(v) for v in np.max(np.abs(e), axis=0)]


def plot(runs, labels, out, everything=False, depositing=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(runs)
    fig = plt.figure(figsize=(4.2 * n, 11))
    gs = fig.add_gridspec(3, n, height_ratios=[1.25, 1, 0.8], hspace=0.38)
    for k, (path, lab) in enumerate(zip(runs, labels)):
        d = select(load(path), everything, depositing)
        rel, des, e = relative(d)
        rms, mx = stats(d)
        ax = fig.add_subplot(gs[0, k], projection="3d")
        ax.plot(*d["meas"].T, color="#1f4e9c", lw=0.7, label="End effector")
        ax.plot(*d["table"].T, color="#c0392b", lw=3, label="Target path (table)")
        ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
        ax.set_title("(%s) %s" % ("abc"[k], lab), fontsize=10)
        ax = fig.add_subplot(gs[1, k])
        ax.plot(des[:, 0], des[:, 1], "k--", lw=0.8, label="Designed")
        ax.plot(rel[:, 0], rel[:, 1], color="#1f4e9c", lw=0.7, label="End effector")
        ax.plot([0], [0], "+", color="#c0392b", ms=12, mew=2, label="Target position")
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlabel("x - x$_t$ [mm]"); ax.set_ylabel("y - y$_t$ [mm]")
        ax.set_title("Top view relative to target", fontsize=10)
        ax = fig.add_subplot(gs[2, k])
        if n == 1:                                    # one run: show the error components too, z is the layer-height error
            ax.plot(d["t"], d["err"][:, 0], color="#7f8c8d", lw=0.5, label="x")
            ax.plot(d["t"], d["err"][:, 1], color="#27ae60", lw=0.5, label="y")
            ax.plot(d["t"], d["err"][:, 2], color="#1f4e9c", lw=0.9, label="z")
            ax.plot(d["t"], e, color="#c0392b", lw=0.9, label="norm")
            ax.legend(loc="upper right", fontsize=7, ncol=4)
            r_ax, _ = axis_stats(d)
            ax.set_title("RMS %.2f mm (z %.2f), max %.2f mm" % (rms, r_ax[2], mx), fontsize=9)
        else:
            ax.plot(d["t"], e, color="#c0392b", lw=0.8)
            ax.set_title("RMS %.2f mm, max %.2f mm" % (rms, mx), fontsize=9)
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Tracking error [mm]"); ax.grid(alpha=0.3)
        if k == 0:
            fig.axes[-2].legend(loc="upper right", fontsize=7)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="servo log CSV files (1 to 3)")
    ap.add_argument("--labels", nargs="*", help="one label per log")
    ap.add_argument("--out", default="servo_run.png")
    ap.add_argument("--all", action="store_true", help="include the approach")
    ap.add_argument("--depositing", action="store_true", help="only rows where material is deposited")
    a = ap.parse_args()
    labels = a.labels or [p.rsplit("/", 1)[-1].rsplit(".", 1)[0] for p in a.logs]
    for p, lab in zip(a.logs, labels):
        print("%s: RMS %.2f mm, max %.2f mm" % (lab, *stats(select(load(p), a.all, a.depositing))))
    print(plot(a.logs, labels, a.out, a.all, a.depositing))


if __name__ == "__main__":
    main()
