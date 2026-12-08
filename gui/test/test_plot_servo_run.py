import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import plot_servo_run as P  # noqa: E402


def _log(path, moving, err_amp):
    hdr = ["t", "state", "ff", "des_x", "des_y", "des_z", "meas_x", "meas_y", "meas_z", "err_x", "err_y", "err_z",
           "table_x", "table_y", "table_z", "tau", "layer", "deposit"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr)
        for i in range(400):
            t = 0.01 * i + 5
            tab = np.array([0.3 + (0.04 * np.sin(0.8 * t) if moving else 0), 0.0, 0.1])
            rel = np.array([0.05 * np.cos(2 * t), 0.05 * np.sin(2 * t), 0.01 * t])
            e = err_amp * np.array([1, 0, 0]) * np.sin(3 * t)
            w.writerow([t, "APPROACH" if i < 50 else "RUN", 1, *(tab + rel), *(tab + rel - e), *e, *tab, 0, 0, 1])


def test_relative_and_stats(tmp_path):
    p = tmp_path / "a.csv"; _log(p, True, 0.001)
    d = P.select(P.load(p))
    assert len(d["t"]) == 350 and d["t"][0] == 0                     # the approach rows are dropped, time restarts
    rel, des, e = P.relative(d)
    assert np.allclose(rel, des - d["err"], atol=1e-6)              # measured = designed - error, both relative to the table
    assert np.max(np.hypot(des[:, 0], des[:, 1])) < 50.01            # designed circle of 50 mm, relative to the table
    rms, mx = P.stats(d)
    assert 0 < rms <= mx <= 1.0001                                    # 1 mm amplitude error


def test_plot_three_runs(tmp_path):
    logs = []
    for i, (mv, a) in enumerate([(False, 0.0002), (True, 0.0005), (True, 0.012)]):
        p = tmp_path / ("r%d.csv" % i); _log(p, mv, a); logs.append(str(p))
    out = tmp_path / "f.png"
    P.plot(logs, ["static", "ff on", "ff off"], str(out))
    assert out.exists() and out.stat().st_size > 10000


def test_axis_stats_and_single_run_figure(tmp_path):
    p = tmp_path / "a.csv"; _log(p, True, 0.002)
    d = P.select(P.load(p))
    rms, mx = P.axis_stats(d)
    assert rms[0] > 0.5 and rms[1] == 0 and rms[2] == 0 and mx[0] <= 2.0001     # the test log has its error in x only
    out = tmp_path / "one.png"
    P.plot([str(p)], ["one"], str(out))
    assert out.stat().st_size > 10000
