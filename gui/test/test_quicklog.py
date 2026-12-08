import csv
import io
from types import SimpleNamespace

import numpy as np

from print_gui import quicklog


def _job():
    t = np.linspace(0, 10, 201)
    q = np.stack([0.3 * np.sin(0.5 * t), 0.2 * t / 10], axis=1)
    return SimpleNamespace(names=["j1", "j2"], t=t, q=q, duration=10.0, v_max=0.025,
                           events=[(1.0, [0, 0, 0], 3, 0), (6.0, [0, 0, 0], 4, 1)], windows=[(1.0, 4.0), (6.0, 9.0)])


def _fk(q):                                     # planar 2-joint arm, tool point in metres
    return [np.cos(q["j1"]) * 0.5, np.sin(q["j1"]) * 0.5, 0.1 + 0.2 * q["j2"]]


def test_log_has_servo_format_error_sign_layers_and_windows():
    job = _job()
    ql = quicklog.QuickLogger(job, min_dt=0.0)
    ql.begin()
    path_t0 = 100.0
    for k in range(0, 1500):                    # 120 Hz joint states, from 0.5 s before the path to 2 s after it ends
        st = path_t0 - 0.5 + k / 120.0
        el = st - path_t0
        q = [np.interp(el, job.t, job.q[:, 0]) - 0.002, np.interp(el, job.t, job.q[:, 1])]     # measured lags 2 mrad in j1
        ql.add(st, ["j2", "j1"][::-1], q)                                                      # message order is not the job order
    lines = ql.lines(path_t0, _fk, [0.5, 0.0, 0.1])
    rows = list(csv.DictReader(io.StringIO("\n".join(lines))))
    assert lines[0] == quicklog.HEADER and rows
    assert min(float(r["tau"]) for r in rows) >= 0 and max(float(r["tau"]) for r in rows) <= job.duration + 1.0     # only the run window
    mid = [r for r in rows if 2.0 < float(r["tau"]) < 3.0]
    assert mid and all(r["state"] == "RUN" and r["deposit"] == "1" and r["layer"] == "3" for r in mid)
    gap = [r for r in rows if 4.5 < float(r["tau"]) < 5.5]
    assert all(r["deposit"] == "0" for r in gap)
    assert any(r["layer"] == "4" for r in rows) and any(r["state"] == "DONE" for r in rows)
    # err = des - meas: j1 measured 2 mrad behind => the tool point differs by about 0.5 m * 0.002 = 1 mm
    e = np.array([[float(r["err_x"]), float(r["err_y"]), float(r["err_z"])] for r in mid])
    assert 0.5e-3 < np.mean(np.linalg.norm(e, axis=1)) < 1.5e-3
    assert abs(float(rows[0]["table_x"]) - 0.5) < 1e-9


def test_thinning_and_inactive():
    job = _job()
    ql = quicklog.QuickLogger(job, min_dt=0.01)
    ql.add(1.0, job.names, [0, 0])                                 # not begun: ignored
    assert ql.samples == []
    ql.begin()
    for k in range(1000):
        ql.add(k * 0.001, job.names, [0, 0])                      # 1 kHz in
    assert 95 <= len(ql.samples) <= 101                           # about 100 Hz kept
    ql.add(5.0, ["j1"], [0.0])                                     # message without all joints: ignored
    assert len(ql.samples) <= 101
