import json
import os
import sys

from print_gui import runrec

HDR = "t,state,ff,des_x,des_y,des_z,meas_x,meas_y,meas_z,err_x,err_y,err_z,table_x,table_y,table_z,tau,layer,deposit\n"


def _row(i):
    return "%g,RUN,1,0.3,0.0,0.1,0.3,0.0,0.1,0.0005,0,0,0.3,0,0.1,0,0,1\n" % (i * 0.01)


def _write(path, n, start=0):
    with open(path, "a") as f:
        if os.path.getsize(path) == 0 if os.path.exists(path) else True:
            f.write(HDR)
        for i in range(start, start + n):
            f.write(_row(i))


def test_records_only_rows_after_begin(tmp_path):
    src = str(tmp_path / "servo_log.csv")
    _write(src, 30)                                          # an earlier run
    r = runrec.RunRecorder(src)
    r.begin({"feedforward": True})
    _write(src, 50, start=30)
    folder = r.finish(str(tmp_path / "runs"), "ff on", "path finished")
    rows = open(os.path.join(folder, "servo_log.csv")).read().splitlines()
    assert rows[0].startswith("t,state") and len(rows) == 51
    info = json.load(open(os.path.join(folder, "run.json")))
    assert info["rows"] == 50 and info["feedforward"] is True and info["reason"] == "path finished"
    assert os.path.basename(folder).endswith("_ff_on")
    assert info["rms_mm"] is None or abs(info["rms_mm"] - 0.5) < 0.01       # 0.5 mm error in x
    assert not r.active


def test_nothing_to_save(tmp_path):
    src = str(tmp_path / "s.csv")
    r = runrec.RunRecorder(src)
    assert r.finish(str(tmp_path / "runs")) is None          # not active
    _write(src, 5)
    r.begin()
    assert r.finish(str(tmp_path / "runs")) is None          # no new rows
    assert runrec.count_rows(str(tmp_path / "missing.csv")) == 0


def test_plot_failure_is_reported_not_silent(tmp_path, monkeypatch):
    src = str(tmp_path / "s.csv"); _write(src, 3)
    r = runrec.RunRecorder(src)
    r.begin(); _write(src, 5, start=3)
    monkeypatch.setattr(runrec.paths, "WORKSPACE", str(tmp_path / "nowhere"))      # no scripts/plot_servo_run.py here
    monkeypatch.delitem(sys.modules, "plot_servo_run", raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if os.path.basename(p.rstrip("/")) != "scripts"])   # another test adds scripts/ to the path
    folder = r.finish(str(tmp_path / "runs"), "x")
    info = json.load(open(os.path.join(folder, "run.json")))
    assert info["plot_error"] and "plot_servo_run" in info["plot_error"] and r.last_plot_error
    assert os.path.exists(os.path.join(folder, "servo_log.csv"))                  # the data is saved anyway
