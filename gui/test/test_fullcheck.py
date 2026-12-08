import json
import os
import sys
from dataclasses import asdict

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from print_gui import collision, fullcheck, paths, profiles  # noqa: E402
from print_gui.reach import Chain, ReachRun  # noqa: E402
from print_gui.robot import RobotModel  # noqa: E402
from print_viz.bench import Bench  # noqa: E402

CUBE = os.path.join(paths.CONTRACTS, "cube_100.json")
pytest.importorskip("ruckig")


def _fake_moveit_run(tmp_path, nan_every=7, stride=5, layers=2):
    """Write a report and joint file like ik_check_node does; every nan_every-th sample has no collision-free IK."""
    from print_plan.sampler import SamplerParams, load_paths, sample_path
    prof = profiles.load_profile("demo_arm")
    chain = Chain(RobotModel(prof["urdf_path"]), prof["tip_link"], prof["joint_names"])
    with open(CUBE) as f:
        contract = json.load(f)
    bench = Bench.from_file(paths.DEFAULT_BENCH)
    pts = np.array([p["position"] for p in contract["points"]])
    T = bench.T_world_part(pts.min(axis=0), pts.max(axis=0))
    sp = SamplerParams()
    ps = load_paths(contract)
    keep = sorted({p["layer"] for p in ps})[:layers]
    ps = [p for p in ps if p["layer"] in keep]
    saved, rep, prev, seed, total = {}, [], None, np.array(prof["home"]), 0
    for pa in ps:
        refs, _ = sample_path(pa["P"], pa["Q"], sp, prev_end=prev)
        prev = refs["pos"][-1]
        n = len(refs["t"])
        idx = np.unique(np.append(np.arange(0, n, stride), n - 1))
        run = ReachRun(chain, fullcheck._Pts(refs["pos"][idx], np.full(len(idx), pa["layer"])), T, seed, stride=1)
        while not run.step(1.0):
            pass
        assert run.ok.all()
        q = run.q.copy()
        q[nan_every - 1::nan_every] = np.nan
        saved["t_%d_%d" % (pa["layer"], pa["path"])] = refs["t"][idx]
        saved["q_%d_%d" % (pa["layer"], pa["path"])] = q
        rep.append(dict(layer=pa["layer"], path=pa["path"], n_samples=len(idx), n_fail=int(np.isnan(q).any(axis=1).sum()),
                        limit_margin_min=0.1, n_jumps=0, peak_speed_ratio=0.4))
        total += len(idx)
    d = asdict(sp)
    d["seam_guide"] = list(d["seam_guide"])
    rp, jp = str(tmp_path / "r.json"), str(tmp_path / "j.npz")
    with open(rp, "w") as f:
        json.dump(dict(sampler=d, joints=list(chain.names), paths=rep), f)
    np.savez(jp, **saved)
    return chain, T, rp, jp, total, sum(r["n_fail"] for r in rep)


def test_command_quotes_and_options():
    c = fullcheck.command("/a b/c.json", "/tmp/bench.yaml", profile="/p/melfa.yaml", max_layers=3, ik_stride=4,
                          printed_scene="off", close_gripper=False)
    assert c.startswith("ros2 launch print_plan ik_check.launch.py ") and "'contract:=/a b/c.json'" in c
    assert "max_layers:=3" in c and "ik_stride:=4" in c and "printed_scene:=off" in c and "close_gripper:=false" in c
    assert "profile:=/p/melfa.yaml" in c
    assert "profile:=" not in fullcheck.command("/c.json", "/b.yaml")


def test_loader_classifies_failures_as_blocked(tmp_path):
    chain, T, rp, jp, total, nfail = _fake_moveit_run(tmp_path)
    ld = fullcheck.FullLoader(CUBE, chain, T, 5, report_path=rp, joints_path=jp, seed=[0.0, -0.5, -1.0, 0.0, 1.5, 0.0])
    n = 0
    while not ld.step(0.5):
        n += 1
        assert n < 500
    r, c = ld.reach, ld.coll
    assert r.total == total and nfail > 0
    assert r.ok.all()                                           # every sample is reachable without obstacles
    assert int(c.coll.sum()) == nfail and (c.kind[c.coll] == collision.BLOCKED).all()
    assert np.isfinite(r.q).all() and np.isfinite(r.pos_world).all()
    t = ld.totals()
    assert t["blocked"] == nfail and t["unreachable"] == 0 and t["moveit_fails"] == nfail
    rows = ld.rows()
    assert [x[0] for x in rows] == sorted({x[0] for x in rows}) and sum(x[5] for x in rows) == nfail
    assert sum(x[1] for x in rows) == total


def test_wrong_stride_is_reported(tmp_path):
    chain, T, rp, jp, _t, _n = _fake_moveit_run(tmp_path, stride=5)
    ld = fullcheck.FullLoader(CUBE, chain, T, 3, report_path=rp, joints_path=jp)
    with pytest.raises(ValueError, match="every Nth"):
        while not ld.step(0.5):
            pass


def test_report_for_other_joints_is_rejected(tmp_path):
    chain, T, rp, jp, _t, _n = _fake_moveit_run(tmp_path)
    rep = json.load(open(rp))
    rep["joints"] = ["a", "b", "c", "d", "e", "f"]
    json.dump(rep, open(rp, "w"))
    with pytest.raises(ValueError, match="joints"):
        fullcheck.FullLoader(CUBE, chain, T, 5, report_path=rp, joints_path=jp)


def test_failure_lines():
    assert "MoveIt is not running" in fullcheck.failure("[ik_check_node-2] RuntimeError: timed out waiting for /compute_ik")
    assert fullcheck.failure("[ERROR] [ik_check_node-2]: process has died [pid 1, exit code 1]")
    assert fullcheck.failure("[marker_node-1] published markers") is None


def test_command_seed_joints():
    c = fullcheck.command("/a.json", "/b.yaml", seed_joints=[0.0, -0.5, 0.25])
    assert "seed_joints:=0.000000,-0.500000,0.250000" in c
    assert "seed_joints" not in fullcheck.command("/a.json", "/b.yaml")


def test_moveit_command():
    xarm = {"name": "xarm6", "joint_names": list("abcdef")}
    assert fullcheck.moveit_command(xarm, False) == "ros2 launch xarm_moveit_config xarm6_moveit_fake.launch.py"
    assert fullcheck.moveit_command(xarm, True).endswith("xarm6_moveit_fake.launch.py add_gripper:=true")
    melfa = {"name": "melfa_rv4frl", "joint_names": list("abcdef")}
    assert fullcheck.moveit_command(melfa, True).endswith("rv4frl_control.launch.py use_fake_hardware:=true add_gripper:=true") or "rv4frl_control" in fullcheck.moveit_command(melfa, True)
    assert fullcheck.moveit_command({"name": "other_arm", "joint_names": list("abcdef")}, True) is None
    melfa.update(moveit_launch="ros2 launch my_cfg demo.launch.py", moveit_gripper_args="with_hand:=true")
    assert fullcheck.moveit_command(melfa, False) == "ros2 launch my_cfg demo.launch.py"
    assert fullcheck.moveit_command(melfa, True).endswith("with_hand:=true")


def test_moveit_commands_melfa():
    m = {"name": "rv4frl", "joint_names": list("abcdef")}
    c = fullcheck.moveit_commands(m, False)
    assert len(c) == 2 and "rv4frl_control.launch.py" in c[0] and "rv4frl_moveit.launch.py" in c[1]
    m["moveit_launch"] = ["a", "b"]
    m["moveit_gripper_args"] = "g:=1"
    assert fullcheck.moveit_commands(m, True) == ["a g:=1", "b"] and fullcheck.moveit_commands(m, False) == ["a", "b"]
    assert fullcheck.moveit_commands({"name": "other", "joint_names": []}, True) == []
