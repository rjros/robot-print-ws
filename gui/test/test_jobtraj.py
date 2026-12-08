import os

import numpy as np
import pytest

pytest.importorskip("ruckig")

from print_gui import gzmarkers, jobtraj, paths, profiles  # noqa: E402
from print_gui.reach import Chain  # noqa: E402
from print_gui.robot import RobotModel  # noqa: E402
from print_viz.bench import Bench  # noqa: E402
from print_viz.contract import load_contract  # noqa: E402

CONTRACT = os.path.join(paths.CONTRACTS, "cube_100.json")


def build(n_layers=1, **kw):
    prof = profiles.load_profile("demo_arm")
    model = RobotModel(prof["urdf_path"])
    chain = Chain(model, prof["tip_link"], prof["joint_names"])
    c = load_contract(CONTRACT)
    b = Bench()
    T = b.T_world_part(*c.bbox())
    q0 = np.array(prof["home"], float)
    jb = jobtraj.JobBuilder(chain, c, T, q0, jobtraj.JobParams(n_layers=n_layers, **kw))
    while not jb.step():
        pass
    return jb, chain, q0


def test_one_layer_job():
    jb, chain, q0 = build(1)
    assert jb.error is None, jb.error
    job = jb.result()
    assert np.all(np.diff(job.t) > 0) and job.t[0] > 0
    assert np.all(job.q >= chain.lo - 1e-9) and np.all(job.q <= chain.hi + 1e-9)
    assert np.all(np.abs(job.v[-1]) < 1e-9) and np.max(np.abs(job.v)) < 3.0
    assert np.max(np.abs(job.q[0] - q0)) < 0.5                       # first point is on the way from the start pose
    assert len(job.events) > 20 and all(job.events[i][0] <= job.events[i + 1][0] for i in range(len(job.events) - 1))
    # tip at the last point is where the last event says it should end up
    tip = chain.fk(job.q[-1])[:3, 3]
    assert np.linalg.norm(tip - jb.cur_world) < 2e-3
    # spheres are about 4 mm apart along the path
    pts = np.array([e[1] for e in job.events])
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert np.median(d) <= 0.0045


def test_unreachable_part_reports_error():
    prof = profiles.load_profile("demo_arm")
    model = RobotModel(prof["urdf_path"])
    chain = Chain(model, prof["tip_link"], prof["joint_names"])
    c = load_contract(CONTRACT)
    T = Bench(table_x=3.0).T_world_part(*c.bbox())
    jb = jobtraj.JobBuilder(chain, c, T, np.zeros(6), jobtraj.JobParams())
    while not jb.step():
        pass
    assert jb.error and "not reachable" in jb.error and jb.result() is None


def test_marker_text_and_service_arguments():
    t = gzmarkers.marker_text([(1, (0.5, 0.0, 0.1), (1.0, 0.0, 0.0)), (2, (0.51, 0.0, 0.1), (0.0, 0.0, 1.0))], 0.004, "print")
    assert t.count("marker {") == 2 and "type: SPHERE" in t and "id: 2" in t and 'ns: "print"' in t
    assert "x: 0.50000 y: 0.00000 z: 0.10000" in t and "scale { x: 0.00400" in t


def test_printing_windows_and_direct_layer_change():
    jb, chain, q0 = build(2)
    assert jb.error is None, jb.error
    job = jb.result()
    assert len(job.windows) == jb.done_paths >= 2                          # one window per depositing path
    assert all(a < b for a, b in job.windows) and all(job.windows[i][1] <= job.windows[i + 1][0] for i in range(len(job.windows) - 1))
    # every sphere event lies inside a printing window
    for t, *_ in job.events:
        assert any(a - 1e-6 <= t <= b + 1e-6 for a, b in job.windows)
    # direct: the move from layer 0's end to layer 1's start does not rise by the lift (20 mm) above the higher of the two
    hop, _, _ = build(2, layer_hop=True)
    direct_len = len(job.t)
    assert direct_len < len(hop.result().t)                              # fewer travel points without the hop
    ends = [w[1] for w in job.windows]
    starts = [w[0] for w in job.windows]
    gap_i = next(i for i in range(len(starts) - 1) if starts[i + 1] - ends[i] > 0.0)
    sel = (job.t > ends[gap_i]) & (job.t < starts[gap_i + 1])
    z = np.array([chain.fk(q)[:3, 3][2] for q in job.q[sel]]) if sel.any() else np.array([])
    z_end = chain.fk(job.q[np.searchsorted(job.t, ends[gap_i])])[:3, 3][2]
    assert z.size == 0 or z.max() - z_end < 0.012                        # rises about one layer, not the 20 mm hop
