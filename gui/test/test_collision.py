import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from print_gui import collision, profiles  # noqa: E402
from print_gui.collision import PART, TABLE, CollisionRun, Params, arm_segments, box_clearance  # noqa: E402
from print_gui.reach import Chain, ReachRun  # noqa: E402
from print_gui.robot import RobotModel  # noqa: E402
from print_viz.bench import Bench  # noqa: E402


class _C:
    def __init__(self, pos, layer, deposit=None, h=0.003, w=0.006):
        self.position = np.asarray(pos, float)
        self.layer = np.asarray(layer, int)
        self.path = np.zeros(len(self.layer), int)
        self.deposit = np.ones(len(self.layer), bool) if deposit is None else np.asarray(deposit, bool)
        self.meta = dict(layer_height_m=h, bead_width_m=w)

    def __len__(self):
        return len(self.layer)


def _setup():
    prof = profiles.load_profile("demo_arm")
    model = RobotModel(prof["urdf_path"])
    chain = Chain(model, prof["tip_link"], prof["joint_names"])
    tip = chain.fk(np.array(prof["home"]))
    return prof, model, chain, tip


def _run(chain, prof, contract, p0):
    T = np.eye(4)
    T[:3, 3] = p0
    r = ReachRun(chain, contract, T, prof["home"], stride=1)
    while not r.step(1.0):
        pass
    return r


def _bench(tipz, tipxy, gap):
    """A table whose top is `gap` metres below the tip height."""
    b = Bench.from_file(os.path.join(os.path.dirname(__file__), "..", "..", "src", "print_viz", "config", "bench.yaml"))
    b.table_x, b.table_y = float(tipxy[0]), float(tipxy[1])
    b.table_length = b.table_width = 0.10          # a small table under the tip: the demo arm's wrist sticks out sideways
    b.floor_z = tipz - gap - b.table_height
    return b


THIN = Params(link_radius=0.001, body_radius=0.001)       # only the nozzle matters: the tip's own clearance is tested


def test_box_clearance_values():
    cloud = np.array([[0.0, 0.0, 0.0]])
    d, k = box_clearance(np.array([[0.0, 0.0, 0.010], [0.02, 0.0, 0.0], [0.0, 0.0, 0.0]]), cloud, 0.003, 0.0015)
    assert d == pytest.approx([0.0085, 0.017, 0.0])
    assert box_clearance(np.zeros((2, 3)), np.zeros((0, 3)), 0.003, 0.0015)[0].tolist() == [np.inf, np.inf]


def test_arm_segments_exclude_the_tool_end():
    prof, model, chain, _ = _setup()
    segs, wrist = arm_segments(model, chain)
    assert wrist == chain.seq[-1].child or wrist in {j.child for j in chain.seq}
    assert all(child != prof["tip_link"] for _, child in segs)


def test_table_clearance_pass_and_collision():
    prof, model, chain, tip = _setup()
    p0 = tip[:3, 3]
    c = _C([[0, 0, 0]], [1])
    r = _run(chain, prof, c, p0)
    assert r.ok.all()
    ok = CollisionRun(r, model, _bench(p0[2], p0[:2], 0.005), THIN)
    while not ok.step(1.0):
        pass
    assert not ok.coll.any() and ok.table_clr[0] == pytest.approx(0.005, abs=5e-4)
    bad = CollisionRun(r, model, _bench(p0[2], p0[:2], -0.02), THIN)            # the table top is 20 mm above the tip
    while not bad.step(1.0):
        pass
    assert bad.kind[0] & TABLE and bad.where[0] != ""
    s = bad.summary()
    assert s["table"] == 1 and s["first"]["layer"] == 1


def test_printed_layers_below_are_obstacles_but_the_current_one_is_not():
    prof, model, chain, tip = _setup()
    p0 = tip[:3, 3]
    bench = _bench(p0[2], p0[:2], 0.5)                                       # table far below
    below = _C([[0, 0, -0.003], [0, 0, 0.0]], [0, 1])                        # a bead one layer under the tip, and the tip's own
    r = _run(chain, prof, below, p0)
    # point 1 (layer 1) has the tip at z = 0; point 0 is the layer-0 point at -3 mm
    assert r.ok.all()
    run = CollisionRun(r, model, bench, THIN)
    while not run.step(1.0):
        pass
    assert not run.kind[1] & PART and run.part_clr[1] == pytest.approx(0.0015, abs=7e-4)
    # a bead as high as the tip, one layer below in index: the nozzle sits in it
    inside = _C([[0, 0, 0.0], [0, 0, 0.0]], [0, 1])
    r2 = _run(chain, prof, inside, p0)
    run2 = CollisionRun(r2, model, bench, THIN)
    while not run2.step(1.0):
        pass
    assert run2.kind[1] & PART
    assert not run2.kind[0] & PART                                           # layer 0 has nothing printed below it


def test_unreachable_points_are_skipped_and_summarised():
    prof, model, chain, tip = _setup()
    p0 = tip[:3, 3]
    c = _C([[0, 0, 0], [5.0, 0, 0]], [1, 2])
    r = _run(chain, prof, c, p0)
    run = CollisionRun(r, model, _bench(p0[2], p0[:2], 0.5), THIN)
    while not run.step(1.0):
        pass
    s = run.summary()
    assert s["unreachable"] == 1 and s["colliding"] == 0 and [x[0] for x in s["rows"]] == [1, 2]
    assert np.isnan(run.table_clr[1])


def test_arm_capsules_groups_and_nozzle_at_the_tip():
    prof, model, chain, tip = _setup()
    sh = collision.ArmShapes(model, chain)
    caps = sh.capsules(dict(zip(chain.names, prof["home"])), Params())
    groups = {c[4] for c in caps}
    assert {"link", "nozzle"} <= groups
    noz = [c for c in caps if c[4] == "nozzle"][0]
    assert np.linalg.norm(noz[0] - tip[:3, 3]) == pytest.approx(Params().nozzle_radius, abs=1e-9)   # rests on the tip


def test_capsule_and_primitive_meshes():
    pytest.importorskip("pyvista")
    from print_gui import primitives, scene
    prof, model, chain, _ = _setup()
    caps = collision.ArmShapes(model, chain).capsules(dict(zip(chain.names, prof["home"])), Params())
    meshes = scene.capsule_meshes(caps)
    assert set(meshes) == {c[4] for c in caps} and all(m.n_points > 0 for m in meshes.values())
    _name, tris = primitives.build("box", length=100, width=60, height=40)
    m = scene.mesh_from_triangles(tris)
    assert m.bounds == pytest.approx((-0.05, 0.05, -0.03, 0.03, 0.0, 0.04))
    assert scene.box_cloud_mesh([], 0.003, 0.0015) is None
