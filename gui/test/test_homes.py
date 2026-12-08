import numpy as np

from print_gui import homes, profiles
from print_gui.robot import RobotModel
from print_viz.bench import Bench


def demo():
    prof = profiles.load_profile("demo_arm")
    return RobotModel(prof["urdf_path"]), prof


def test_box_distance():
    b = Bench(table_length=0.5, table_width=0.4, table_height=0.1, table_x=0.5)
    pts = np.array([[0.5, 0.0, 0.05], [0.5, 0.0, 0.15], [1.0, 0.0, 0.05], [0.5, 0.0, -0.1]])
    d = homes.box_distance(pts, b)
    assert d[0] < 0 and abs(d[1] - 0.05) < 1e-9 and abs(d[2] - 0.25) < 1e-9 and abs(d[3] - 0.1) < 1e-9


def test_clearance_changes_with_table_position():
    m, p = demo()
    q = dict(zip(p["joint_names"], p["home"]))
    far = homes.table_clearance(m, q, Bench(table_x=1.0))
    near = homes.table_clearance(m, q, Bench(table_x=0.30))
    assert far > near


def test_suggestions_are_clear_and_in_limits():
    m, p = demo()
    b = Bench(table_x=0.45)
    res = homes.suggest(m, p, b, budget_s=5.0)
    assert res and res[-1]["label"] == "All joints zero"
    for e in res[:-1]:
        assert e["clearance"] >= 0.0 or e["label"] == "Above the table centre"
        for n, v in e["q"].items():
            lo, hi = m.limits(n)
            assert lo - 1e-9 <= v <= hi + 1e-9
        assert len(e["tip"]) == 3 and set(e["q"]) == set(p["joint_names"])
