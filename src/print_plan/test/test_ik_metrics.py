import math

import numpy as np
import pytest

from print_plan.ik_metrics import joint_metrics, parse_urdf_limits

URDF = """<robot name="r">
<joint name="joint1" type="revolute"><limit lower="-6.28" upper="6.28" velocity="3.14" effort="1"/></joint>
<joint name="joint2" type="revolute"><limit lower="-2.0" upper="2.0" velocity="0" effort="1"/></joint>
<joint name="joint3" type="continuous"/>
<joint name="other" type="fixed"/>
</robot>"""


def test_parse_urdf_limits():
    lim = parse_urdf_limits(URDF, ["joint1", "joint2", "joint3"])
    assert lim["joint1"] == (-6.28, 6.28, 3.14)
    assert lim["joint2"][2] == math.inf
    assert lim["joint3"] == (-math.inf, math.inf, math.inf)
    assert "other" not in lim


def _run(q, t=None, **kw):
    q = np.array(q, float)
    t = np.arange(len(q)) * 0.05 if t is None else t
    args = dict(lo=[-3.0, -3.0], hi=[3.0, 3.0], vel_lim=[1.0, 1.0], jump_thr=0.5)
    args.update(kw)
    return joint_metrics(t, q, **args)


def test_margin_speed_and_no_jumps():
    q = [[0.0, 0.0], [0.01, 0.0], [0.02, 2.9]]
    m = _run(q[:2] + [[0.02, 0.0]])
    assert m["n_fail"] == 0 and m["n_jumps"] == 0
    assert m["limit_margin_min"] == pytest.approx(2.98)
    assert m["peak_joint_speed"][0] == pytest.approx(0.2)
    assert m["peak_speed_ratio"] == pytest.approx(0.2)
    m2 = _run(q)
    assert m2["limit_margin_min"] == pytest.approx(0.1) and m2["limit_margin_joint"] == 1


def test_jump_and_failures_counted():
    q = [[0.0, 0.0], [0.01, 0.0], [1.5, 0.0], [1.51, 0.0], [np.nan, np.nan]]
    m = _run(q)
    assert m["n_jumps"] == 1 and m["first_jump"] == 1
    assert m["n_fail"] == 1 and m["first_fail"] == 4
    assert m["peak_speed_ratio"] > 1.0          # the jump also shows as a speed violation


def test_all_failed():
    m = _run([[np.nan, np.nan]] * 3)
    assert m["n_fail"] == 3 and "limit_margin_min" not in m
