import importlib.util
import math
import os

import numpy as np

from print_gui import paths

spec = importlib.util.spec_from_file_location("monitor_run", os.path.join(paths.WORKSPACE, "scripts", "monitor_run.py"))
mon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mon)


def test_tilt_vertical_and_tilted():
    R = np.diag([1.0, -1.0, -1.0])                      # tool z straight down
    assert mon.tilt_deg(R) < 1e-6
    a = math.radians(10)
    q = (math.sin(a / 2), 0, 0, math.cos(a / 2))        # 10 deg about world x
    assert abs(mon.tilt_deg(mon.quat_to_matrix(*q) @ R) - 10.0) < 1e-6
    # the identity quaternion has the tool z pointing UP: 180 deg
    assert abs(mon.tilt_deg(mon.quat_to_matrix(0, 0, 0, 1)) - 180.0) < 1e-6


def test_table_top_and_nearest(tmp_path):
    p = tmp_path / "bench.yaml"
    p.write_text("bench:\n  ros__parameters:\n    floor_z: 0.0\n    table_height: 0.1\n    table_collision: false\n")
    assert mon.table_top_z(str(p)) == (0.1, False)
    assert mon.table_top_z(str(tmp_path / "missing.yaml")) == (None, None)
    P = np.array([[0, 0, 0], [0.1, 0, 0]])
    assert abs(mon.nearest(P, [0.1, 0.0, 0.004]) - 0.004) < 1e-12 and mon.nearest(None, [0, 0, 0]) is None


def test_contract_points_and_stats():
    P, D = mon.load_points(os.path.join(paths.CONTRACTS, "cube_100.json"))
    assert len(P) > len(D) > 0
    s = mon.Stats()
    s.add(1.0, 5.0, 2.0, [], 3.0, 0.01)
    s.add(4.0, -1.0, -3.0, ["link6~table"], None, 0.02)
    out = s.summary()
    assert "largest tilt 4.00" in out and "collision ticks 1" in out and "link6~table" in out
