import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from print_gui import profiles, reach, robot, robotimport  # noqa: E402


def _model():
    p = profiles.load_profile("rv4frl")
    return p, robot.RobotModel(p["urdf_path"])


def test_profile_and_home_tool_down():
    p, m = _model()
    assert p["tip_link"] == "rv4frl_default_tcp" and p["base_link"] == "rv4frl_base" and len(p["joint_names"]) == 6
    T = m.fk(dict(zip(p["joint_names"], p["home"])))["rv4frl_default_tcp"]
    assert np.allclose(T[:3, 2], [0, 0, -1], atol=1e-3)           # nozzle axis points down at the saved home
    assert np.allclose(T[:3, 3], [0.335, 0.0, 0.625], atol=2e-3)


def test_tip_guess_for_prefixed_tcp():
    p, _ = _model()
    g = robotimport.guess_profile(open(p["urdf_path"]).read(), "x")
    assert g["tip_link"] == "rv4frl_default_tcp" and g["base_link"] == "rv4frl_base" and g["gripper_joint"] is None


def test_ik_reaches_a_point_in_front():
    p, m = _model()
    chain = reach.Chain(m, p["tip_link"], p["joint_names"])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])                         # tool down
    T[:3, 3] = [0.40, 0.05, 0.40]
    q, ok = reach.solve_ik(chain, T, np.array(p["home"], float))[:2]
    assert ok
