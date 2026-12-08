import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from print_sim import urdf_tools as ut  # noqa: E402

URDF = os.path.join(os.path.dirname(__file__), "..", "..", "..", "robots", "rv4frl", "robot.urdf")
J = ["rv4frl_joint_%d" % i for i in range(1, 7)]


def _text():
    with open(URDF) as f:
        return f.read()


def test_ros2_control_block():
    home = dict(zip(J, [0, 0, 1.5708, 0, 1.5708, 0]))
    out = ut.with_ros2_control(_text(), J, "mock_components/GenericSystem", home)
    rc = ET.fromstring(out).find("ros2_control")
    assert rc.find("hardware/plugin").text == "mock_components/GenericSystem"
    assert [j.get("name") for j in rc.findall("joint")] == J
    j3 = rc.findall("joint")[2]
    assert j3.find("state_interface/param[@name='initial_value']").text == "1.570800"
    assert j3.find("command_interface/param[@name='min']").text == "0.0"
    assert ET.fromstring(out).find("gazebo") is None
    # replacing, not stacking
    again = ut.with_ros2_control(out, J, "gz_ros2_control/GazeboSimSystem", gz_params="/tmp/x.yaml")
    r = ET.fromstring(again)
    assert len(r.findall("ros2_control")) == 1 and r.find("gazebo/plugin/parameters").text == "/tmp/x.yaml"


def test_effort_and_inertials():
    out, ch = ut.with_effort_floor(_text(), 150.0)
    assert len(ch) == 6 and ET.fromstring(out).find("joint[@name='rv4frl_joint_2']/limit").get("effort") == "150"
    out, done = ut.with_inertials(out)
    assert "rv4frl_base" in done and "rv4frl_default_tcp" not in done and "world" not in done
    assert ut.with_inertials(out)[1] == []                     # idempotent


def test_controller_params():
    p = ut.controller_params(J, use_sim_time=True)
    assert p["rv4frl_controller"]["ros__parameters"]["joints"] == J
    assert p["controller_manager"]["ros__parameters"]["use_sim_time"] is True
