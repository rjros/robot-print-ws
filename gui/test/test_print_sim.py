import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src", "print_sim"))

from print_sim.urdf_tools import with_initial_positions  # noqa: E402

URDF = """<robot name="a"><link name="l"/>
<ros2_control name="s" type="system"><hardware><plugin>gz_ros2_control/GazeboSimSystem</plugin></hardware>
<joint name="joint1"><command_interface name="position"/><state_interface name="position"><param name="initial_value">0.0</param></state_interface>
<state_interface name="velocity"/></joint>
<joint name="joint2"><command_interface name="position"/><state_interface name="position"/><state_interface name="velocity"/></joint>
<joint name="other"><state_interface name="position"/></joint></ros2_control></robot>"""


def test_initial_values_set_and_replaced():
    text, done = with_initial_positions(URDF, {"joint1": 0.5, "joint2": -1.25, "missing": 1.0})
    assert done == ["joint1", "joint2"]
    root = ET.fromstring(text)
    vals = {j.get("name"): [p.text for p in j.iter("param")] for j in root.iter("joint")}
    assert vals["joint1"] == ["0.500000"] and vals["joint2"] == ["-1.250000"] and vals["other"] == []
    assert len(root.find(".//joint[@name='joint1']").findall("state_interface")) == 2
