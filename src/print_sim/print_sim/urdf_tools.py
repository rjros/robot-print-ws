"""URDF text helpers for the launch (plain Python, no ROS imports, testable anywhere)."""
import xml.etree.ElementTree as ET


def with_initial_positions(urdf, home):
    """Set <param name="initial_value"> on the position state interface of each ros2_control joint named in `home`
    ({joint name: radians}), so gz_ros2_control starts the joint there and the trajectory controller holds it.
    Returns (urdf text, names that were set)."""
    root = ET.fromstring(urdf)
    done = []
    for rc in root.iter("ros2_control"):
        for j in rc.findall("joint"):
            name = j.get("name")
            if name not in home:
                continue
            for si in j.findall("state_interface"):
                if si.get("name") != "position":
                    continue
                for p in si.findall("param"):
                    if p.get("name") == "initial_value":
                        si.remove(p)
                p = ET.SubElement(si, "param", name="initial_value")
                p.text = "%.6f" % float(home[name])
                done.append(name)
    return ET.tostring(root, encoding="unicode"), done


def _joint_limits(root):
    out = {}
    for j in root.findall("joint"):
        lim = j.find("limit")
        if j.get("type") in ("revolute", "continuous", "prismatic") and lim is not None:
            out[j.get("name")] = lim
    return out


def with_ros2_control(urdf, joints, plugin, home=None, name="rv4frl", gz_params=None):
    """Plain URDF -> URDF with a <ros2_control> block for `joints` (position command; position and velocity state) driven by
    `plugin` (mock_components/GenericSystem or gz_ros2_control/GazeboSimSystem). `home` ({joint: rad}) sets the initial value.
    With gz_params (path of the controller yaml) the Gazebo plugin element is added too. Any existing block is replaced."""
    root = ET.fromstring(urdf)
    for rc in root.findall("ros2_control"):
        root.remove(rc)
    lims = _joint_limits(root)
    rc = ET.SubElement(root, "ros2_control", name=name, type="system")
    hw = ET.SubElement(rc, "hardware")
    ET.SubElement(hw, "plugin").text = plugin
    for jn in joints:
        j = ET.SubElement(rc, "joint", name=jn)
        ci = ET.SubElement(j, "command_interface", name="position")
        if jn in lims and lims[jn].get("lower") is not None and lims[jn].get("upper") is not None:
            ET.SubElement(ci, "param", name="min").text = lims[jn].get("lower")
            ET.SubElement(ci, "param", name="max").text = lims[jn].get("upper")
        sp = ET.SubElement(j, "state_interface", name="position")
        ET.SubElement(sp, "param", name="initial_value").text = "%.6f" % float((home or {}).get(jn, 0.0))
        ET.SubElement(j, "state_interface", name="velocity")
    if gz_params:
        g = ET.SubElement(root, "gazebo")
        p = ET.SubElement(g, "plugin", filename="gz_ros2_control-system", name="gz_ros2_control::GazeboSimROS2ControlPlugin")
        ET.SubElement(p, "parameters").text = gz_params
    return ET.tostring(root, encoding="unicode")


def with_effort_floor(urdf, effort):
    """Raise every joint <limit effort> below `effort` (the MELFA URDF says 1 N m, which would not hold the arm up in Gazebo)."""
    root = ET.fromstring(urdf)
    changed = []
    for jn, lim in _joint_limits(root).items():
        if float(lim.get("effort", "0")) < effort:
            lim.set("effort", "%g" % effort)
            changed.append(jn)
    return ET.tostring(root, encoding="unicode"), changed


def with_inertials(urdf, mass=3.0, inertia=0.02):
    """Give every link that has geometry but no <inertial> a simple one (Gazebo needs them; the MELFA URDF has none).
    Placeholder values: only the arm's dynamics in simulation depend on them, not the kinematics or the checks."""
    root = ET.fromstring(urdf)
    done = []
    for ln in root.findall("link"):
        if ln.find("inertial") is not None or (ln.find("visual") is None and ln.find("collision") is None):
            continue
        i = ET.SubElement(ln, "inertial")
        ET.SubElement(i, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(i, "mass", value="%g" % mass)
        ET.SubElement(i, "inertia", ixx="%g" % inertia, ixy="0", ixz="0", iyy="%g" % inertia, iyz="0", izz="%g" % inertia)
        done.append(ln.get("name"))
    return ET.tostring(root, encoding="unicode"), done


def controller_params(joints, controller="rv4frl_controller", update_rate=500, use_sim_time=False):
    """ros2_control parameter dict (dump with yaml): joint_state_broadcaster + a joint trajectory controller `controller`."""
    return {
        "controller_manager": {"ros__parameters": {
            "update_rate": int(update_rate), "use_sim_time": bool(use_sim_time),
            "joint_state_broadcaster": {"type": "joint_state_broadcaster/JointStateBroadcaster"},
            controller: {"type": "joint_trajectory_controller/JointTrajectoryController"}}},
        controller: {"ros__parameters": {
            "joints": list(joints), "command_interfaces": ["position"], "state_interfaces": ["position", "velocity"],
            "allow_partial_joints_goal": False, "state_publish_rate": 100.0, "action_monitor_rate": 20.0,
            "constraints": {"stopped_velocity_tolerance": 0.0, "goal_time": 0.0}}},
    }
