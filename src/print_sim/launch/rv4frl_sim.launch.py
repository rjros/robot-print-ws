#!/usr/bin/env python3
"""Mitsubishi MELFA RV-4FRL for the print GUI, without the melfa_ros2_driver launch files and without MoveIt.

    ros2 launch print_sim rv4frl_sim.launch.py mode:=mock                                  # controllers on mock hardware, no simulator
    ros2 launch print_sim rv4frl_sim.launch.py mode:=gazebo scene:=<folder written by the GUI> # Gazebo Harmonic (gz_ros2_control)

Both start /rv4frl_controller/follow_joint_trajectory and /joint_states, which is all the GUI Run tab needs. In gazebo mode the
sliding table, the mocap stand-in and the table-tracking servo of sim.launch.py are available with the same arguments. The arm is taken from
melfa_description's plain rv4frl.urdf (meshes and joints as the driver ships them); the ros2_control block, joint effort limits and
link inertials are added here (print_sim/urdf_tools.py), so melfa_ros2_driver is not modified. Real hardware is not started from here.
"""
import json
import os
import tempfile

import yaml

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit, OnProcessStart
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from print_sim import urdf_tools as ut

JOINTS = ["rv4frl_joint_%d" % i for i in range(1, 7)]
CONTROLLER = "rv4frl_controller"
TOOL_BODY = "rv4frl_hand_flange"                 # link of the TCP (rv4frl_default_tcp is a fixed child at its origin)
HOME = [0.0, 0.0, 1.5708, 0.0, 1.5708, 0.0]      # SRDF "home": tool pointing down
PHYSICS = "gz-physics-bullet-featherstone-plugin"


def _true(context, name):
    return LaunchConfiguration(name).perform(context).lower() == "true"


def _write_yaml(data):
    f = tempfile.NamedTemporaryFile("w", suffix="_rv4frl_controllers.yaml", delete=False)
    yaml.safe_dump(data, f)
    f.close()
    return f.name


def launch_setup(context, *args, **kwargs):
    mode = LaunchConfiguration("mode").perform(context)
    urdf_path = LaunchConfiguration("urdf").perform(context) or os.path.join(
        get_package_share_directory("melfa_description"), "urdf", "rv4frl", "rv4frl.urdf")
    with open(urdf_path) as f:
        urdf = f.read()

    scene_dir = os.path.abspath(os.path.expanduser(LaunchConfiguration("scene").perform(context))) if LaunchConfiguration("scene").perform(context) else ""
    scene = None
    if scene_dir:
        with open(os.path.join(scene_dir, "scene.json")) as f:
            scene = json.load(f)
    home_vals = list(scene["robot"]["home"]) if scene and scene["robot"].get("home") else \
        [float(v) for v in LaunchConfiguration("home").perform(context).split(",")]
    if not _true(context, "spawn_at_home"):
        home_vals = [0.0] * len(JOINTS)          # start upright at all zeros, so the first "Arm to home" is a visible move
    home = dict(zip(JOINTS, home_vals))
    gazebo = mode == "gazebo"

    params = _write_yaml(ut.controller_params(JOINTS, CONTROLLER, update_rate=1000 if gazebo else 500, use_sim_time=gazebo))
    if gazebo:
        urdf, _ = ut.with_effort_floor(urdf, 200.0)
        urdf, _ = ut.with_inertials(urdf)
        urdf = ut.with_ros2_control(urdf, JOINTS, "gz_ros2_control/GazeboSimSystem", home, gz_params=params)
    else:
        urdf = ut.with_ros2_control(urdf, JOINTS, "mock_components/GenericSystem", home)
    robot_description = {"robot_description": urdf}

    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
               parameters=[{"use_sim_time": gazebo}, robot_description])
    spawners = [Node(package="controller_manager", executable="spawner", output="screen", parameters=[{"use_sim_time": gazebo}],
                     arguments=[c, "--controller-manager", "/controller_manager"]) for c in ("joint_state_broadcaster", CONTROLLER)]

    if not gazebo:
        cm = Node(package="controller_manager", executable="ros2_control_node", output="screen",
                  parameters=[robot_description, params])
        return [rsp, cm, RegisterEventHandler(OnProcessStart(target_action=cm, on_start=spawners))]

    world = os.path.join(scene_dir, "world.sdf") if scene else "empty.sdf"
    if scene and not os.path.isfile(world):
        raise RuntimeError("no world.sdf in %s: press 'Write scene' in the GUI first" % scene_dir)
    gz_args = " -r -v 3 {} --physics-engine {}".format(world, LaunchConfiguration("physics_engine").perform(context))
    if _true(context, "headless"):
        gz_args = " -s" + gz_args
    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])),
        launch_arguments={"gz_args": gz_args}.items())
    base = scene["base"] if scene else {"xyz": [0.0, 0.0, 0.0], "yaw": 0.0}
    spawn = Node(package="ros_gz_sim", executable="create", output="screen", parameters=[{"use_sim_time": True}],
                 arguments=["-topic", "robot_description", "-name", "rv4frl", "-x", str(base["xyz"][0]), "-y", str(base["xyz"][1]),
                            "-z", str(base["xyz"][2]), "-Y", str(base["yaw"])])
    slide = scene.get("slide") if scene else None
    mocap_arg = LaunchConfiguration("mocap").perform(context)
    mocap_on = (slide is not None) if mocap_arg == "auto" else mocap_arg.lower() == "true"
    bridge_args, remaps, extra = ["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"], [], []
    if slide is not None:       # ROS -> Gazebo: the commanded slide position; the table's joint position controller listens on it
        bridge_args.append("%s@std_msgs/msg/Float64]gz.msgs.Double" % slide["topic"])
    f = lambda name: float(LaunchConfiguration(name).perform(context))  # noqa: E731
    if mocap_on:
        # Gazebo -> ROS: world poses of the moving links; the mocap stand-in picks the tool (hand flange = TCP) and the table out of it
        bridge_args.append("/world/default/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V")
        remaps = [("/world/default/dynamic_pose/info", "/gz/dynamic_pose")]
        t = scene["table"]
        extra.append(Node(
            package="print_sim", executable="mocap_sim", output="screen",
            parameters=[{"use_sim_time": True, "input_topic": "/gz/dynamic_pose",
                         "tool_body": TOOL_BODY, "tool_offset_xyz": [0.0, 0.0, 0.0],
                         "table_body": "table_link" if slide is not None else "", "table_parent": "work_table",
                         "table_static": [float(t["center"][0]), float(t["center"][1]), float(t["top_z"]), float(t["yaw_deg"])],
                         "table_offset_xyz": [0.0, 0.0, float(t["size"][2]) / 2.0],
                         "latency": f("mocap_latency"), "pos_noise": f("mocap_pos_noise"), "rot_noise_deg": f("mocap_rot_noise_deg")}]))
    if slide is not None and LaunchConfiguration("slide_profile").perform(context) != "off":
        extra.append(Node(
            package="print_sim", executable="table_slide", output="screen",
            parameters=[{"use_sim_time": True, "topic": slide["topic"], "profile": LaunchConfiguration("slide_profile").perform(context),
                         "amplitude": f("slide_amplitude"), "period": f("slide_period"), "speed": f("slide_speed")}]))
    if slide is not None and _true(context, "servo"):
        # table-tracking servo: idle until /servo/enable is called (the GUI Engage button does that); tip = the hand flange (TCP)
        extra.append(Node(
            package="print_sim", executable="servo_node", name="servo", output="screen",
            parameters=[{"use_sim_time": True, "tip_link": TOOL_BODY, "tool_offset_xyz": [0.0, 0.0, 0.0],
                         "feedforward": _true(context, "servo_feedforward"),
                         "controller_topic": "/%s/joint_trajectory" % CONTROLLER,
                         "point_xyz": [0.0, 0.0, f("servo_point_z")],
                         "contract": LaunchConfiguration("servo_contract").perform(context),
                         "bench_file": LaunchConfiguration("servo_bench").perform(context),
                         "first_layer": int(LaunchConfiguration("servo_first_layer").perform(context)),
                         "layer_count": int(LaunchConfiguration("servo_layer_count").perform(context))}]))
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen", arguments=bridge_args, remappings=remaps)
    # package://melfa_description/... in the URDF is found by Gazebo through its resource path
    share_parent = os.path.dirname(get_package_share_directory("melfa_description"))
    return [AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", share_parent), rsp,
            RegisterEventHandler(OnProcessStart(target_action=rsp, on_start=gz)),
            RegisterEventHandler(OnProcessStart(target_action=rsp, on_start=spawn)),
            RegisterEventHandler(OnProcessStart(target_action=rsp, on_start=bridge)),
            RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=spawners))] + \
           ([RegisterEventHandler(OnProcessStart(target_action=rsp, on_start=extra))] if extra else [])


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="mock", description="mock (no simulator) or gazebo"),
        DeclareLaunchArgument("scene", default_value="", description="gazebo: folder with world.sdf and scene.json written by the GUI (empty = empty world)"),
        DeclareLaunchArgument("urdf", default_value="", description="plain URDF (default: melfa_description/urdf/rv4frl/rv4frl.urdf)"),
        DeclareLaunchArgument("home", default_value=",".join("%g" % v for v in HOME), description="start pose (rad) when there is no scene"),
        DeclareLaunchArgument("physics_engine", default_value=PHYSICS),
        DeclareLaunchArgument("spawn_at_home", default_value="true", description="false = start at all-zero joints instead of the saved home"),
        DeclareLaunchArgument("mocap", default_value="auto", description="mocap stand-in (/mocap/tool, /mocap/table); auto = on when the scene has a sliding table"),
        DeclareLaunchArgument("mocap_latency", default_value="0.0", description="s"),
        DeclareLaunchArgument("mocap_pos_noise", default_value="0.0", description="m per axis"),
        DeclareLaunchArgument("mocap_rot_noise_deg", default_value="0.0"),
        DeclareLaunchArgument("slide_profile", default_value="sine", description="sine, ramp, hold, or off (the GUI drives the table)"),
        DeclareLaunchArgument("slide_amplitude", default_value="0.10", description="m"),
        DeclareLaunchArgument("slide_period", default_value="12.0", description="s (sine)"),
        DeclareLaunchArgument("slide_speed", default_value="0.02", description="m/s (ramp)"),
        DeclareLaunchArgument("servo", default_value="false", description="start the table-tracking servo node (idle until /servo/enable)"),
        DeclareLaunchArgument("servo_feedforward", default_value="true"),
        DeclareLaunchArgument("servo_contract", default_value="", description="contract JSON to follow (empty = hold one point over the table)"),
        DeclareLaunchArgument("servo_bench", default_value="", description="bench.yaml with the part placement on the table"),
        DeclareLaunchArgument("servo_first_layer", default_value="0"),
        DeclareLaunchArgument("servo_layer_count", default_value="1", description="0 = all the rest"),
        DeclareLaunchArgument("servo_point_z", default_value="0.03", description="m, tracked point above the table top"),
        DeclareLaunchArgument("headless", default_value="false"),
        OpaqueFunction(function=launch_setup),
    ])
