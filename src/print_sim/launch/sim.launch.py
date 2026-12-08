#!/usr/bin/env python3
"""Gazebo with the prepared scene: our world.sdf, the arm at the base pose of scene.json, controllers loaded.

    ros2 launch print_sim sim.launch.py scene:=<folder with world.sdf and scene.json> [dof:=6] [add_gripper:=false]

Adapted from xarm_gazebo/launch/_robot_beside_table_gazebo.launch.py (UFACTORY, BSD): the same xacro and ros2_control
parameters, but the world, the spawn pose and the controller start-up are ours (that launch fixes the world to
table_gz.world, spawns the arm at (-0.2, -0.5, 1.021) and only loads controllers with load_controller:=true).
"""
import json
import os
from pathlib import Path

import yaml

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit, OnProcessStart
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from print_sim.urdf_tools import with_initial_positions
from uf_ros_lib.uf_robot_utils import generate_ros2_control_params_temp_file, get_xacro_content

PHYSICS = "gz-physics-bullet-featherstone-plugin"


def launch_setup(context, *args, **kwargs):
    scene_dir = os.path.abspath(os.path.expanduser(LaunchConfiguration("scene").perform(context)))
    world = os.path.join(scene_dir, "world.sdf")
    with open(os.path.join(scene_dir, "scene.json")) as f:
        scene = json.load(f)
    if not os.path.isfile(world):
        raise RuntimeError("no world.sdf in %s: press 'Write scene' in the GUI first" % scene_dir)

    prefix = LaunchConfiguration("prefix", default="")
    hw_ns = LaunchConfiguration("hw_ns", default="xarm")
    limited = LaunchConfiguration("limited", default=False)
    effort_control = LaunchConfiguration("effort_control", default=False)
    velocity_control = LaunchConfiguration("velocity_control", default=False)
    add_gripper = LaunchConfiguration("add_gripper", default=False)
    add_vacuum_gripper = LaunchConfiguration("add_vacuum_gripper", default=False)
    add_bio_gripper = LaunchConfiguration("add_bio_gripper", default=False)
    dof = LaunchConfiguration("dof", default=6)
    robot_type = LaunchConfiguration("robot_type", default="xarm")
    gripper_version = LaunchConfiguration("gripper_version", default="G1")
    add_realsense_d435i = LaunchConfiguration("add_realsense_d435i", default=False)
    add_d435i_links = LaunchConfiguration("add_d435i_links", default=True)
    model1300 = LaunchConfiguration("model1300", default=False)
    robot_sn = LaunchConfiguration("robot_sn", default="")
    attach_to = LaunchConfiguration("attach_to", default="world")
    attach_xyz = LaunchConfiguration("attach_xyz", default='"0 0 0"')
    attach_rpy = LaunchConfiguration("attach_rpy", default='"0 0 0"')
    add_other_geometry = LaunchConfiguration("add_other_geometry", default=False)
    geometry_type = LaunchConfiguration("geometry_type", default="box")
    geometry_mass = LaunchConfiguration("geometry_mass", default=0.1)
    geometry_height = LaunchConfiguration("geometry_height", default=0.1)
    geometry_radius = LaunchConfiguration("geometry_radius", default=0.1)
    geometry_length = LaunchConfiguration("geometry_length", default=0.1)
    geometry_width = LaunchConfiguration("geometry_width", default=0.1)
    geometry_mesh_filename = LaunchConfiguration("geometry_mesh_filename", default="")
    geometry_mesh_origin_xyz = LaunchConfiguration("geometry_mesh_origin_xyz", default='"0 0 0"')
    geometry_mesh_origin_rpy = LaunchConfiguration("geometry_mesh_origin_rpy", default='"0 0 0"')
    geometry_mesh_tcp_xyz = LaunchConfiguration("geometry_mesh_tcp_xyz", default='"0 0 0"')
    geometry_mesh_tcp_rpy = LaunchConfiguration("geometry_mesh_tcp_rpy", default='"0 0 0"')
    kinematics_suffix = LaunchConfiguration("kinematics_suffix", default="")
    ros_namespace = LaunchConfiguration("ros_namespace", default="").perform(context)
    ros2_control_plugin = "gz_ros2_control/GazeboSimSystem"

    robot_type_s = robot_type.perform(context)
    xarm_type = "{}{}".format(robot_type_s, dof.perform(context) if robot_type_s in ("xarm", "lite") else "")
    gripper_on = add_gripper.perform(context) in ("True", "true")

    ros2_control_params = generate_ros2_control_params_temp_file(
        os.path.join(get_package_share_directory("xarm_controller"), "config", "{}_controllers.yaml".format(xarm_type)),
        prefix=prefix.perform(context), add_gripper=gripper_on,
        add_bio_gripper=add_bio_gripper.perform(context) in ("True", "true"),
        ros_namespace=ros_namespace, update_rate=1000, use_sim_time=True, robot_type=robot_type_s)
    moveit_on = LaunchConfiguration("moveit").perform(context) in ("True", "true")
    extra = []
    if moveit_on:
        # the same MoveIt configuration the stock xarm6_moveit_gazebo launch builds (limited joint limits, fake_controllers.yaml
        # = xarm6_traj_controller), shared with Gazebo as its robot_description, plus move_group from _robot_moveit_common2
        from uf_ros_lib.moveit_configs_builder import MoveItConfigsBuilder
        mc = MoveItConfigsBuilder(
            context=context, controllers_name="fake_controllers", dof=dof, robot_type=robot_type, prefix=prefix, hw_ns=hw_ns,
            limited=LaunchConfiguration("limited", default=True), effort_control=effort_control,
            velocity_control=velocity_control, model1300=model1300, robot_sn=robot_sn, attach_to=attach_to,
            attach_xyz=attach_xyz, attach_rpy=attach_rpy, mesh_suffix=LaunchConfiguration("mesh_suffix", default="stl"),
            kinematics_suffix=kinematics_suffix, ros2_control_plugin=ros2_control_plugin,
            ros2_control_params=ros2_control_params, gripper_version=gripper_version, add_gripper=add_gripper,
            add_vacuum_gripper=add_vacuum_gripper, add_bio_gripper=add_bio_gripper, add_realsense_d435i=add_realsense_d435i,
            add_d435i_links=add_d435i_links, add_other_geometry=add_other_geometry, geometry_type=geometry_type,
            geometry_mass=geometry_mass, geometry_height=geometry_height, geometry_radius=geometry_radius,
            geometry_length=geometry_length, geometry_width=geometry_width, geometry_mesh_filename=geometry_mesh_filename,
            geometry_mesh_origin_xyz=geometry_mesh_origin_xyz, geometry_mesh_origin_rpy=geometry_mesh_origin_rpy,
            geometry_mesh_tcp_xyz=geometry_mesh_tcp_xyz, geometry_mesh_tcp_rpy=geometry_mesh_tcp_rpy,
        ).to_moveit_configs()
        moveit_dict = mc.to_dict()
        robot_description = {"robot_description": moveit_dict["robot_description"]}
        extra.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare("xarm_moveit_config"), "launch",
                                                                "_robot_moveit_common2.launch.py"])),
            launch_arguments={"prefix": prefix, "attach_to": attach_to, "attach_xyz": attach_xyz, "attach_rpy": attach_rpy,
                              "no_gui_ctrl": "true", "show_rviz": LaunchConfiguration("rviz"), "use_sim_time": "true",
                              "moveit_config_dump": yaml.dump(moveit_dict)}.items()))
    else:
        robot_description = {"robot_description": get_xacro_content(
            context, xacro_file=Path(get_package_share_directory("xarm_description")) / "urdf" / "xarm_device.urdf.xacro",
            dof=dof, robot_type=robot_type, prefix=prefix, hw_ns=hw_ns, limited=limited, effort_control=effort_control,
            velocity_control=velocity_control, model1300=model1300, robot_sn=robot_sn, attach_to=attach_to,
            attach_xyz=attach_xyz, attach_rpy=attach_rpy, kinematics_suffix=kinematics_suffix,
            ros2_control_plugin=ros2_control_plugin, ros2_control_params=ros2_control_params,
            gripper_version=gripper_version, add_gripper=add_gripper, add_vacuum_gripper=add_vacuum_gripper,
            add_bio_gripper=add_bio_gripper, add_realsense_d435i=add_realsense_d435i, add_d435i_links=add_d435i_links,
            add_other_geometry=add_other_geometry, geometry_type=geometry_type, geometry_mass=geometry_mass,
            geometry_height=geometry_height, geometry_radius=geometry_radius, geometry_length=geometry_length,
            geometry_width=geometry_width, geometry_mesh_filename=geometry_mesh_filename,
            geometry_mesh_origin_xyz=geometry_mesh_origin_xyz, geometry_mesh_origin_rpy=geometry_mesh_origin_rpy,
            geometry_mesh_tcp_xyz=geometry_mesh_tcp_xyz, geometry_mesh_tcp_rpy=geometry_mesh_tcp_rpy)}

    # start the joints at the saved home pose (initial_value on the ros2_control state interfaces)
    home_map = dict(zip(scene["robot"]["joint_names"], scene["robot"]["home"]))
    grip = scene["robot"].get("gripper") if gripper_on else None
    if grip:
        home_map[grip["joint"]] = grip["closed"]          # the GUI shows the gripper closed: start the sim the same way
    if LaunchConfiguration("spawn_at_home").perform(context) in ("True", "true"):
        text, done = with_initial_positions(robot_description["robot_description"], home_map)
        robot_description = {"robot_description": text}
        print("[print_sim] initial_value set for joints: %s" % (", ".join(done) or "none (no position state interfaces found)"))

    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
               parameters=[{"use_sim_time": True}, robot_description],
               remappings=[("/tf", "tf"), ("/tf_static", "tf_static")])

    gz_args = " -r -v 3 {} --physics-engine {}".format(world, LaunchConfiguration("physics_engine").perform(context))
    if LaunchConfiguration("headless").perform(context) in ("True", "true"):
        gz_args = " -s" + gz_args
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])),
        launch_arguments={"gz_args": gz_args}.items())

    base = scene["base"]
    spawn = Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-topic", "robot_description", "-name", "UF_ROBOT",
                            "-x", str(base["xyz"][0]), "-y", str(base["xyz"][1]), "-z", str(base["xyz"][2]),
                            "-Y", str(base["yaw"])],
                 parameters=[{"use_sim_time": True}])
    slide = scene.get("slide")
    mocap_arg = LaunchConfiguration("mocap").perform(context)
    mocap_on = (slide is not None) if mocap_arg == "auto" else mocap_arg in ("True", "true")
    bridge_args = ["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]
    remaps = []
    mocap_nodes = []
    if slide is not None:
        # ROS -> Gazebo: the commanded slide position; the table's joint position controller listens on it
        bridge_args.append("%s@std_msgs/msg/Float64]gz.msgs.Double" % slide["topic"])
    if mocap_on:
        # Gazebo -> ROS: world poses of all moving links (the mocap stand-in picks the tool and table bodies out of it)
        bridge_args.append("/world/default/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V")
        remaps = [("/world/default/dynamic_pose/info", "/gz/dynamic_pose")]
        t = scene["table"]
        mocap_nodes.append(Node(
            package="print_sim", executable="mocap_sim", output="screen",
            parameters=[{"use_sim_time": True, "input_topic": "/gz/dynamic_pose",
                         "table_body": "table_link" if slide is not None else "",
                         "table_parent": "work_table",
                         "table_static": [float(t["center"][0]), float(t["center"][1]), float(t["top_z"]), float(t["yaw_deg"])],
                         "table_offset_xyz": [0.0, 0.0, float(t["size"][2]) / 2.0],
                         "latency": float(LaunchConfiguration("mocap_latency").perform(context)),
                         "pos_noise": float(LaunchConfiguration("mocap_pos_noise").perform(context)),
                         "rot_noise_deg": float(LaunchConfiguration("mocap_rot_noise_deg").perform(context))}]))
    if slide is not None and LaunchConfiguration("slide_profile").perform(context) != "off":
        mocap_nodes.append(Node(
            package="print_sim", executable="table_slide", output="screen",
            parameters=[{"use_sim_time": True, "topic": slide["topic"],
                         "profile": LaunchConfiguration("slide_profile").perform(context),
                         "amplitude": float(LaunchConfiguration("slide_amplitude").perform(context)),
                         "period": float(LaunchConfiguration("slide_period").perform(context)),
                         "speed": float(LaunchConfiguration("slide_speed").perform(context))}]))
    if slide is not None and LaunchConfiguration("servo").perform(context) in ("True", "true"):
        # stage 2a servo: idle until /servo/enable is called (the GUI Engage button does that)
        mocap_nodes.append(Node(
            package="print_sim", executable="servo_node", name="servo", output="screen",
            parameters=[{"use_sim_time": True,
                         "feedforward": LaunchConfiguration("servo_feedforward").perform(context) in ("True", "true"),
                         "controller_topic": "/{}{}_traj_controller/joint_trajectory".format(prefix.perform(context), xarm_type),
                         "point_xyz": [0.0, 0.0, float(LaunchConfiguration("servo_point_z").perform(context))],
                         "contract": LaunchConfiguration("servo_contract").perform(context),
                         "bench_file": LaunchConfiguration("servo_bench").perform(context),
                         "first_layer": int(LaunchConfiguration("servo_first_layer").perform(context)),
                         "layer_count": int(LaunchConfiguration("servo_layer_count").perform(context))}]))
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", arguments=bridge_args, remappings=remaps, output="screen")

    controllers = ["joint_state_broadcaster", "{}{}_traj_controller".format(prefix.perform(context), xarm_type)]
    if gripper_on:
        controllers.append("{}{}_gripper_traj_controller".format(prefix.perform(context), robot_type_s))
    spawners = [Node(package="controller_manager", executable="spawner", output="screen",
                     arguments=[c, "--controller-manager", "{}/controller_manager".format(ros_namespace)],
                     parameters=[{"use_sim_time": True}]) for c in controllers]

    # go to the saved home pose from scene.json once the arm controller is active (the arm spawns at all zeros)
    home = scene["robot"]["home"]
    names = scene["robot"]["joint_names"]
    after_arm = []
    if LaunchConfiguration("go_home").perform(context) in ("True", "true") and any(abs(v) > 1e-6 for v in home):
        seconds = max(3.0, max(abs(v) for v in home) / 0.4)
        msg = "{{joint_names: [{}], points: [{{positions: [{}], velocities: [{}], time_from_start: {{sec: {}, nanosec: {}}}}}]}}".format(
            ", ".join(names), ", ".join("%.6f" % v for v in home), ", ".join("0.0" for _ in home),
            int(seconds), int((seconds % 1.0) * 1e9))
        after_arm = [ExecuteProcess(
            cmd=["ros2", "topic", "pub", "--once", "-w", "1", "/{}{}_traj_controller/joint_trajectory".format(prefix.perform(context), xarm_type),
                 "trajectory_msgs/msg/JointTrajectory", msg], output="screen")]

    after_grip = []
    if grip and LaunchConfiguration("go_home").perform(context) in ("True", "true") and abs(grip["closed"]) > 1e-6:
        gmsg = "{{joint_names: [{}], points: [{{positions: [{:.6f}], velocities: [0.0], time_from_start: {{sec: 2, nanosec: 0}}}}]}}".format(
            grip["joint"], grip["closed"])
        after_grip = [ExecuteProcess(
            cmd=["ros2", "topic", "pub", "--once", "-w", "1", "/{}{}_gripper_traj_controller/joint_trajectory".format(prefix.perform(context), robot_type_s),
                 "trajectory_msgs/msg/JointTrajectory", gmsg], output="screen")]

    return [
        RegisterEventHandler(OnProcessStart(target_action=rsp, on_start=gazebo)),
        RegisterEventHandler(OnProcessStart(target_action=rsp, on_start=spawn)),
        RegisterEventHandler(OnProcessStart(target_action=rsp, on_start=bridge)),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=spawners)),
        rsp,
    ] + extra + ([RegisterEventHandler(OnProcessExit(target_action=spawners[1], on_exit=after_arm))] if after_arm else []) \
      + ([RegisterEventHandler(OnProcessExit(target_action=spawners[2], on_exit=after_grip))] if after_grip else []) \
      + ([RegisterEventHandler(OnProcessStart(target_action=rsp, on_start=mocap_nodes))] if mocap_nodes else [])


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scene", description="folder with world.sdf and scene.json written by the GUI"),
        DeclareLaunchArgument("physics_engine", default_value=PHYSICS),
        DeclareLaunchArgument("moveit", default_value="true", description="also start move_group (needed for plan_node)"),
        DeclareLaunchArgument("rviz", default_value="false", description="true = RViz with MotionPlanning"),
        DeclareLaunchArgument("spawn_at_home", default_value="true", description="start the joints at the saved home pose"),
        DeclareLaunchArgument("go_home", default_value="true", description="move to the saved home pose once the arm controller is active"),
        DeclareLaunchArgument("headless", default_value="false", description="true = server only, no Gazebo window"),
        DeclareLaunchArgument("mocap", default_value="auto", description="mocap stand-in (/mocap/tool, /mocap/table); auto = on when the scene has a sliding table"),
        DeclareLaunchArgument("mocap_latency", default_value="0.0", description="s"),
        DeclareLaunchArgument("mocap_pos_noise", default_value="0.0", description="m per axis"),
        DeclareLaunchArgument("mocap_rot_noise_deg", default_value="0.0"),
        DeclareLaunchArgument("slide_profile", default_value="sine", description="sine, ramp, hold, or off (no table_slide node: the GUI or a command drives the table)"),
        DeclareLaunchArgument("servo", default_value="false", description="start the table-tracking servo node (idle until /servo/enable)"),
        DeclareLaunchArgument("servo_feedforward", default_value="true"),
        DeclareLaunchArgument("servo_contract", default_value="", description="contract JSON to follow (empty = hold one point over the table)"),
        DeclareLaunchArgument("servo_bench", default_value="", description="bench.yaml with the part placement on the table"),
        DeclareLaunchArgument("servo_first_layer", default_value="0"),
        DeclareLaunchArgument("servo_layer_count", default_value="1", description="0 = all the rest"),
        DeclareLaunchArgument("servo_point_z", default_value="0.03", description="m, tracked point above the table top"),
        DeclareLaunchArgument("slide_amplitude", default_value="0.10", description="m"),
        DeclareLaunchArgument("slide_period", default_value="12.0", description="s (sine)"),
        DeclareLaunchArgument("slide_speed", default_value="0.02", description="m/s (ramp)"),
        OpaqueFunction(function=launch_setup),
    ])
