import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    overrides = {}                       # optional command-line overrides of the bench file
    for arg in ("part_x", "part_y", "part_yaw_deg"):
        if lc(arg) != "":
            overrides[arg] = float(lc(arg))
    base = lc("base_frame")                  # "" = the base_frame of the profile's ik_check block, else world
    if base == "":
        try:
            with open(lc("profile")) as f:
                base = str(yaml.safe_load(f)["ik_check"]["ros__parameters"]["base_frame"])
        except (OSError, KeyError, TypeError, yaml.YAMLError):
            base = "world"
    viz = Node(
        package="print_viz", executable="marker_node", name="print_viz", output="screen",
        parameters=[{
            "bench_file": lc("bench"),
            "contract_path": lc("contract"),
            "parent_frame": base,
            "axes_stride": int(lc("axes_stride")),
            **overrides,
        }],
    )
    check = Node(
        package="print_plan", executable="ik_check_node", name="ik_check", output="screen",
        parameters=[lc("profile"), {
            "bench_file": lc("bench"),
            "contract_path": lc("contract"),
            "start_layer": int(lc("start_layer")),
            "max_layers": int(lc("max_layers")),
            "close_gripper": lc("close_gripper").lower() == "true",
            "ik_stride": int(lc("ik_stride")),
            "seed_joints": lc("seed_joints"),
            "corner_d": float(lc("corner_d")),
            "printed_scene": lc("printed_scene"),
            "execute": lc("execute").lower() == "true",
            "base_frame": base,
            **overrides,
        }],
    )
    return [viz, check]


def generate_launch_description():
    default_profile = os.path.join(get_package_share_directory("print_plan"), "config", "xarm6.yaml")
    default_bench = os.path.join(get_package_share_directory("print_viz"), "config", "bench.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("contract", description="absolute path to a contract JSON"),
        DeclareLaunchArgument("profile", default_value=default_profile),
        DeclareLaunchArgument("bench", default_value=default_bench, description="work table and part placement (yaml)"),
        DeclareLaunchArgument("part_x", default_value="", description="override: part centre on the table, m"),
        DeclareLaunchArgument("part_y", default_value=""),
        DeclareLaunchArgument("part_yaw_deg", default_value=""),
        DeclareLaunchArgument("axes_stride", default_value="20"),
        DeclareLaunchArgument("start_layer", default_value="0"),
        DeclareLaunchArgument("max_layers", default_value="2"),
        DeclareLaunchArgument("ik_stride", default_value="5"),
        DeclareLaunchArgument("seed_joints", default_value="", description="q1,q2,... rad: start pose for the first IK (default: the current joint states)"),
        DeclareLaunchArgument("base_frame", default_value="", description="frame of the robot base (default: from the profile, else world)"),
        DeclareLaunchArgument("corner_d", default_value="0.002"),
        DeclareLaunchArgument("close_gripper", default_value="true"),
        DeclareLaunchArgument("printed_scene", default_value="below", description="below | all | off"),
        DeclareLaunchArgument("execute", default_value="false", description="also execute the sampled reference on the controller"),
        OpaqueFunction(function=_nodes),
    ])
