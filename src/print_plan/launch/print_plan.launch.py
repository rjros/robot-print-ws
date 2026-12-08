import os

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
    viz = Node(
        package="print_viz", executable="marker_node", name="print_viz", output="screen",
        parameters=[{
            "bench_file": lc("bench"),
            "contract_path": lc("contract"),
            "parent_frame": "world",
            "axes_stride": int(lc("axes_stride")),
            "table_pose_topic": lc("table_pose_topic"),
            "use_sim_time": lc("use_sim_time").lower() == "true",
            **overrides,
        }],
    )
    plan = Node(
        package="print_plan", executable="plan_node", name="print_plan", output="screen",
        parameters=[lc("profile"), {
            "bench_file": lc("bench"),
            "contract_path": lc("contract"),
            "execute": lc("execute").lower() == "true",
            "max_layers": int(lc("max_layers")),
            "start_layer": int(lc("start_layer")),
            "use_sim_time": lc("use_sim_time").lower() == "true",
            "close_gripper": lc("close_gripper").lower() == "true",
            **overrides,
        }],
    )
    return [viz, plan]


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
        DeclareLaunchArgument("table_pose_topic", default_value="", description="e.g. /mocap/table: the table and part frames follow it (sliding table)"),
        DeclareLaunchArgument("execute", default_value="false"),
        DeclareLaunchArgument("max_layers", default_value="0"),
        DeclareLaunchArgument("start_layer", default_value="0"),
        DeclareLaunchArgument("use_sim_time", default_value="false", description="true when move_group runs on Gazebo time"),
        DeclareLaunchArgument("close_gripper", default_value="true"),
        OpaqueFunction(function=_nodes),
    ])
