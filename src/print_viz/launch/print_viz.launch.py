import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("print_viz")
    return LaunchDescription([
        DeclareLaunchArgument("contract", description="absolute path to a contract JSON"),
        DeclareLaunchArgument("axes_stride", default_value="20"),
        DeclareLaunchArgument("bench", default_value=os.path.join(share, "config", "bench.yaml")),
        Node(
            package="print_viz",
            executable="marker_node",
            name="print_viz",
            output="screen",
            parameters=[{
                "bench_file": LaunchConfiguration("bench"),
                "contract_path": LaunchConfiguration("contract"),
                "axes_stride": LaunchConfiguration("axes_stride"),
            }],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", os.path.join(share, "rviz", "print_viz.rviz")],
            output="screen",
        ),
    ])
