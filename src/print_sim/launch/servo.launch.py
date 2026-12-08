"""Stage 2a: hold the tool over a point of the sliding table. Needs the simulation up (mocap_sim running).
    ros2 launch print_sim servo.launch.py feedforward:=true
    ros2 service call /servo/enable std_srvs/srv/SetBool "{data: true}"
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration as L
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    def f(name, kind=float):
        return ParameterValue(L(name), value_type=kind)
    args = [("feedforward", "true"), ("gain", "4.0"), ("vmax", "0.10"), ("predict", "0.0"), ("point_xyz", "[0.0, 0.0, 0.03]"),
            ("orientation", "vertical"), ("contract", ""), ("bench_file", ""), ("first_layer", "0"), ("layer_count", "1"), ("controller_topic", "/xarm6_traj_controller/joint_trajectory")]
    return LaunchDescription([DeclareLaunchArgument(n, default_value=d) for n, d in args] + [
        Node(package="print_sim", executable="servo_node", name="servo", output="screen", parameters=[{
            "use_sim_time": True, "feedforward": f("feedforward", bool), "gain": f("gain"), "vmax": f("vmax"),
            "predict": f("predict"), "orientation": L("orientation"), "controller_topic": L("controller_topic"),
            "point_xyz": ParameterValue(L("point_xyz")), "contract": L("contract"), "bench_file": L("bench_file"),
            "first_layer": f("first_layer", int), "layer_count": f("layer_count", int)}])])
