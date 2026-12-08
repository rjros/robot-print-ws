"""Drive the sliding work table: publish its commanded position (std_msgs/Float64, metres along the slide axis) at a fixed rate.

The topic is bridged to Gazebo's joint position controller on the table (sim.launch.py). Profiles: sine, ramp, hold
(print_sim.mocap_core.slide_profile). The table starts at 0 and waits `start_delay` seconds.
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64

from print_sim.mocap_core import slide_profile


class TableSlide(Node):
    def __init__(self):
        super().__init__("table_slide")
        P = self.declare_parameter
        P("topic", "/table/slide/cmd_pos")
        P("profile", "sine")
        P("amplitude", 0.10)
        P("period", 12.0)
        P("speed", 0.02)
        P("start_delay", 3.0)
        P("rate", 100.0)
        self.pub = self.create_publisher(Float64, self.get_parameter("topic").value, 10)
        self.t0 = None
        self.create_timer(1.0 / float(self.get_parameter("rate").value), self._tick)
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.get_logger().info("table slide: %s, amplitude %.3f m, period %.1f s, speed %.3f m/s, start after %.1f s"
                               % (g("profile"), g("amplitude"), g("period"), g("speed"), g("start_delay")))

    def _tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = now
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        m = Float64()
        m.data = float(slide_profile(now - self.t0, g("profile"), g("amplitude"), g("period"), g("speed"), g("start_delay")))
        self.pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = TableSlide()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
