"""Mocap stand-in: publish the pose of the tool and of the work table as a motion-capture system would, from Gazebo's world poses.

    /mocap/tool   geometry_msgs/PoseStamped   pose of the tool point (pivot of the tool body)
    /mocap/table  geometry_msgs/PoseStamped   pose of the table frame (centre of the table top, x along the length, z up)

Input: by default the Gazebo pose stream read directly with the Python gz transport (`gz_topic`, body names intact). The ros_gz
bridge copy on `input_topic` (tf2_msgs/TFMessage) is only a fallback: that conversion drops the body names. These are the
physics poses of the links, not forward kinematics from the joint states, so joint lag and contact deflection are included.
Real mocap later: a driver publishes the same two topics and nothing downstream changes.

Imperfections (all off by default): rate, latency, position / orientation noise, dropouts.
"""
import threading

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from tf2_msgs.msg import TFMessage

from print_sim import mocap_core as mc


class MocapSim(Node):
    def __init__(self):
        super().__init__("mocap_sim")
        P = self.declare_parameter
        P("source", "auto")                      # auto | gz (Python gz transport) | ros (bridged TFMessage, names are lost)
        P("gz_topic", "/world/default/dynamic_pose/info")
        P("input_topic", "/gz/dynamic_pose")
        P("frame", "world")                      # frame of the published poses; "world" = no mocap-to-arm calibration needed
        P("frame_xyz", [0.0, 0.0, 0.0])          # pose of `frame` in the world (mocap origin); non-identity needs a static TF
        P("frame_rpy", [0.0, 0.0, 0.0])
        P("tool_body", "link6")                  # link whose pose is the tool body (the gripper is lumped into link6)
        P("tool_offset_xyz", [0.0, 0.0, 0.172])  # body -> pivot (tool point), as set in the mocap software
        P("tool_offset_rpy", [0.0, 0.0, 0.0])
        P("tool_parent", "")                     # model that link poses are relative to, "" = world (robot at the world origin)
        P("table_body", "table_link")            # "" = static table: use table_static
        P("table_parent", "work_table")          # Gazebo reports links relative to their model: world = model @ link
        P("table_offset_xyz", [0.0, 0.0, 0.05])  # body (box centre) -> pivot (centre of the table top)
        P("table_static", [0.5, 0.0, 0.1, 0.0])  # x, y, z of the table top centre, yaw in degrees (used if table_body is "")
        P("rate", 120.0)
        P("latency", 0.0)                        # s
        P("pos_noise", 0.0)                      # m, per axis
        P("rot_noise_deg", 0.0)                  # deg, per axis
        P("dropout", 0.0)                        # probability that a frame is not published
        P("seed", 1)
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.rng = np.random.default_rng(int(g("seed")))
        self.T_mw = np.linalg.inv(mc.offset_T(g("frame_xyz"), g("frame_rpy")))     # world -> mocap frame
        self.tool_off = mc.offset_T(g("tool_offset_xyz"), g("tool_offset_rpy"))
        self.table_off = mc.offset_T(g("table_offset_xyz"))
        self.tool_line, self.table_line = mc.DelayLine(), mc.DelayLine()
        self.seen, self.cache, self.warned, self.t0 = set(), {}, False, self.get_clock().now()
        self.pub_tool = self.create_publisher(PoseStamped, "/mocap/tool", 10)
        self.pub_table = self.create_publisher(PoseStamped, "/mocap/table", 10)
        self.lock, self.gz_node, self.source = threading.Lock(), None, "ros"
        if g("source") in ("auto", "gz"):
            try:
                from gz.msgs10.pose_v_pb2 import Pose_V
                from gz.transport13 import Node as GzNode
                self.gz_node = GzNode()
                if not self.gz_node.subscribe(Pose_V, g("gz_topic"), self._on_gz):
                    raise RuntimeError("subscribe to %s failed" % g("gz_topic"))
                self.source = "gz"
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn("gz transport not usable (%s)" % e)
                if g("source") == "gz":
                    raise
        if self.source == "ros":
            self.create_subscription(TFMessage, g("input_topic"), self._on_poses, 10)
        self.get_logger().info("mocap_sim: pose source = %s" % self.source)
        self.create_timer(1.0 / max(float(g("rate")), 1.0), self._tick)
        if not g("table_body"):
            x, y, z, yaw = [float(v) for v in g("table_static")]
            self.T_static = mc.offset_T([x, y, z], [0.0, 0.0, np.radians(yaw)])
        self.get_logger().info("mocap_sim: tool body '%s', table body '%s', %.0f Hz, latency %.0f ms, noise %.1f mm / %.2f deg, "
                               "dropout %.0f %%" % (g("tool_body"), g("table_body") or "(static)", g("rate"), 1e3 * g("latency"),
                                                    1e3 * g("pos_noise"), g("rot_noise_deg"), 100 * g("dropout")))

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_gz(self, msg):  # runs in a gz transport thread
        poses = [(p.name, [p.position.x, p.position.y, p.position.z],
                  [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]) for p in msg.pose]
        self._store(poses)

    def _on_poses(self, msg):
        self._store([(t.child_frame_id, [t.transform.translation.x, t.transform.translation.y, t.transform.translation.z],
                      [t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w])
                     for t in msg.transforms])

    def _store(self, poses):
        with self.lock:
            self._store_locked(poses)

    def _store_locked(self, poses):
        for n, p, q in poses:  # the stream may carry only the bodies that changed: keep the latest of each
            self.seen.add(n)
            self.cache[n] = (n, p, q)
        now = self._now()
        allp = list(self.cache.values())
        for body, parent, off, line in ((self.get_parameter("tool_body").value, self.get_parameter("tool_parent").value,
                                         self.tool_off, self.tool_line),
                                        (self.get_parameter("table_body").value, self.get_parameter("table_parent").value,
                                         self.table_off, self.table_line)):
            if not body:
                continue
            T = mc.find_body(allp, body)
            if T is None:
                continue
            if parent:
                Tp = mc.find_body(allp, parent)
                if Tp is None:
                    continue
                T = Tp @ T
            line.push(now, T @ off)

    def _publish(self, pub, T_world):
        T = self.T_mw @ mc.jitter(T_world, self.rng, float(self.get_parameter("pos_noise").value),
                                  np.radians(float(self.get_parameter("rot_noise_deg").value)))
        m = PoseStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.get_parameter("frame").value
        m.pose.position.x, m.pose.position.y, m.pose.position.z = [float(v) for v in T[:3, 3]]
        q = mc.R_to_quat(T[:3, :3])
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = [float(v) for v in q]
        pub.publish(m)

    def _tick(self):
        now, lat = self._now(), float(self.get_parameter("latency").value)
        if not self.warned and (self.get_clock().now() - self.t0).nanoseconds > 6e9:
            self.warned = True
            if self.tool_line.get(now) is None or (self.get_parameter("table_body").value and self.table_line.get(now) is None):
                with self.lock:
                    names = ", ".join(sorted(n for n in self.seen if n)) or "none (is the bridge up?)"
                self.get_logger().warn("no pose for the tool or table body yet. Bodies in the Gazebo stream: %s. Set tool_body / "
                                       "table_body to one of these names." % names)
        if self.rng.random() < float(self.get_parameter("dropout").value):
            return
        with self.lock:
            tool = self.tool_line.get(now, lat)
            table = self.table_line.get(now, lat) if self.get_parameter("table_body").value else self.T_static
        if tool is not None:
            self._publish(self.pub_tool, tool)
        if table is not None:
            self._publish(self.pub_table, table)


def main(args=None):
    rclpy.init(args=args)
    node = MocapSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
