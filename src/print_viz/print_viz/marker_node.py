"""Publish a contract JSON as RViz markers (planned path) + a static part frame.

Markers (all in the contract frame, default "part"):
  /print_viz/planned   one SPHERE_LIST per layer, diameter = bead width (deposit points)
  /print_viz/travel    LINE_LIST of travel moves (arriving at k == 0)
  /print_viz/axes      LINE_LIST of tool frames every `axes_stride` points: x red, y green, z blue
  /print_viz/bbox      LINE_LIST wireframe of the bounding box + text with its size in mm
"""
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ColorRGBA
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from print_viz.bench import Bench, declare_params, describe, yaw_quat
from print_viz.contract import layer_colour, load_contract


def _pt(v):
    return Point(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def _col(r, g, b, a=1.0):
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


def build_marker_arrays(c, axes_stride=20, axes_len=0.02, alpha=0.6, sphere_scale=1.0, frame=None):
    """Return dict name -> MarkerArray. Pure function of the contract (testable with stub msgs)."""
    frame = frame or c.frame_id
    bead = float(c.meta.get("bead_width_m", 0.006)) * sphere_scale
    layers = c.layers()
    out = {"planned": MarkerArray(), "travel": MarkerArray(), "axes": MarkerArray(), "bbox": MarkerArray()}

    for i, layer in enumerate(layers):
        m = Marker()
        m.header.frame_id = frame
        m.ns = "planned"
        m.id = int(layer)
        m.type = Marker.SPHERE_LIST
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = bead
        r, g, b = layer_colour(i, len(layers))
        m.color = _col(r, g, b, alpha)
        sel = np.where((c.layer == layer) & c.deposit)[0]
        m.points = [_pt(c.position[j]) for j in sel]
        out["planned"].markers.append(m)

    t = Marker()
    t.header.frame_id = frame
    t.ns = "travel"
    t.id = 0
    t.type = Marker.LINE_LIST
    t.action = Marker.ADD
    t.pose.orientation.w = 1.0
    t.scale.x = bead * 0.15
    t.color = _col(1.0, 1.0, 0.0, 0.8)
    for j in range(1, len(c)):
        if not c.deposit[j]:
            t.points.append(_pt(c.position[j - 1]))
            t.points.append(_pt(c.position[j]))
    out["travel"].markers.append(t)

    a = Marker()
    a.header.frame_id = frame
    a.ns = "axes"
    a.id = 0
    a.type = Marker.LINE_LIST
    a.action = Marker.ADD
    a.pose.orientation.w = 1.0
    a.scale.x = bead * 0.12
    idx = np.arange(0, len(c), max(1, int(axes_stride)))
    R = c.rotation_matrices(idx)
    colours = [_col(1, 0, 0), _col(0, 1, 0), _col(0, 0.3, 1)]
    for n, j in enumerate(idx):
        for ax in range(3):
            p0 = c.position[j]
            p1 = p0 + R[n][:, ax] * axes_len
            a.points.append(_pt(p0))
            a.points.append(_pt(p1))
            a.colors.append(colours[ax])
            a.colors.append(colours[ax])
    out["axes"].markers.append(a)

    lo, hi = c.bbox()
    b = Marker()
    b.header.frame_id = frame
    b.ns = "bbox"
    b.id = 0
    b.type = Marker.LINE_LIST
    b.action = Marker.ADD
    b.pose.orientation.w = 1.0
    b.scale.x = 0.002
    b.color = _col(1, 1, 1, 0.9)
    corners = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    for e0, e1 in edges:
        b.points.append(_pt(corners[e0]))
        b.points.append(_pt(corners[e1]))
    out["bbox"].markers.append(b)

    txt = Marker()
    txt.header.frame_id = frame
    txt.ns = "bbox_text"
    txt.id = 1
    txt.type = Marker.TEXT_VIEW_FACING
    txt.action = Marker.ADD
    txt.pose.position = _pt((lo + hi) / 2 * np.array([1, 1, 0]) + np.array([0, 0, hi[2] + 0.03]))
    txt.pose.orientation.w = 1.0
    txt.scale.z = 0.02
    txt.color = _col(1, 1, 1, 1)
    size = (hi - lo) * 1000.0
    txt.text = "bbox %.0f x %.0f x %.0f mm | %d pts, %d layers" % (size[0], size[1], size[2], len(c), len(layers))
    out["bbox"].markers.append(txt)
    return out


def build_table_markers(b, fit, frame="table"):
    """Table box, print-area outline and a text line, all in the `table` frame."""
    out = MarkerArray()
    box = Marker()
    box.header.frame_id = frame
    box.ns = "table"
    box.id = 0
    box.type = Marker.CUBE
    box.action = Marker.ADD
    box.pose.position.z = -b.table_height / 2.0
    box.pose.orientation.w = 1.0
    box.scale.x, box.scale.y, box.scale.z = b.table_length, b.table_width, b.table_height
    box.color = _col(0.55, 0.55, 0.6, 0.45)
    out.markers.append(box)

    hx, hy = b.print_area()
    area = Marker()
    area.header.frame_id = frame
    area.ns = "print_area"
    area.id = 0
    area.type = Marker.LINE_STRIP
    area.action = Marker.ADD
    area.pose.orientation.w = 1.0
    area.scale.x = 0.003
    area.color = _col(0.1, 0.9, 0.2, 0.95) if fit["fits"] else _col(1.0, 0.15, 0.1, 0.95)
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        area.points.append(_pt((sx * hx, sy * hy, 0.0015)))
    out.markers.append(area)

    txt = Marker()
    txt.header.frame_id = frame
    txt.ns = "table_text"
    txt.id = 0
    txt.type = Marker.TEXT_VIEW_FACING
    txt.action = Marker.ADD
    txt.pose.position = _pt((0.0, -b.table_width / 2.0 - 0.03, 0.0))
    txt.pose.orientation.w = 1.0
    txt.scale.z = 0.02
    txt.color = _col(1, 1, 1, 1)
    txt.text = "part fits on the table" if fit["fits"] else "PART DOES NOT FIT ON THE TABLE"
    out.markers.append(txt)
    return out


class PrintViz(Node):
    def __init__(self):
        super().__init__("print_viz")
        self.declare_parameter("contract_path", "")
        self.declare_parameter("parent_frame", "world")
        self.declare_parameter("axes_stride", 20)
        self.declare_parameter("axes_length", 0.02)
        self.declare_parameter("alpha", 0.6)
        self.declare_parameter("sphere_scale", 1.0)
        self.declare_parameter("republish_hz", 1.0)   # 0 = publish once (latched only)
        self.declare_parameter("table_pose_topic", "")   # e.g. /mocap/table: the `table` frame follows this pose (sliding table)
        declare_params(self)                          # table and part placement (config/bench.yaml)

        path = self.get_parameter("contract_path").value
        if not path:
            raise RuntimeError("parameter contract_path is required")
        c = load_contract(path)
        self.get_logger().info("loaded %s: %d points, %d layers, frame '%s'" % (path, len(c), len(c.layers()), c.frame_id))

        parent = self.get_parameter("parent_frame").value
        bench = Bench.from_node(self)
        lo, hi = c.bbox()
        fit = bench.fit(lo, hi)
        msg = describe(bench, fit)
        if fit["fits"]:
            self.get_logger().info(msg)
        else:
            self.get_logger().error(msg)
        self._tf = StaticTransformBroadcaster(self)
        stamp = self.get_clock().now().to_msg()
        live = self.get_parameter("table_pose_topic").value
        tfs = [self._ts(stamp, "table", c.frame_id, bench.T_table_part(lo, hi), bench.part_yaw_deg)]
        if live:
            # the table moves: world -> table comes from the pose topic (mocap), the part stays fixed on the table
            self._dyn = TransformBroadcaster(self)
            self._parent, self._warned_frame = parent, False
            self.create_subscription(PoseStamped, live, self._on_table_pose, 10)
            self.get_logger().info("table frame follows %s" % live)
        else:
            tfs.insert(0, self._ts(stamp, parent, "table", bench.T_world_table(), bench.table_yaw_deg))
        self._tf.sendTransform(tfs)
        Tw = bench.T_world_part(lo, hi)
        self.get_logger().info("part origin in %s: [%.3f, %.3f, %.3f], yaw %.1f deg" % (
            parent, Tw[0, 3], Tw[1, 3], Tw[2, 3], bench.table_yaw_deg + bench.part_yaw_deg))

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        arrays = build_marker_arrays(
            c,
            axes_stride=self.get_parameter("axes_stride").value,
            axes_len=self.get_parameter("axes_length").value,
            alpha=self.get_parameter("alpha").value,
            sphere_scale=self.get_parameter("sphere_scale").value,
        )
        arrays["table"] = build_table_markers(bench, fit)
        self._pubs = {}
        self._arrays = arrays
        for name, arr in arrays.items():
            pub = self.create_publisher(MarkerArray, "print_viz/" + name, qos)
            pub.publish(arr)
            self._pubs[name] = pub
        hz = float(self.get_parameter("republish_hz").value)
        if hz > 0:
            # RViz displays with the default Volatile QoS miss the one latched message; resend periodically
            self._timer = self.create_timer(1.0 / hz, self._republish)
        self.get_logger().info("published markers (latched%s): %s" % (
            ", republished at %.1f Hz" % hz if hz > 0 else "", ", ".join(arrays)))

    def _on_table_pose(self, msg):
        """Pose of the table frame (centre of the top surface) in the parent frame, from the mocap or its stand-in."""
        if msg.header.frame_id and msg.header.frame_id != self._parent and not self._warned_frame:
            self._warned_frame = True
            self.get_logger().warn("table pose is in frame '%s', not '%s': it is used as is. Publish a static transform and "
                                   "give the pose in %s." % (msg.header.frame_id, self._parent, self._parent))
        ts = TransformStamped()
        ts.header.stamp = msg.header.stamp
        ts.header.frame_id = self._parent
        ts.child_frame_id = "table"
        ts.transform.translation.x, ts.transform.translation.y, ts.transform.translation.z = (
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        ts.transform.rotation = msg.pose.orientation
        self._dyn.sendTransform(ts)

    @staticmethod
    def _ts(stamp, parent, child, T, yaw_deg):
        ts = TransformStamped()
        ts.header.stamp = stamp
        ts.header.frame_id = parent
        ts.child_frame_id = child
        ts.transform.translation.x, ts.transform.translation.y, ts.transform.translation.z = [float(v) for v in T[:3, 3]]
        q = yaw_quat(yaw_deg)
        ts.transform.rotation.x, ts.transform.rotation.y, ts.transform.rotation.z, ts.transform.rotation.w = q
        return ts

    def _republish(self):
        for name, arr in self._arrays.items():
            self._pubs[name].publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = PrintViz()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
