"""Hold the tool point over a fixed point of the (moving) work table. Stage 2a of the visual-servoing work.

Reads ONLY mocap: /mocap/tool and /mocap/table (+ joint states and the URDF for the kinematics). Each cycle:
    desired tool point = table pose (filtered, predicted) * point_xyz          (point_xyz is in the table-top frame)
    velocity = [feedforward] table velocity + gain * (desired - measured tool point)
    joint velocities = damped least squares on the Jacobian of the tool point; integrated into a commanded joint position
    sent as a one-point trajectory to the arm's joint trajectory controller.
Path mode (parameter `contract` set): after the approach the tool follows the contract's paths (sampled like print_plan, lifted travel
between them) in the part frame carried by the table: target = table pose * T_table_part * path point. Progress pauses while the
tracking error exceeds `gate`, so a path never runs ahead of the arm.
Use `ros2 service call /servo/enable std_srvs/srv/SetBool "{data: true}"` to engage (it first approaches at `vmax`).
Live parameters: feedforward, gain, vmax, predict, lookahead, point_xyz. Error is on /servo/error and in the CSV log.
"""
import csv
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Int32, String
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from print_sim import mocap_core as mc
from print_sim import servo_core as sc
from print_sim import servo_path as sp


class Servo(Node):
    def __init__(self):
        super().__init__("servo")
        P = self.declare_parameter
        P("description_topic", "/robot_description")
        P("urdf_file", "")                                     # used instead of the topic when set
        P("tip_link", "link6")
        P("tool_offset_xyz", [0.0, 0.0, 0.172])                # must match mocap_sim's tool_offset_xyz
        P("controller_topic", "/xarm6_traj_controller/joint_trajectory")
        P("point_xyz", [0.0, 0.0, 0.03])                       # tracked point, in the table-top frame (z up from the top)
        P("orientation", "vertical")                           # vertical | hold (the orientation at engage)
        P("feedforward", True)
        P("gain", 4.0)                                         # 1/s on the position error
        P("rot_gain", 2.0)
        P("vmax", 0.10)                                        # m/s tool point
        P("wmax", 0.5)                                         # rad/s
        P("joint_vmax", 0.8)                                   # rad/s
        P("predict", 0.0)                                      # s, extrapolate the table forward (mocap latency)
        P("lookahead", 0.05)                                   # s, time_from_start of the streamed point
        P("contract", "")                                      # contract JSON: follow its paths ("" = hold one point, stage 2a)
        P("bench_file", "")                                    # bench.yaml (part placement on the table); "" = the packaged one
        P("first_layer", 0)
        P("layer_count", 1)                                    # 0 = all the rest
        P("path_speed", 0.0)                                   # m/s while depositing; 0 = the contract's median speed
        P("travel_speed", 0.03)                                # m/s between paths
        P("lift", 0.01)                                        # m, travel clearance above the part
        P("layer_hop", False)                                  # lift between layers too; off = go straight up to the next layer when it is right above
        P("layer_direct_dist", 0.03)                           # m, horizontal distance below which a layer change is direct
        P("gate", 0.01)                                        # m, progress pauses above this tracking error
        P("path_feedforward", True)                            # add the path's own velocity
        P("send_velocities", False)                           # the arm's trajectory controller rejects a nonzero final velocity
        P("rate", 100.0)
        P("track_tol", 0.005)                                  # m, approach -> track
        P("stale", 0.25)                                       # s without mocap: hold
        P("diverge", 0.5)                                      # rad between commanded and measured joints: abort
        P("filter_alpha", 0.5)
        P("filter_beta", 0.15)
        P("log_csv", "/tmp/servo_log.csv")
        g = self.get_parameter
        self.chain, self.q_cmd, self.R_des = None, None, None
        self.q_meas, self.tool, self.table_R = {}, None, None
        self.tab = sc.AlphaBeta(float(g("filter_alpha").value), float(g("filter_beta").value))
        self.t_tool = self.t_table = -1e9
        self.enabled, self.state, self.t_track0 = False, "IDLE", None
        self.stats = []
        self.last_tick = None
        self.tl, self.T_tp, self.tau, self.idx = None, np.eye(4), 0.0, 0
        self.csv = None
        if g("log_csv").value:
            self.csv = open(g("log_csv").value, "w", newline="")
            self.csvw = csv.writer(self.csv)
            self.csvw.writerow(["t", "state", "ff", "des_x", "des_y", "des_z", "meas_x", "meas_y", "meas_z",
                                "err_x", "err_y", "err_z", "table_x", "table_y", "table_z", "tau", "layer", "deposit"])
        if g("urdf_file").value:
            self._load_urdf(open(g("urdf_file").value).read())
        else:
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(String, g("description_topic").value, lambda m: self._load_urdf(m.data), qos)
        self.create_subscription(JointState, "/joint_states", self._on_joints, 20)
        self.create_subscription(PoseStamped, "/mocap/tool", self._on_tool, 20)
        self.create_subscription(PoseStamped, "/mocap/table", self._on_table, 20)
        self.pub = self.create_publisher(JointTrajectory, g("controller_topic").value, 10)
        self.pub_err = self.create_publisher(Vector3Stamped, "/servo/error", 10)
        self.pub_des = self.create_publisher(PoseStamped, "/servo/desired", 10)
        self.pub_state = self.create_publisher(String, "/servo/state", 10)
        self.pub_layer = self.create_publisher(Int32, "/servo/layer", 10)     # contract layer of the current path point (-1 without a path)
        self.pub_dep = self.create_publisher(Bool, "/servo/deposit", 10)      # True while the path point is a deposit point (RUN only)
        self.create_service(SetBool, "/servo/enable", self._on_enable)
        self.create_timer(1.0 / float(g("rate").value), self._tick)
        self.create_timer(5.0, self._report)
        self.get_logger().info("servo: waiting for the URDF, joint states and mocap; engage with /servo/enable")

    # ---- inputs ----
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _load_urdf(self, xml):
        if self.chain is not None:
            return
        self.chain = sc.Chain(xml, self.get_parameter("tip_link").value)
        self.get_logger().info("servo: chain %s -> %s, joints %s" % (self.chain.root_link, self.get_parameter("tip_link").value,
                                                                    ", ".join(self.chain.names)))

    def _on_joints(self, m):
        self.q_meas.update(dict(zip(m.name, m.position)))

    @staticmethod
    def _T(m):
        p, o = m.pose.position, m.pose.orientation
        return mc.make_T([p.x, p.y, p.z], [o.x, o.y, o.z, o.w])

    def _on_tool(self, m):
        self.tool, self.t_tool = self._T(m), self._now()

    def _on_table(self, m):
        T = self._T(m)
        self.tab.update(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, T[:3, 3])
        self.table_R, self.t_table = T[:3, :3], self._now()

    def _on_enable(self, req, res):
        if req.data:
            ok, why = self._engage()
            res.success, res.message = ok, why
        else:
            self.enabled, self.state = False, "IDLE"
            self._flush()
            res.success, res.message = True, "released"
        return res

    def _engage(self):
        if self.chain is None or self.tool is None or self.table_R is None:
            return False, "not ready: need the URDF, /mocap/tool and /mocap/table"
        if any(n not in self.q_meas for n in self.chain.names):
            return False, "joint states for %s are missing" % ", ".join(self.chain.names)
        self.q_cmd = np.array([self.q_meas[n] for n in self.chain.names])
        R0 = self.tool[:3, :3]
        self.R_des = sc.vertical_orientation(R0) if self.get_parameter("orientation").value == "vertical" else R0.copy()
        g = self.get_parameter
        self.tl = None
        if g("contract").value:
            try:
                self._load_path()
            except Exception as e:  # noqa: BLE001
                self.get_logger().error("servo: cannot build the path: %s" % e)
                return False, "cannot build the path: %s" % e
        self.tau, self.idx = 0.0, 0
        self.get_logger().info("servo: engaged, build 2b; streaming %s to %s; mode %s" % (
            "positions + velocities" if g("send_velocities").value else "positions only", g("controller_topic").value,
            "path" if self.tl is not None else "hold one point"))
        self.enabled, self.state, self.t_track0, self.stats = True, "APPROACH", None, []
        self.last_tick = None
        return True, "engaged" + ("" if self.tl is None else " (path: %d samples, %.0f s)" % (len(self.tl["pos"]), self.tl["duration"]))

    def _load_path(self):
        import json
        from print_plan.sampler import SamplerParams
        from print_viz.bench import Bench, default_file
        from print_viz.contract import Contract
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        with open(g("contract")) as f:
            data = json.load(f)
        lo, hi = Contract(data).bbox()
        bench = Bench.from_file(g("bench_file") or default_file())
        self.T_tp = bench.T_table_part(lo, hi)
        p = SamplerParams()
        speeds = [q["speed"] for q in data["points"] if q.get("speed")]
        if speeds:
            p.v_max = float(np.median(speeds))
        if float(g("path_speed")) > 0:
            p.v_max = float(g("path_speed"))
        self.tl = sp.build_timeline(data, p, int(g("first_layer")), int(g("layer_count")), float(g("travel_speed")), float(g("lift")),
                                layer_hop=bool(g("layer_hop")), direct_dist=float(g("layer_direct_dist")))
        self.get_logger().info("servo: path from %s, layers %d+%d, %d samples, %.0f s, part at table (%.0f, %.0f) mm" % (
            g("contract"), int(g("first_layer")), int(g("layer_count")), len(self.tl["pos"]), self.tl["duration"],
            1e3 * self.T_tp[0, 3], 1e3 * self.T_tp[1, 3]))

    # ---- control ----
    def _tick(self):
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        now = self._now()
        self.pub_state.publish(String(data=self.state if self.tl is None or self.state not in ("RUN", "DONE") else
                                      "%s %.0f%%" % (self.state, 100.0 * self.tau / max(self.tl["duration"], 1e-9))))
        if not self.enabled:
            return
        dt = 1.0 / float(g("rate")) if self.last_tick is None else min(now - self.last_tick, 0.05)
        self.last_tick = now
        if dt <= 0:
            return
        if now - self.t_tool > float(g("stale")) or now - self.t_table > float(g("stale")):
            if self.state != "HOLD":
                self.get_logger().warn("servo: mocap stale, holding")
            self.state = "HOLD"
            return
        if self.state == "HOLD":
            self.state = "APPROACH"          # re-approach, then continue the path where it stopped
        x, v = self.tab.x, self.tab.v
        pred = float(g("predict"))
        table_p = x + v * pred
        ff = bool(g("feedforward"))
        v_path, layer, dep = np.zeros(3), -1, 0
        if self.tl is None:
            p_tab = np.array(g("point_xyz"), float)                    # a fixed point of the table top
        else:
            p_part, vp, self.idx = sp.at(self.tl, self.tau)
            p_tab = self.T_tp[:3, :3] @ p_part + self.T_tp[:3, 3]
            if g("path_feedforward") and self.state == "RUN":
                v_path = self.table_R @ (self.T_tp[:3, :3] @ vp)
            layer, dep = int(self.tl["layer"][self.idx]), int(self.tl["deposit"][self.idx])
        self.pub_dep.publish(Bool(data=bool(dep) and self.state == "RUN"))
        self.pub_layer.publish(Int32(data=int(layer)))
        p_des = table_p + self.table_R @ p_tab
        p_meas = self.tool[:3, 3]
        err = p_des - p_meas
        vel = sc.task_velocity(p_des, p_meas, (v if ff else 0.0) + v_path, float(g("gain")), float(g("vmax")), True)
        w = sc.clip_norm(float(g("rot_gain")) * sc.rotvec(self.R_des @ self.tool[:3, :3].T), float(g("wmax")))
        off = g("tool_offset_xyz")
        J = self.chain.jacobian(self.q_cmd, off)
        dq = sc.dls(J, np.concatenate([vel, w]))
        q_new, dq = sc.limit_joints(self.q_cmd, dq, self.chain.lower, self.chain.upper, dt, vmax=float(g("joint_vmax")))
        q_now = np.array([self.q_meas.get(n, c) for n, c in zip(self.chain.names, self.q_cmd)])
        if float(np.max(np.abs(q_new - q_now))) > float(g("diverge")):
            self.get_logger().error("servo: commanded joints are %.2f rad from the measured ones, released" %
                                    float(np.max(np.abs(q_new - q_now))))
            self.enabled, self.state = False, "FAULT"
            self._flush()
            return
        self.q_cmd = q_new
        la = float(g("lookahead"))
        msg = JointTrajectory()
        msg.joint_names = list(self.chain.names)
        pt = JointTrajectoryPoint()
        pt.positions = [float(v_) for v_ in self.q_cmd + dq * la]
        if g("send_velocities"):
            pt.velocities = [float(v_) for v_ in dq]
        pt.time_from_start.sec, pt.time_from_start.nanosec = int(la), int((la % 1) * 1e9)
        msg.points = [pt]
        self.pub.publish(msg)
        en = float(np.linalg.norm(err))
        if self.state == "APPROACH" and en < float(g("track_tol")):
            self.state, self.t_track0 = ("TRACK" if self.tl is None else "RUN"), now
        if self.state == "RUN":
            if en < float(g("gate")):
                self.tau = min(self.tau + dt, self.tl["duration"])     # progress only while the arm keeps up
            if self.tau >= self.tl["duration"]:
                self.state = "DONE"
                self.get_logger().info("servo: path finished, holding the last point on the table")
                self._flush()
            elif dep:
                self.stats.append((en, ff))
        elif self.state in ("TRACK", "DONE"):
            self.stats.append((en, ff))
        e = Vector3Stamped()
        e.header.stamp = self.get_clock().now().to_msg()
        e.header.frame_id = "world"
        e.vector.x, e.vector.y, e.vector.z = [float(c) for c in err]
        self.pub_err.publish(e)
        d = PoseStamped()
        d.header = e.header
        d.pose.position.x, d.pose.position.y, d.pose.position.z = [float(c) for c in p_des]
        qd = mc.R_to_quat(self.R_des)
        d.pose.orientation.x, d.pose.orientation.y, d.pose.orientation.z, d.pose.orientation.w = [float(c) for c in qd]
        self.pub_des.publish(d)
        if self.csv:
            self.csvw.writerow([now, self.state, int(ff), *p_des, *p_meas, *err, *table_p, self.tau, layer, dep])

    def _flush(self):
        if self.csv:
            self.csv.flush()

    def _report(self):
        self._flush()
        if not self.stats:
            return
        for ff in (True, False):
            e = np.array([s[0] for s in self.stats if s[1] == ff])
            if len(e):
                self.get_logger().info("servo tracking (feedforward %s): %d samples, rms %.2f mm, max %.2f mm" % (
                    "on" if ff else "off", len(e), 1e3 * math.sqrt(float(np.mean(e ** 2))), 1e3 * float(e.max())))
        self.stats = []

    def destroy_node(self):
        if self.csv:
            self.csv.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = Servo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
