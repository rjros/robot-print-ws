"""Direct ROS 2 connection for the GUI (needs the GUI to run in a ROS shell). rclpy is imported only when started.

rclpy spins in a background thread and only writes into thread-safe caches; the Qt side polls the caches on a timer,
so no ROS callback ever touches a widget.
"""
import threading
import time


def ros_available():
    try:
        import rclpy  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


class JointCache:
    """Latest joint values and when they arrived (thread-safe)."""

    def __init__(self, clock=time.monotonic):
        self._lock = threading.Lock()
        self._vals = {}
        self._t = None
        self._count = 0
        self._clock = clock
        self._stamp = None

    def update(self, names, positions, stamp=None):
        with self._lock:
            for n, p in zip(names, positions):
                self._vals[n] = float(p)
            self._t = self._clock()
            self._count += 1
            if stamp is not None:
                self._stamp = float(stamp)

    def stamp(self):
        """Header time (s, simulation time in Gazebo) of the latest message, or None."""
        with self._lock:
            return self._stamp

    def snapshot(self):
        with self._lock:
            return dict(self._vals), self._count

    def age(self):
        with self._lock:
            return None if self._t is None else self._clock() - self._t


class RosLink:
    def __init__(self, node_name="print_gui"):
        self.node_name = node_name
        self.joints = JointCache()
        self.on_joints = None             # optional callback(stamp, names, positions) for every /joint_states message (executor thread)
        self.servo_state = ""             # latest /servo/state text (IDLE, APPROACH, RUN 34%, DONE, FAULT ...)
        self.servo_deposit = None         # latest /servo/deposit (True while the servo path is depositing); None = never received
        self.servo_layer = None           # latest /servo/layer (contract layer of the servo path point; -1 = none); None = never received
        self.mocap = {}                  # "tool" / "table" -> (xyz, monotonic time of arrival), from /mocap/*
        self.node = None
        self._thread = None
        self._exec = None
        self._rclpy = None
        self.error = None
        self._clients = {}
        self.move_status = "idle"
        self.path_status = "idle"        # idle | sent | running | done | cancelled | error: ...
        self.path_t0 = None              # joint_states stamp (s) when the controller accepted the path
        self._path_handle = None

    @property
    def started(self):
        return self.node is not None

    def start(self):
        if self.started:
            return True
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import qos_profile_sensor_data
            from rclpy.signals import SignalHandlerOptions
            from sensor_msgs.msg import JointState
            if not rclpy.ok():
                rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)   # Ctrl+C must not close our context
            self._rclpy = rclpy
            self.node = rclpy.create_node(self.node_name)
            self.node.create_subscription(JointState, "/joint_states", self._on_joint_msg, qos_profile_sensor_data)
            try:
                from geometry_msgs.msg import PoseStamped
                for key in ("tool", "table"):
                    self.node.create_subscription(PoseStamped, "/mocap/" + key, lambda m, k=key: self._on_mocap(k, m), 10)
            except Exception:  # noqa: BLE001
                pass                      # no geometry_msgs: spheres stay in the world frame
            try:
                from std_msgs.msg import String
                self.node.create_subscription(String, "/servo/state", lambda m: setattr(self, "servo_state", m.data), 10)
                from std_msgs.msg import Bool
                self.node.create_subscription(Bool, "/servo/deposit", lambda m: setattr(self, "servo_deposit", bool(m.data)), 10)
                from std_msgs.msg import Int32
                self.node.create_subscription(Int32, "/servo/layer", lambda m: setattr(self, "servo_layer", int(m.data)), 10)
            except Exception:  # noqa: BLE001
                pass
            self._exec = SingleThreadedExecutor()
            self._exec.add_node(self.node)
            self._thread = threading.Thread(target=self._exec.spin, daemon=True)
            self._thread.start()
            return True
        except Exception as e:  # noqa: BLE001
            self.error = "%s: %s" % (type(e).__name__, e)
            self.node = None
            return False

    def _on_joint_msg(self, m):
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.joints.update(m.name, m.position, stamp)
        cb = self.on_joints
        if cb is not None:
            try:
                cb(stamp, m.name, m.position)
            except Exception:  # noqa: BLE001
                pass

    def _on_mocap(self, key, m):
        p = m.pose.position
        self.mocap[key] = ((p.x, p.y, p.z), time.monotonic())

    def mocap_fresh(self, key, max_age=0.5):
        """Latest /mocap/<key> position (x, y, z) if it arrived within max_age seconds, else None."""
        v = self.mocap.get(key)
        return v[0] if v is not None and time.monotonic() - v[1] <= max_age else None

    def stop(self):
        if not self.started:
            return
        try:
            self._exec.shutdown()
            self.node.destroy_node()
            if self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass
        self.node = None

    def arm_action(self):
        """Name of the arm's joint trajectory action server (not the gripper's), or None."""
        names = self.discover()["actions"]
        arm = [n for n in names if n.endswith("follow_joint_trajectory") and "gripper" not in n]
        return arm[0] if arm else None

    def gripper_action(self):
        names = self.discover()["actions"]
        g = [n for n in names if n.endswith("follow_joint_trajectory") and "gripper" in n]
        return g[0] if g else None

    def _server_ready(self, client, action_name):
        """Discovery of a new action server takes a few seconds in a fresh node: wait 5 s the first time, 1 s after it has been seen."""
        seen = self.__dict__.setdefault("_seen_servers", set())
        ok = client.wait_for_server(timeout_sec=1.0 if action_name in seen else 5.0)
        if ok:
            seen.add(action_name)
        return ok

    def move_to(self, action_name, joints, duration, track=True):
        """Send one joint-space point to a FollowJointTrajectory server; progress is in self.move_status.
        joints: {joint name: radians}. Returns False (with move_status set) if the goal could not be sent."""
        if not self.started:
            self.move_status = "not connected"
            return False
        try:
            from builtin_interfaces.msg import Duration
            from control_msgs.action import FollowJointTrajectory
            from rclpy.action import ActionClient
            from trajectory_msgs.msg import JointTrajectoryPoint
            client = self._clients.get(action_name)
            if client is None:
                client = self._clients[action_name] = ActionClient(self.node, FollowJointTrajectory, action_name)
            if not self._server_ready(client, action_name):
                self.move_status = "action server %s is not available" % action_name
                return False
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = list(joints)
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in joints.values()]
            pt.velocities = [0.0] * len(joints)
            pt.time_from_start = Duration(sec=int(duration), nanosec=int((duration % 1.0) * 1e9))
            goal.trajectory.points = [pt]
            fut = client.send_goal_async(goal)
            if track:
                self.move_status = "sent"
                fut.add_done_callback(self._goal_response)
            return True
        except Exception as e:  # noqa: BLE001
            self.move_status = "failed to send: %s: %s" % (type(e).__name__, e)
            return False

    def send_path(self, action_name, names, times, q, v):
        """Send a whole timed joint trajectory as one goal (positions q (N,n), velocities v, times in s)."""
        if not self.started:
            self.path_status = "error: not connected"
            return False
        try:
            from builtin_interfaces.msg import Duration
            from control_msgs.action import FollowJointTrajectory
            from rclpy.action import ActionClient
            from trajectory_msgs.msg import JointTrajectoryPoint
            client = self._clients.get(action_name)
            if client is None:
                client = self._clients[action_name] = ActionClient(self.node, FollowJointTrajectory, action_name)
            if not self._server_ready(client, action_name):
                self.path_status = "error: action server %s is not available" % action_name
                return False
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = list(names)
            pts = []
            for t, qi, vi in zip(times, q, v):
                p = JointTrajectoryPoint()
                p.positions = [float(x) for x in qi]
                p.velocities = [float(x) for x in vi]
                p.time_from_start = Duration(sec=int(t), nanosec=int((t % 1.0) * 1e9))
                pts.append(p)
            goal.trajectory.points = pts
            self.path_status = "sent"
            self.path_t0 = None
            client.send_goal_async(goal).add_done_callback(self._path_response)
            return True
        except Exception as e:  # noqa: BLE001
            self.path_status = "error: %s: %s" % (type(e).__name__, e)
            return False

    def _path_response(self, fut):
        try:
            h = fut.result()
            if not h.accepted:
                self.path_status = "error: rejected by the controller"
                return
            self._path_handle = h
            self.path_t0 = self.joints.stamp()
            self.path_status = "running"
            h.get_result_async().add_done_callback(self._path_result)
        except Exception as e:  # noqa: BLE001
            self.path_status = "error: %s" % e

    def _path_result(self, fut):
        try:
            r = fut.result()
            code = r.result.error_code
            if self.path_status == "cancelled":
                return
            self.path_status = "done" if code == 0 else "error: controller finished with code %d %s" % (code, r.result.error_string)
        except Exception as e:  # noqa: BLE001
            self.path_status = "error: %s" % e

    def cancel_path(self):
        h = self._path_handle
        if h is not None and self.path_status == "running":
            self.path_status = "cancelled"
            try:
                h.cancel_goal_async()
            except Exception:  # noqa: BLE001
                pass

    def _goal_response(self, fut):
        try:
            handle = fut.result()
            if not handle.accepted:
                self.move_status = "rejected by the controller"
                return
            self.move_status = "moving"
            handle.get_result_async().add_done_callback(self._goal_result)
        except Exception as e:  # noqa: BLE001
            self.move_status = "failed: %s" % e

    def _goal_result(self, fut):
        try:
            r = fut.result()
            code = r.result.error_code
            self.move_status = "done" if code == 0 else "finished with error code %d %s" % (code, r.result.error_string)
        except Exception as e:  # noqa: BLE001
            self.move_status = "failed: %s" % e

    def discover(self):
        """What the running system offers: node names, joint-trajectory action servers, trajectory controller topics."""
        if not self.started:
            return {"nodes": [], "actions": [], "topics": []}
        out = {"nodes": [], "actions": [], "topics": []}
        try:
            out["nodes"] = sorted({("%s%s" % (ns if ns != "/" else "", "/" + n)) for n, ns in self.node.get_node_names_and_namespaces()})
        except Exception:  # noqa: BLE001
            pass
        try:
            from rclpy.action import get_action_names_and_types
            out["actions"] = sorted(n for n, _ in get_action_names_and_types(self.node) if "trajectory" in n)
        except Exception:  # noqa: BLE001
            pass
        try:
            out["topics"] = sorted(n for n, _ in self.node.get_topic_names_and_types() if "trajectory" in n or n == "/joint_states")
        except Exception:  # noqa: BLE001
            pass
        return out
