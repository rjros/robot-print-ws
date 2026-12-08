"""Stage 1: reachability + planning check of a print contract against a MoveIt 2 move_group.

For every (layer, path) in the contract:
  1. travel to the path's first point (k == 0): straight line if close, else free-space (IK + OMPL)
  2. Cartesian path through the remaining points (k > 0) = the print move
Plans are chained: each segment starts where the previous one ended. Nothing moves unless `execute` is true.
Uses only move_group services/actions (compute_cartesian_path, compute_ik, plan_kinematic_path, execute_trajectory).
"""
import json
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import Constraints, DisplayTrajectory, JointConstraint, MotionPlanRequest, RobotState, RobotTrajectory
from moveit_msgs.srv import GetCartesianPath, GetMotionPlan, GetPositionIK, GetStateValidity
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener

from print_plan.gripper import declare_gripper_params, ensure_gripper_closed
from print_plan.scene import BenchError, setup_bench
from print_viz.bench import declare_params as declare_bench_params
from print_plan.transforms import make_T, matrix_to_quat, quat_to_matrix, target_matrices
from print_viz.contract import load_contract


def to_pose(T):
    p = Pose()
    p.position.x, p.position.y, p.position.z = [float(v) for v in T[:3, 3]]
    q = matrix_to_quat(T[:3, :3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = [float(v) for v in q]
    return p


class PrintPlan(Node):
    def __init__(self):
        super().__init__("print_plan")
        d = self.declare_parameter
        d("contract_path", "")
        d("group_name", "xarm6")
        d("tip_link", "link_eef")
        d("ik_attempts", 12)          # IK retries from perturbed seeds (the solver is local; the zero pose is far from the part)
        d("ik_seed_spread", 0.9)      # rad, uniform perturbation of the seed joints on retries
        d("group_joints", ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"])
        d("base_frame", "world")
        d("part_frame", "part")
        d("pipeline_id", "ompl")
        d("planner_id", "")
        d("tool_to_tip_rpy", [0.0, 0.0, 0.0])
        d("orientation_mode", "vertical")
        d("fixed_yaw_ref", [1.0, 0.0, 0.0])
        d("cartesian_step", 0.005)
        d("revolute_jump_threshold", 1.0)
        d("velocity_scale", 0.1)
        d("accel_scale", 0.1)
        d("use_contract_speed", True)
        d("speed_cap", 0.05)
        d("travel_cartesian_max_dist", 0.05)
        d("planning_time", 5.0)
        d("start_layer", 0)
        d("max_layers", 0)
        d("continue_on_failure", True)
        d("execute", False)
        d("controller_name", "xarm6_traj_controller")
        d("goal_tolerance", 0.03)    # rad; Gazebo position joints lag 0.01-0.02 rad at the end of a move
        d("goal_time", 3.0)          # s allowed after the trajectory ends to settle inside the goal tolerance
        d("start_tolerance", 0.05)   # rad; move_group rejects a trajectory whose start deviates more than this from the real arm
        d("report_path", "/tmp/print_plan_report.json")
        d("joint_states_topic", "/joint_states")
        d("enforce_speed", True)   # stretch print trajectories in time so the average tip speed matches the target
        declare_gripper_params(self)
        declare_bench_params(self)
        self.P = lambda n: self.get_parameter(n).value

        self.live = {}   # latest measured joints only (self.state is also advanced by planned trajectories)
        self.state = {}  # joint name -> position (latest /joint_states, then updated by planned trajectories)
        self._js_subs = {}
        self._subscribe_js(self.P("joint_states_topic"))
        self.cart_cli = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.ik_cli = self.create_client(GetPositionIK, "/compute_ik")
        self.plan_cli = self.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.valid_cli = self.create_client(GetStateValidity, "/check_state_validity")
        self.exec_cli = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.disp_pub = self.create_publisher(
            DisplayTrajectory, "/display_planned_path",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        self._warned_speed = False

    # ---------- plumbing ----------
    def _subscribe_js(self, topic):
        if topic not in self._js_subs:
            self._js_subs[topic] = self.create_subscription(JointState, topic, self._on_js, 10)

    def _wait_joint_states(self):
        """Wait for joint states; if the configured topic is silent, subscribe to any other JointState topic."""
        t0 = time.time()
        while rclpy.ok() and not self.state and time.time() - t0 < 5.0:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not self.state:
            found = [n for n, types in self.get_topic_names_and_types()
                     if "sensor_msgs/msg/JointState" in types and n.endswith("joint_states")]
            self.get_logger().warn("no data on %s; JointState topics on the graph: %s" % (self.P("joint_states_topic"), found))
            for n in found:
                self._subscribe_js(n)
        self._wait_for("joint states (set joint_states_topic)", lambda: len(self.state) > 0, timeout=20.0)
        self.get_logger().info("joint states from: %s" % [t for t in self._js_subs])

    def _on_js(self, msg):
        for n, p in zip(msg.name, msg.position):
            self.state[n] = p
            self.live[n] = p

    def _wait(self, fut, timeout):
        t0 = time.time()
        while rclpy.ok() and not fut.done() and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
        return fut.result() if fut.done() else None

    def _wait_for(self, what, ok, timeout=30.0):
        t0 = time.time()
        while rclpy.ok() and not ok() and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not ok():
            raise RuntimeError("timed out waiting for " + what)

    def _robot_state(self):
        rs = RobotState()
        rs.joint_state.name = list(self.state.keys())
        rs.joint_state.position = [float(v) for v in self.state.values()]
        return rs

    def _apply_end_state(self, traj):
        jt = traj.joint_trajectory
        if jt.points:
            for n, p in zip(jt.joint_names, jt.points[-1].positions):
                self.state[n] = p

    @staticmethod
    def _retime(traj, factor):
        """Uniformly slow a trajectory by `factor` >= 1 (same path, longer time)."""
        for pt in traj.joint_trajectory.points:
            t = (pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9) * factor
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int(round((t - int(t)) * 1e9))
            pt.velocities = [v / factor for v in pt.velocities]
            pt.accelerations = [a / factor ** 2 for a in pt.accelerations]

    @staticmethod
    def _stats(traj):
        jt = traj.joint_trajectory
        if len(jt.points) < 2:
            return 0.0, 0.0
        q = np.array([p.positions for p in jt.points])
        last = jt.points[-1].time_from_start
        return last.sec + last.nanosec * 1e-9, float(np.abs(np.diff(q, axis=0)).max())

    def _validity(self, state):
        """Ask MoveIt whether a state is valid; return a short text with the colliding pairs."""
        if not self.valid_cli.service_is_ready():
            return "no /check_state_validity"
        rq = GetStateValidity.Request()
        rq.robot_state = state
        rq.group_name = self.P("group_name")
        res = self._wait(self.valid_cli.call_async(rq), 5.0)
        if res is None:
            return "no answer"
        if res.valid:
            return "valid"
        pairs = sorted({"%s~%s" % (c.contact_body_1, c.contact_body_2) for c in res.contacts})
        return "INVALID (%d contacts: %s)" % (len(res.contacts), ", ".join(pairs[:6]) or "joint limits/constraints")

    # ---------- planning primitives ----------
    def cartesian(self, poses, speed):
        req = GetCartesianPath.Request()
        req.header.frame_id = self.P("base_frame")
        req.start_state = self._robot_state()
        req.group_name = self.P("group_name")
        req.link_name = self.P("tip_link")
        req.waypoints = poses
        req.max_step = float(self.P("cartesian_step"))
        req.avoid_collisions = True
        if hasattr(req, "revolute_jump_threshold"):
            req.revolute_jump_threshold = float(self.P("revolute_jump_threshold"))
        elif hasattr(req, "jump_threshold"):
            req.jump_threshold = float(self.P("revolute_jump_threshold"))
        if hasattr(req, "max_velocity_scaling_factor"):
            req.max_velocity_scaling_factor = float(self.P("velocity_scale"))
            req.max_acceleration_scaling_factor = float(self.P("accel_scale"))
        if hasattr(req, "max_cartesian_speed") and self.P("use_contract_speed"):
            req.cartesian_speed_limited_link = self.P("tip_link")
            req.max_cartesian_speed = float(min(speed, self.P("speed_cap")))
        elif not self._warned_speed:
            self.get_logger().warn("this MoveIt has no max_cartesian_speed: speed comes from joint scaling only")
            self._warned_speed = True
        res = self._wait(self.cart_cli.call_async(req), 60.0)
        if res is None:
            return None, 0.0
        return res.solution, float(res.fraction)

    def free_space(self, T):
        ps = PoseStamped()
        ps.header.frame_id = self.P("base_frame")
        ps.pose = to_pose(T)
        rng = np.random.default_rng(0)
        gj = list(self.P("group_joints"))
        r = None
        for attempt in range(int(self.P("ik_attempts"))):
            ik = GetPositionIK.Request()
            ik.ik_request.group_name = self.P("group_name")
            rs = self._robot_state()
            if attempt > 0:
                spread = float(self.P("ik_seed_spread"))
                rs.joint_state.position = [
                    float(v) + (float(rng.uniform(-spread, spread)) if n in gj else 0.0)
                    for n, v in zip(rs.joint_state.name, rs.joint_state.position)]
            ik.ik_request.robot_state = rs
            ik.ik_request.avoid_collisions = True
            ik.ik_request.ik_link_name = self.P("tip_link")
            ik.ik_request.pose_stamped = ps
            ik.ik_request.timeout = Duration(sec=0, nanosec=300000000)
            r = self._wait(self.ik_cli.call_async(ik), 10.0)
            if r is not None and r.error_code.val == 1:
                break
        if r is None or r.error_code.val != 1:
            return None, "IK failed (code %s)" % (None if r is None else r.error_code.val)
        sol = r.solution.joint_state
        r_goal = self._robot_state()      # start state with the group's joints replaced by the IK solution
        sol_map = dict(zip(sol.name, sol.position))
        r_goal.joint_state.position = [float(sol_map.get(n, v)) if n in self.P("group_joints") else float(v)
                                       for n, v in zip(r_goal.joint_state.name, r_goal.joint_state.position)]
        goal = Constraints()
        for n, p in zip(sol.name, sol.position):
            if n in self.P("group_joints"):   # only the planning group's joints (not the gripper)
                goal.joint_constraints.append(JointConstraint(
                    joint_name=n, position=float(p), tolerance_above=1e-3, tolerance_below=1e-3, weight=1.0))
        mp = GetMotionPlan.Request()
        q = mp.motion_plan_request
        q.group_name = self.P("group_name")
        q.pipeline_id = self.P("pipeline_id")
        q.planner_id = self.P("planner_id")
        q.num_planning_attempts = 3
        q.allowed_planning_time = float(self.P("planning_time"))
        q.max_velocity_scaling_factor = float(self.P("velocity_scale"))
        q.max_acceleration_scaling_factor = float(self.P("accel_scale"))
        q.start_state = self._robot_state()
        q.goal_constraints = [goal]
        r = self._wait(self.plan_cli.call_async(mp), float(self.P("planning_time")) * 3 + 10)
        if r is None or r.motion_plan_response.error_code.val != 1:
            code = None if r is None else r.motion_plan_response.error_code.val
            return None, "free-space plan failed (code %s); start: %s; goal: %s" % (
                code, self._validity(self._robot_state()), self._validity(r_goal))
        return r.motion_plan_response.trajectory, "ok"

    # ---------- main job ----------
    def run(self):
        path = self.P("contract_path")
        if not path:
            raise RuntimeError("contract_path is required")
        c = load_contract(path)
        self.get_logger().info("contract: %d points, %d layers" % (len(c), len(c.layers())))

        self._wait_for("move_group services", lambda: self.cart_cli.service_is_ready() and self.ik_cli.service_is_ready()
                       and self.plan_cli.service_is_ready())
        self._wait_joint_states()
        ensure_gripper_closed(self)
        lo_b, hi_b = c.bbox()
        setup_bench(self, lo_b, hi_b)             # fit check + table in the planning scene
        self._wait_for("tf %s -> %s" % (self.P("base_frame"), self.P("part_frame")),
                       lambda: self.tf_buf.can_transform(self.P("base_frame"), self.P("part_frame"), rclpy.time.Time()))
        t = self.tf_buf.lookup_transform(self.P("base_frame"), self.P("part_frame"), rclpy.time.Time()).transform
        T_bp = make_T(quat_to_matrix([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]),
                      [t.translation.x, t.translation.y, t.translation.z])
        self.get_logger().info("part offset in %s: %s" % (self.P("base_frame"), np.round(T_bp[:3, 3], 3).tolist()))

        Ts = target_matrices(c.position, c.quaternion, T_bp, self.P("tool_to_tip_rpy"),
                             self.P("orientation_mode"), self.P("fixed_yaw_ref"))
        layers = c.layers()[int(self.P("start_layer")):]
        if int(self.P("max_layers")) > 0:
            layers = layers[: int(self.P("max_layers"))]

        report, plans, last_T = [], [], None
        for layer in layers:
            for path_id in sorted(set(c.path[c.layer == layer].tolist())):
                idx = np.where((c.layer == layer) & (c.path == path_id))[0]
                idx = idx[np.argsort(c.k[idx])]
                row = dict(layer=int(layer), path=int(path_id), n_points=int(len(idx)))
                speed = float(np.median(c.speed[idx]))

                # 1. travel to first point
                T0 = Ts[idx[0]]
                traj, mode, ok = None, "", False
                if last_T is not None and np.linalg.norm(T0[:3, 3] - last_T[:3, 3]) <= self.P("travel_cartesian_max_dist"):
                    traj, frac = self.cartesian([to_pose(T0)], speed)
                    ok = traj is not None and frac > 0.999
                    mode = "line"
                if not ok:
                    traj, msg = self.free_space(T0)
                    ok, mode = traj is not None, "free-space"
                    row["travel_msg"] = msg
                row["travel_mode"], row["travel_ok"] = mode, bool(ok)
                if ok:
                    row["travel_s"], row["travel_max_joint_step"] = self._stats(traj)
                    self._apply_end_state(traj)
                    plans.append(traj)
                else:
                    last_T = None
                    row["print_ok"] = False
                    report.append(row)
                    self.get_logger().error("L%d P%d: travel failed (%s)" % (layer, path_id, row.get("travel_msg")))
                    if not self.P("continue_on_failure"):
                        break
                    continue

                # 2. print move through k > 0
                if len(idx) > 1:
                    traj, frac = self.cartesian([to_pose(Ts[j]) for j in idx[1:]], speed)
                    row["print_fraction"] = round(frac, 4)
                    row["print_ok"] = bool(traj is not None and frac > 0.999)
                    if traj is not None and traj.joint_trajectory.points:
                        if self.P("enforce_speed") and frac > 0.999:
                            length = float(np.linalg.norm(np.diff(np.array([Ts[j][:3, 3] for j in idx]), axis=0), axis=1).sum())
                            target = min(speed, float(self.P("speed_cap"))) if self.P("use_contract_speed") else float(self.P("speed_cap"))
                            dur, _ = self._stats(traj)
                            if target > 0 and dur > 0 and length / dur > target:
                                self._retime(traj, length / dur / target)
                            row["print_length_m"], row["target_speed_mm_s"] = round(length, 4), round(target * 1000, 1)
                        row["print_s"], row["print_max_joint_step"] = self._stats(traj)
                        if "print_length_m" in row and row["print_s"] > 0:
                            row["print_speed_mm_s"] = round(row["print_length_m"] / row["print_s"] * 1000, 1)
                        self._apply_end_state(traj)
                        plans.append(traj)
                    last_T = Ts[idx[-1]] if row["print_ok"] else None
                else:
                    row["print_ok"] = True
                    last_T = T0
                report.append(row)
                self.get_logger().info("L%d P%d: travel %s, print %s (fraction %s)" % (
                    layer, path_id, row["travel_mode"], "ok" if row["print_ok"] else "FAILED", row.get("print_fraction")))

        self._summary(report)
        with open(self.P("report_path"), "w") as f:
            json.dump(report, f, indent=1)
        self.get_logger().info("report written to %s" % self.P("report_path"))

        if plans:
            msg = DisplayTrajectory()
            msg.model_id = self.P("group_name")
            msg.trajectory = plans
            msg.trajectory_start = self._robot_state()    # joints outside the group (closed gripper) keep their state
            self.disp_pub.publish(msg)
            self.get_logger().info("published %d trajectories on /display_planned_path" % len(plans))
        if self.P("execute") and plans:
            self._execute(plans)

    def _summary(self, report):
        n = len(report)
        bad = [r for r in report if not (r["travel_ok"] and r["print_ok"])]
        steps = [r.get("print_max_joint_step", 0.0) for r in report]
        total = sum(r.get("travel_s", 0.0) + r.get("print_s", 0.0) for r in report)
        self.get_logger().info("=== %d paths, %d failed, planned time %.1f s, worst joint step in one point %.3f rad ===" % (
            n, len(bad), total, max(steps) if steps else 0.0))
        for r in bad:
            self.get_logger().warn("failed: layer %d path %d travel_ok=%s print_fraction=%s" % (
                r["layer"], r["path"], r["travel_ok"], r.get("print_fraction")))

    def _loosen_start_tolerance(self):
        """Gazebo tracks a trajectory to a few mrad, the next segment is planned from the previous planned end. The default
        allowed_start_tolerance of 0.01 rad then aborts the run. Raise it on the running move_group (best effort)."""
        tol = float(self.P("start_tolerance"))
        if tol <= 0:
            return
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        cli = self.create_client(SetParameters, "/move_group/set_parameters")
        if not cli.wait_for_service(timeout_sec=3.0):
            self.get_logger().warn("cannot reach /move_group/set_parameters; allowed_start_tolerance stays as configured")
            return
        req = SetParameters.Request()
        req.parameters = [Parameter(name="trajectory_execution.allowed_start_tolerance",
                                    value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=tol))]
        res = self._wait(cli.call_async(req), 5.0)
        ok = res is not None and all(r.successful for r in res.results)
        self.get_logger().info("allowed_start_tolerance -> %.3f rad: %s" % (tol, "set" if ok else
                               "refused (%s)" % (res.results[0].reason if res and res.results else "no answer")))

    def _loosen_controller(self, joints):
        """The Gazebo controller aborts when a joint is more than 0.01 rad off at the end (default). Relax it at runtime."""
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        name = self.P("controller_name")
        cli = self.create_client(SetParameters, "/%s/set_parameters" % name)
        if not cli.wait_for_service(timeout_sec=3.0):
            self.get_logger().warn("cannot reach /%s/set_parameters; its goal tolerance stays as configured" % name)
            return
        D = lambda n, v: Parameter(name=n, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(v)))
        ps = [D("constraints.goal_time", self.P("goal_time"))]
        ps += [D("constraints.%s.goal" % j, self.P("goal_tolerance")) for j in joints]
        req = SetParameters.Request()
        req.parameters = ps
        res = self._wait(cli.call_async(req), 5.0)
        bad = [r.reason for r in (res.results if res else []) if not r.successful]
        self.get_logger().info("%s: goal_time %.1f s, goal tolerance %.3f rad: %s" % (
            name, self.P("goal_time"), self.P("goal_tolerance"), "set" if res and not bad else "refused (%s)" % (bad[:1] or "no answer")))

    def _snap_start(self, tr):
        """Segments are planned from the previous planned end; the arm stops a few mrad short of it. move_group refuses a start
        that is more than allowed_start_tolerance (0.01 rad, not always changeable at runtime) from the measured state, so
        put the first point on the measured joints (arm at rest, so the velocity of that point is zero anyway)."""
        t0 = time.time()
        while time.time() - t0 < 0.4:                  # let the joint states settle after the previous move
            rclpy.spin_once(self, timeout_sec=0.05)
        jt = tr.joint_trajectory
        if not jt.points:
            return
        cur = [self.live.get(n) for n in jt.joint_names]
        if any(c is None for c in cur):
            return
        dev = max(abs(c - p) for c, p in zip(cur, jt.points[0].positions))
        if dev > float(self.P("start_tolerance")):
            self.get_logger().warn("start of the next segment is %.3f rad from the measured arm: not adjusting" % dev)
            return
        if dev > 0.005:
            self.get_logger().info("start of the segment moved %.3f rad onto the measured joints" % dev)
        jt.points[0].positions = [float(c) for c in cur]

    def _execute(self, plans):
        if not self.exec_cli.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("no /execute_trajectory server; not executing")
            return
        self._loosen_start_tolerance()
        self._loosen_controller(plans[0].joint_trajectory.joint_names)
        for i, tr in enumerate(plans):
            self._snap_start(tr)
            goal = ExecuteTrajectory.Goal()
            goal.trajectory = tr
            gh = self._wait(self.exec_cli.send_goal_async(goal), 10.0)
            if gh is None or not gh.accepted:
                self.get_logger().error("trajectory %d rejected; stopping" % i)
                return
            res = self._wait(gh.get_result_async(), 600.0)
            code = res.result.error_code.val if res is not None else None
            self.get_logger().info("trajectory %d/%d: error_code %s" % (i + 1, len(plans), code))
            if code != 1:
                self.get_logger().error("trajectory %d failed (error_code %s, 1 = success); stopping" % (i + 1, code))
                return
        self.get_logger().info("execution finished")


def main(args=None):
    rclpy.init(args=args)
    node = PrintPlan()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    except BenchError as e:
        node.get_logger().error(str(e))
        raise SystemExit(1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
