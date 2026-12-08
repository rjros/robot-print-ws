"""Option 2, step 2: run the sampler on a contract, solve seeded IK along the time-indexed reference through
MoveIt's /compute_ik, and report joint-space checks (limits, speeds, branch jumps, failures, collisions).

Nothing moves. The joint paths are published on /display_planned_path for RViz and saved to an npz file.
"""
import json
import time
from dataclasses import asdict

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import Constraints, DisplayTrajectory, JointConstraint, RobotState, RobotTrajectory
from moveit_msgs.srv import GetMotionPlan, GetPositionIK
from rclpy.action import ActionClient
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from print_plan.gripper import declare_gripper_params, ensure_gripper_closed
from print_plan.scene import BenchError, PrintedScene, contract_bbox, setup_bench
from print_plan.ik_metrics import joint_metrics, parse_urdf_limits
from print_plan.plan_node import to_pose
from print_plan.sampler import SamplerParams, load_paths, sample_path
from print_viz.bench import declare_params as declare_bench_params
from print_plan.transforms import make_T, quat_to_matrix, target_matrices


class IKCheck(Node):
    def __init__(self):
        super().__init__("ik_check")
        d = self.declare_parameter
        d("contract_path", "")
        d("group_name", "xarm6")
        d("tip_link", "link_eef")
        d("base_frame", "world")
        d("part_frame", "part")
        d("joint_names", ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"])
        d("tool_to_tip_rpy", [0.0, 0.0, 0.0])
        d("orientation_mode", "vertical")
        d("fixed_yaw_ref", [1.0, 0.0, 0.0])
        d("joint_states_topic", "/joint_states")
        d("seed_joints", "")             # "q1,q2,..." (rad): seed the first IK from this pose instead of the current /joint_states
        d("start_layer", 0)
        d("max_layers", 2)
        d("ik_stride", 5)                # solve IK every N ticks (100 Hz ticks, 5 -> 20 Hz)
        d("ik_timeout", 0.05)            # s per IK call
        d("avoid_collisions", True)
        d("jump_threshold", 0.5)         # rad between consecutive IK samples = branch jump
        d("report_path", "/tmp/print_ik_report.json")
        d("joints_path", "/tmp/print_ik_joints.npz")
        d("publish_display", True)
        d("execute", False)               # also send the sampled reference to the controller (fake hardware first)
        d("velocity_scale", 0.2)          # travel planning only
        d("accel_scale", 0.2)
        d("planning_time", 5.0)
        d("direct_travel_max", 0.1)       # rad: moves up to this size skip the planner (layer steps)
        d("pipeline_id", "ompl")
        d("planner_id", "RRTConnectkConfigDefault")
        d("printed_scene", "below")       # below | all | off: printed layers as collision boxes
        d("printed_pad", 0.003)           # m, lateral safety margin around each printed bead
        d("printed_simplify", 0.001)      # m, tolerance when merging bead points into boxes
        # fallbacks when move_group's robot_description cannot be read (xArm6, verify against the URDF)
        d("joint_lower", [-6.2832, -2.059, -3.927, -6.2832, -1.693, -6.2832])
        d("joint_upper", [6.2832, 2.0944, 0.192, 6.2832, 3.1416, 6.2832])
        d("joint_vel", [3.14, 3.14, 3.14, 3.14, 3.14, 3.14])
        # sampler parameters (v_max 0 = median speed of the contract)
        sp = SamplerParams()
        d("v_max", 0.0)
        for k, v in asdict(sp).items():
            if isinstance(v, float) and k != "v_max":
                d(k, float(v))
        d("seam_policy", sp.seam_policy)
        d("seam_guide", [float(x) for x in sp.seam_guide])
        declare_gripper_params(self)
        declare_bench_params(self)
        self.P = lambda n: self.get_parameter(n).value

        self.state = {}
        self._js_subs = {}
        self._subscribe_js(self.P("joint_states_topic"))
        self.ik_cli = self.create_client(GetPositionIK, "/compute_ik")
        self.param_cli = self.create_client(GetParameters, "/move_group/get_parameters")
        self.plan_cli = self.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.exec_cli = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.disp_pub = self.create_publisher(
            DisplayTrajectory, "/display_planned_path",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))

    # ---------- plumbing (same pattern as plan_node) ----------
    def _subscribe_js(self, topic):
        if topic not in self._js_subs:
            self._js_subs[topic] = self.create_subscription(JointState, topic, self._on_js, 10)

    def _on_js(self, msg):
        for n, p in zip(msg.name, msg.position):
            self.state[n] = p

    def _wait(self, fut, timeout):
        t0 = time.time()
        while rclpy.ok() and not fut.done() and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.01)
        return fut.result() if fut.done() else None

    def _wait_for(self, what, ok, timeout=30.0):
        t0 = time.time()
        while rclpy.ok() and not ok() and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not ok():
            raise RuntimeError("timed out waiting for " + what)

    def _wait_joint_states(self):
        t0 = time.time()
        while rclpy.ok() and not self.state and time.time() - t0 < 5.0:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not self.state:
            found = [n for n, types in self.get_topic_names_and_types()
                     if "sensor_msgs/msg/JointState" in types and n.endswith("joint_states")]
            self.get_logger().warn("no data on %s; JointState topics: %s" % (self.P("joint_states_topic"), found))
            for n in found:
                self._subscribe_js(n)
        self._wait_for("joint states (set joint_states_topic)", lambda: len(self.state) > 0, timeout=20.0)

    def _limits(self, names):
        lo, hi, vel = (np.array(self.P(k), float) for k in ("joint_lower", "joint_upper", "joint_vel"))
        src = "profile fallback"
        if self.param_cli.wait_for_service(timeout_sec=2.0):
            req = GetParameters.Request()
            req.names = ["robot_description"]
            res = self._wait(self.param_cli.call_async(req), 5.0)
            if res is not None and res.values and res.values[0].string_value:
                try:
                    lim = parse_urdf_limits(res.values[0].string_value, set(names))
                    if all(n in lim for n in names):
                        u_lo = np.array([lim[n][0] for n in names])
                        u_hi = np.array([lim[n][1] for n in names])
                        u_vel = np.array([lim[n][2] for n in names])
                        bad = ~(np.isfinite(u_lo) & np.isfinite(u_hi) & np.isfinite(u_vel))
                        lo, hi, vel = (np.where(bad, f, u) for f, u in ((lo, u_lo), (hi, u_hi), (vel, u_vel)))
                        src = "move_group robot_description" + (
                            " (non-finite entries for %s replaced by the profile)" % [n for n, b in zip(names, bad) if b]
                            if bad.any() else "")
                    else:
                        self.get_logger().warn("URDF has no limits for %s" % [n for n in names if n not in lim])
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn("could not parse URDF limits: %s" % e)
        self.get_logger().info("joint limits from %s" % src)
        return lo, hi, vel

    def _solve(self, T, seed, names):
        ik = GetPositionIK.Request()
        r = ik.ik_request
        r.group_name = self.P("group_name")
        r.ik_link_name = self.P("tip_link")
        r.avoid_collisions = bool(self.P("avoid_collisions"))
        full = dict(self.state)
        full.update(dict(zip(names, seed)))
        r.robot_state = RobotState()
        r.robot_state.joint_state.name = list(full.keys())
        r.robot_state.joint_state.position = [float(v) for v in full.values()]
        ps = PoseStamped()
        ps.header.frame_id = self.P("base_frame")
        ps.pose = to_pose(T)
        r.pose_stamped = ps
        t = float(self.P("ik_timeout"))
        r.timeout = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
        res = self._wait(self.ik_cli.call_async(ik), 5.0)
        if res is None or res.error_code.val != 1:
            return None
        js = dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))
        if not all(n in js for n in names):
            return None
        return np.array([js[n] for n in names])

    # ---------- main job ----------
    def run(self):
        path = self.P("contract_path")
        if not path:
            raise RuntimeError("contract_path is required")
        with open(path) as f:
            contract = json.load(f)
        names = list(self.P("joint_names"))

        sp = SamplerParams()
        for k, v in asdict(sp).items():
            if isinstance(v, float):
                setattr(sp, k, float(self.P(k)))
        sp.seam_policy = str(self.P("seam_policy"))
        sp.seam_guide = tuple(float(x) for x in self.P("seam_guide"))
        if sp.v_max <= 0:
            speeds = [p["speed"] for p in contract["points"] if p.get("speed")]
            sp.v_max = float(np.median(speeds)) if speeds else 0.025

        self._wait_for("/compute_ik", lambda: self.ik_cli.service_is_ready())
        self._wait_joint_states()
        ensure_gripper_closed(self)
        lo_b, hi_b = contract_bbox(contract["points"])
        setup_bench(self, lo_b, hi_b)             # fit check + table in the planning scene
        self._wait_for("tf %s -> %s" % (self.P("base_frame"), self.P("part_frame")),
                       lambda: self.tf_buf.can_transform(self.P("base_frame"), self.P("part_frame"), rclpy.time.Time()))
        t = self.tf_buf.lookup_transform(self.P("base_frame"), self.P("part_frame"), rclpy.time.Time()).transform
        T_bp = make_T(quat_to_matrix([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]),
                      [t.translation.x, t.translation.y, t.translation.z])
        lo, hi, vel = self._limits(names)

        paths = load_paths(contract)
        printed = PrintedScene(self, contract, T_bp, str(self.P("printed_scene")),
                               float(self.P("printed_pad")), float(self.P("printed_simplify")))
        layers = sorted({p["layer"] for p in paths})[int(self.P("start_layer")):]
        if int(self.P("max_layers")) > 0:
            layers = layers[: int(self.P("max_layers"))]
        paths = [p for p in paths if p["layer"] in layers]
        self.get_logger().info("sampling + IK for %d paths (%d layers), v_max %.1f mm/s, stride %d" % (
            len(paths), len(layers), sp.v_max * 1000, int(self.P("ik_stride"))))

        seed = np.array([self.state.get(n, 0.0) for n in names])
        sj = [v for v in str(self.P("seed_joints")).replace(";", ",").split(",") if v.strip()]
        if sj:
            if len(sj) == len(names):
                seed = np.array([float(v) for v in sj])
                self.get_logger().info("IK seeded from seed_joints (%s), not from the pose the robot is in now" % ", ".join(
                    "%.3f" % v for v in seed))
            else:
                self.get_logger().warn("seed_joints has %d values for %d joints: ignored" % (len(sj), len(names)))
        report, display, saved, executed = [], [], {}, []
        prev_end = None
        for pa in paths:
            printed.advance(pa["layer"])         # layers below this one are now solid
            refs, info = sample_path(pa["P"], pa["Q"], sp, prev_end=prev_end)
            prev_end = refs["pos"][-1]
            n = len(refs["t"])
            stride = max(1, int(self.P("ik_stride")))
            idx = np.unique(np.append(np.arange(0, n, stride), n - 1))
            Ts = target_matrices(refs["pos"][idx], refs["quat"][idx], T_bp, self.P("tool_to_tip_rpy"),
                                 self.P("orientation_mode"), self.P("fixed_yaw_ref"))
            q = np.full((len(idx), len(names)), np.nan)
            for i, T in enumerate(Ts):
                sol = self._solve(T, seed, names)
                if sol is not None:
                    q[i] = sol
                    seed = sol
            tt = refs["t"][idx]
            m = joint_metrics(tt, q, lo, hi, vel, float(self.P("jump_threshold")))
            m.update(layer=pa["layer"], path=pa["path"], duration=info["duration"], length=info["length"],
                     n_corners=info["n_corners"], n_sections=info["n_sections"])
            report.append(m)
            saved["t_%d_%d" % (pa["layer"], pa["path"])] = tt
            saved["q_%d_%d" % (pa["layer"], pa["path"])] = q
            self.get_logger().info("L%d P%d: fails %d/%d | margin %.3f rad (j%s) | speed %.0f%% of limit | jumps %d" % (
                pa["layer"], pa["path"], m["n_fail"], m["n_samples"], m.get("limit_margin_min", float("nan")),
                m.get("limit_margin_joint", "-"), 100 * m.get("peak_speed_ratio", float("nan")), m.get("n_jumps", 0)))
            good = ~np.isnan(q).any(axis=1)
            if good.any():
                rng = np.ptp(q[good], axis=0)
                self.get_logger().info("   q first %s | q last %s | joint range %s" % (
                    np.round(q[good][0], 3).tolist(), np.round(q[good][-1], 3).tolist(), np.round(rng, 3).tolist()))
                if rng.max() < 1e-6:
                    self.get_logger().warn("   all IK solutions are identical: IK may be returning its seed")
            if self.P("execute"):
                if m["n_fail"] or m.get("n_jumps", 0) or not good.all():
                    self.get_logger().error("L%d P%d: IK failures or branch jumps, not executing; stopping" % (pa["layer"], pa["path"]))
                    break
                if not self._travel_to(q[0], names):
                    break
                t_exec = self._execute_reference(tt, q, names)
                if t_exec is None:
                    break
                self.get_logger().info("L%d P%d: executed reference in %.2f s (sampler duration %.2f s)" % (
                    pa["layer"], pa["path"], t_exec, info["duration"]))
                executed.append(dict(layer=pa["layer"], path=pa["path"], executed_s=t_exec, sampler_s=info["duration"]))
            if self.P("publish_display") and good.sum() > 1:
                rt = RobotTrajectory()
                rt.joint_trajectory.joint_names = names
                for tk, qk in zip(tt[good], q[good]):
                    pt = JointTrajectoryPoint()
                    pt.positions = [float(v) for v in qk]
                    pt.time_from_start = Duration(sec=int(tk), nanosec=int((tk - int(tk)) * 1e9))
                    rt.joint_trajectory.points.append(pt)
                display.append(rt)

        self._summary(report)
        if executed:
            self.get_logger().info("=== executed %d paths: %.1f s on the controller, sampler %.1f s ===" % (
                len(executed), sum(e["executed_s"] for e in executed), sum(e["sampler_s"] for e in executed)))
        with open(self.P("report_path"), "w") as f:
            json.dump(dict(sampler=asdict(sp), joints=names, limits=dict(lower=lo.tolist(), upper=hi.tolist(),
                                                                          velocity=[float(v) for v in vel]),
                           paths=report), f, indent=1)
        np.savez(self.P("joints_path"), **saved)
        self.get_logger().info("wrote %s and %s" % (self.P("report_path"), self.P("joints_path")))
        if display:
            msg = DisplayTrajectory()
            msg.model_id = self.P("group_name")
            msg.trajectory = display
            msg.trajectory_start = self._robot_state()    # joints outside the group (closed gripper) keep their state
            self.disp_pub.publish(msg)
            self.get_logger().info("published %d joint paths on /display_planned_path" % len(display))
            t0 = time.time()
            while rclpy.ok() and time.time() - t0 < 2.0:
                rclpy.spin_once(self, timeout_sec=0.1)

    def _send(self, traj):
        """Send a RobotTrajectory to MoveIt's execute_trajectory; return wall time in s, or None on failure."""
        if not self.exec_cli.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("no /execute_trajectory server; not executing")
            return None
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = traj
        t0 = time.time()
        gh = self._wait(self.exec_cli.send_goal_async(goal), 10.0)
        if gh is None or not gh.accepted:
            self.get_logger().error("trajectory rejected by execute_trajectory")
            return None
        res = self._wait(gh.get_result_async(), 600.0)
        dt = time.time() - t0
        if res is None or res.result.error_code.val != 1:
            self.get_logger().error("execution failed (code %s)" % (None if res is None else res.result.error_code.val))
            return None
        return dt

    def _execute_reference(self, tt, q, names):
        """Send the sampled joint reference, timed by the sampler, with finite-difference velocities."""
        t = np.asarray(tt, dtype=float) - float(tt[0])
        vel = np.gradient(q, t, axis=0)
        vel[0] = 0.0
        vel[-1] = 0.0
        rt = RobotTrajectory()
        rt.joint_trajectory.joint_names = list(names)
        for k in range(len(t)):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q[k]]
            pt.velocities = [float(v) for v in vel[k]]
            pt.time_from_start = Duration(sec=int(t[k]), nanosec=int((t[k] - int(t[k])) * 1e9))
            rt.joint_trajectory.points.append(pt)
        return self._send(rt)

    def _direct_move(self, q0, q1, names):
        """Small joint-space move (a layer step) without the planner: smoothstep timing, zero end velocities."""
        dq = np.abs(q1 - q0).max()
        T = max(1.0, 4.0 * dq / 0.3)      # >= 1 s, and slower than 0.075 rad/s average for bigger steps
        rt = RobotTrajectory()
        rt.joint_trajectory.joint_names = list(names)
        for u in np.linspace(0.0, 1.0, 21):
            s = u * u * (3.0 - 2.0 * u)
            ds = 6.0 * u * (1.0 - u) / T
            pt = JointTrajectoryPoint()
            pt.positions = [float(a + (b - a) * s) for a, b in zip(q0, q1)]
            pt.velocities = [float((b - a) * ds) for a, b in zip(q0, q1)]
            t = u * T
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            rt.joint_trajectory.points.append(pt)
        dt = self._send(rt)
        time.sleep(0.3)
        for _ in range(10):
            rclpy.spin_once(self, timeout_sec=0.05)
        return dt is not None

    def _travel_to(self, q_goal, names):
        """Plan and execute a collision-checked move from the current state to the first sample of a path."""
        cur = np.array([self.state.get(n, 0.0) for n in names])
        if np.abs(cur - q_goal).max() < 2e-3:
            return True
        if np.abs(cur - q_goal).max() < float(self.P("direct_travel_max")):
            return self._direct_move(cur, q_goal, names)
        goal = Constraints()
        for n, v in zip(names, q_goal):
            goal.joint_constraints.append(JointConstraint(
                joint_name=n, position=float(v), tolerance_above=1e-3, tolerance_below=1e-3, weight=1.0))
        mp = GetMotionPlan.Request()
        r = mp.motion_plan_request
        r.group_name = self.P("group_name")
        r.pipeline_id = self.P("pipeline_id")
        r.planner_id = self.P("planner_id")
        r.num_planning_attempts = 3
        r.allowed_planning_time = float(self.P("planning_time"))
        r.max_velocity_scaling_factor = float(self.P("velocity_scale"))
        r.max_acceleration_scaling_factor = float(self.P("accel_scale"))
        r.start_state = self._robot_state()
        r.goal_constraints = [goal]
        res = self._wait(self.plan_cli.call_async(mp), float(self.P("planning_time")) * 3 + 10)
        if res is None or res.motion_plan_response.error_code.val != 1:
            self.get_logger().error("travel plan to the start of the path failed (code %s)" % (
                None if res is None else res.motion_plan_response.error_code.val))
            return False
        dt = self._send(res.motion_plan_response.trajectory)
        time.sleep(0.3)      # let /joint_states settle before the next segment
        for _ in range(10):
            rclpy.spin_once(self, timeout_sec=0.05)
        return dt is not None

    def _robot_state(self):
        rs = RobotState()
        rs.joint_state.name = list(self.state.keys())
        rs.joint_state.position = [float(v) for v in self.state.values()]
        return rs

    def _summary(self, report):
        fails = sum(r["n_fail"] for r in report)
        total = sum(r["n_samples"] for r in report)
        jumps = sum(r.get("n_jumps", 0) for r in report)
        margins = [r["limit_margin_min"] for r in report if "limit_margin_min" in r]
        ratios = [r["peak_speed_ratio"] for r in report if "peak_speed_ratio" in r]
        self.get_logger().info(
            "=== %d paths | IK fails %d/%d | branch jumps %d | min limit margin %.3f rad | peak joint speed %.0f%% of limit ===" % (
                len(report), fails, total, jumps, min(margins) if margins else float("nan"),
                100 * max(ratios) if ratios else float("nan")))
        for r in report:
            if r["n_fail"] or r.get("n_jumps"):
                self.get_logger().warn("layer %d path %d: fails %d (first at sample %s), jumps %d (first at %s)" % (
                    r["layer"], r["path"], r["n_fail"], r.get("first_fail"), r.get("n_jumps", 0), r.get("first_jump")))


def main(args=None):
    rclpy.init(args=args)
    node = IKCheck()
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
