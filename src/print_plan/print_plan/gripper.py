"""Simulation stand-in for the extruder: close the xArm gripper so the fingertips (link_tcp) act as the nozzle.

Used by plan_node and ik_check_node right after the joint states arrive. It never raises: if there is no gripper,
or no controller answers, it logs why and the node carries on (the check then runs with the gripper as it is).
"""
import time

_AUTO = ("/xarm_gripper_traj_controller/follow_joint_trajectory", "/xarm_gripper/gripper_action")


def gripper_is_closed(state, joint, target, tol):
    """True when `joint` is in the joint-state dict and within `tol` of the closed value."""
    return joint in state and abs(state[joint] - target) <= tol


def declare_gripper_params(node):
    d = node.declare_parameter
    d("close_gripper", True)             # close the gripper before checking (simulation stand-in for the extruder)
    d("gripper_joint", "drive_joint")
    d("gripper_closed", 0.85)            # rad, closed value of the xArm gripper drive joint (0 = open)
    d("gripper_tol", 0.05)
    d("gripper_action", "")              # "" = try the usual xarm_ros2 action names
    d("gripper_timeout", 20.0)           # s to wait for the controller, and again for the joint to arrive


def _spin_until(node, pred, timeout):
    import rclpy
    t0 = time.time()
    while rclpy.ok() and not pred() and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.05)
    return pred()


def _find_server(node, names, timeout):
    """Return (kind, client) for the first action server that answers, or (None, None)."""
    from control_msgs.action import FollowJointTrajectory, GripperCommand
    from rclpy.action import ActionClient
    clients = []
    for name in names:
        if name.endswith("follow_joint_trajectory"):
            clients.append(("trajectory", ActionClient(node, FollowJointTrajectory, name)))
        else:
            clients.append(("command", ActionClient(node, GripperCommand, name)))
    found = []

    def ready():
        for kind, c in clients:
            if c.server_is_ready():
                found.append((kind, c))
                return True
        return False
    _spin_until(node, ready, timeout)
    return found[0] if found else (None, None)


def ensure_gripper_closed(node):
    P = lambda n: node.get_parameter(n).value  # noqa: E731
    log = node.get_logger()
    if not P("close_gripper"):
        return True
    joint, target, tol, tmo = P("gripper_joint"), float(P("gripper_closed")), float(P("gripper_tol")), float(P("gripper_timeout"))
    _spin_until(node, lambda: joint in node.state, 3.0)
    if joint not in node.state:
        log.info("gripper: no joint '%s' in the joint states, so no gripper to close" % joint)
        return False
    if gripper_is_closed(node.state, joint, target, tol):
        log.info("gripper: already closed (%s = %.3f)" % (joint, node.state[joint]))
        return True
    try:
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory, GripperCommand
        from trajectory_msgs.msg import JointTrajectoryPoint
    except ImportError as e:
        log.warn("gripper: cannot close it (%s); install control_msgs" % e)
        return False
    names = [P("gripper_action")] if P("gripper_action") else list(_AUTO)
    kind, client = _find_server(node, names, tmo)
    if client is None:
        log.warn("gripper: no action server among %s; close it by hand or set gripper_action" % names)
        return False
    if kind == "trajectory":
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [joint]
        pt = JointTrajectoryPoint()
        pt.positions = [target]
        pt.time_from_start = Duration(sec=2)
        goal.trajectory.points = [pt]
    else:
        goal = GripperCommand.Goal()
        goal.command.position = target
        goal.command.max_effort = 10.0
    fut = client.send_goal_async(goal)
    _spin_until(node, fut.done, 5.0)
    handle = fut.result() if fut.done() else None
    if handle is None or not handle.accepted:
        log.warn("gripper: the close goal was not accepted")
        return False
    res = handle.get_result_async()
    _spin_until(node, res.done, 10.0)
    ok = _spin_until(node, lambda: gripper_is_closed(node.state, joint, target, tol), 10.0)
    if ok:
        log.info("gripper: closed (%s = %.3f)" % (joint, node.state[joint]))
    else:
        log.warn("gripper: sent the close goal but %s = %s, expected about %.2f; check it in RViz"
                 % (joint, "%.3f" % node.state[joint] if joint in node.state else "n/a", target))
    return ok
