"""Record /joint_states while a trajectory runs, then compute the tip path with /compute_fk and report
speed, acceleration and jerk of the tip.

    ros2 run print_plan tip_trace_node --ros-args -p out:=/tmp/trace_moveit.npz
    (run the plan, then Ctrl+C here when it has finished)

`tip_compare` prints two saved traces side by side.
"""
import sys
import time

import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetPositionFK
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from print_plan.tip_metrics import format_table, tip_metrics


class TipTrace(Node):
    def __init__(self):
        super().__init__("tip_trace")
        d = self.declare_parameter
        d("out", "/tmp/tip_trace.npz")
        d("tip_link", "link_tcp")
        d("base_frame", "world")
        d("v_ref", 0.025)
        d("fk_rate", 100.0)               # Hz, trace decimated to this before FK
        d("duration", 0.0)                # s, 0 = until Ctrl+C
        self.P = lambda n: self.get_parameter(n).value
        self.rows = []
        self.sub = self.create_subscription(JointState, "/joint_states", self._on, 50)
        self.fk = self.create_client(GetPositionFK, "/compute_fk")

    def _on(self, msg):
        s = msg.header.stamp
        t = s.sec + s.nanosec * 1e-9
        if t == 0.0:
            t = self.get_clock().now().nanoseconds * 1e-9
        self.rows.append((t, list(msg.name), [float(x) for x in msg.position]))

    def record(self):
        d = float(self.P("duration"))
        t0 = time.time()
        self.get_logger().info("recording /joint_states%s; Ctrl+C to stop" % (" for %.0f s" % d if d > 0 else ""))
        try:
            while rclpy.ok() and (d <= 0 or time.time() - t0 < d):
                rclpy.spin_once(self, timeout_sec=0.1)
        except KeyboardInterrupt:
            pass

    def process(self):
        if len(self.rows) < 20:
            self.get_logger().error("only %d joint states recorded" % len(self.rows))
            return
        t = np.array([r[0] for r in self.rows])
        raw = str(self.P("out")).replace(".npz", "") + "_raw.npz"
        np.savez(raw, t=t, names=np.array(self.rows[0][1]), q=np.array([r[2] for r in self.rows]))
        self.get_logger().info("raw joint states saved to %s" % raw)
        # keep only the stretch where the arm moved
        q0 = np.array(self.rows[0][2])
        step = max(1, int(round(len(t) / max(1.0, (t[-1] - t[0]) * float(self.P("fk_rate"))))))
        sel = list(range(0, len(t), step))
        if not self.fk.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("no /compute_fk service")
            return
        self.get_logger().info("recorded %d states over %.1f s; running FK on %d" % (len(t), t[-1] - t[0], len(sel)))
        pos, ts = [], []
        for i in sel:
            _, names, q = self.rows[i]
            rq = GetPositionFK.Request()
            rq.header = Header(frame_id=self.P("base_frame"))
            rq.fk_link_names = [self.P("tip_link")]
            rq.robot_state = RobotState()
            rq.robot_state.joint_state.name = names
            rq.robot_state.joint_state.position = q
            fut = self.fk.call_async(rq)
            t_w = time.time()
            while rclpy.ok() and not fut.done() and time.time() - t_w < 2.0:
                rclpy.spin_once(self, timeout_sec=0.005)
            r = fut.result() if fut.done() else None
            if r is None or r.error_code.val != 1 or not r.pose_stamped:
                continue
            p = r.pose_stamped[0].pose.position
            pos.append([p.x, p.y, p.z])
            ts.append(t[i])
        pos, ts = np.array(pos), np.array(ts)
        np.savez(self.P("out"), t=ts, pos=pos)
        m = tip_metrics(ts, pos, float(self.P("v_ref")))
        self.get_logger().info("saved %d tip samples to %s" % (len(ts), self.P("out")))
        print(format_table([("this trace", m)]))


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)   # Ctrl+C must not close the context
    node = TipTrace()
    try:
        node.record()
        node.process()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def compare(argv=None):
    """tip_compare LABEL=trace.npz [LABEL=trace.npz ...] [--vref 0.025]"""
    argv = list(sys.argv[1:] if argv is None else argv)
    v_ref = 0.025
    if "--vref" in argv:
        i = argv.index("--vref")
        v_ref = float(argv[i + 1])
        del argv[i:i + 2]
    named = []
    for a in argv:
        label, _, path = a.partition("=")
        z = np.load(path)
        named.append((label, tip_metrics(z["t"], z["pos"], v_ref)))
    print(format_table(named))


if __name__ == "__main__":
    main()
