#!/usr/bin/env python3
"""Live monitor of a print run (Gazebo or any ROS 2 robot with TF). Run it in its own terminal, in the ROS shell:

    python3 scripts/monitor_run.py                                   # tip, tilt, table clearance, collision
    python3 scripts/monitor_run.py --contract data/contracts/cylinder_r40.json --csv /tmp/run.csv

One line per tick:
    t        simulation time (s)
    tip      link_tcp position in the world (arm base) frame, m
    tilt     angle between the tool z axis and straight down, degrees (0 = vertical)
    tcp-tab  height of the tool point over the table top, mm (negative = below the table top)
    low-tab  lowest of the gripper frames (link6, link_tcp, fingers) over the table top, mm. These are frame origins,
             not the mesh bottoms: the real finger surface is a bit lower than the finger frame
    plan     distance of the tip to the nearest planned point of the contract (needs --contract and the `part` TF frame)
    jerr     largest joint error of the trajectory controller, mrad
    v        tip speed, mm/s
    coll     MoveIt state validity of the measured joint state (needs move_group; the table is in its scene when the
             bench has table_collision true). Names the colliding bodies. This is MoveIt's model, not Gazebo's contacts:
             a Gazebo contact with no MoveIt collision means the collision meshes differ.

Ctrl-C prints a summary (largest tilt, lowest clearance, collision ticks, tracking).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

FRAMES = ("link6", "link_tcp", "left_finger", "right_finger")


# ---- pure helpers (no ROS), tested in gui/test/test_monitor.py ----
def quat_to_matrix(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tilt_deg(R):
    """Angle between the tool z axis (third column) and straight down."""
    return math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 2])))))


def lean_azimuth_deg(R):
    """Direction (world, degrees from +x) the tool axis leans towards; meaningless when the tilt is ~0."""
    return math.degrees(math.atan2(float(R[1, 2]), float(R[0, 2])))


def table_top_z(bench_path):
    """(top z of the table in the world frame, table_collision flag) from a bench yaml; (None, None) when unreadable."""
    try:
        import yaml
        with open(bench_path) as f:
            data = yaml.safe_load(f) or {}
        for v in data.values():
            if isinstance(v, dict) and "ros__parameters" in v:
                p = v["ros__parameters"]
                return float(p.get("floor_z", 0.0)) + float(p.get("table_height", 0.1)), bool(p.get("table_collision", True))
    except Exception:  # noqa: BLE001
        pass
    return None, None


def load_points(contract_path):
    """Contract positions in the part frame: (all points, deposit points) as (n, 3) arrays."""
    with open(contract_path) as f:
        pts = json.load(f)["points"]
    P = np.array([p["position"] for p in pts], float)
    D = np.array([bool(p.get("deposit")) for p in pts])
    return P, P[D]


def nearest(points, p):
    if points is None or len(points) == 0:
        return None
    return float(np.min(np.linalg.norm(points - np.asarray(p, float), axis=1)))


class Stats:
    def __init__(self):
        self.n = 0
        self.max_tilt = 0.0
        self.min_tcp = None
        self.min_low = None
        self.coll_ticks = 0
        self.coll_bodies = set()
        self.plan = []
        self.max_jerr = 0.0

    def add(self, tilt, tcp, low, coll, plan, jerr):
        self.n += 1
        self.max_tilt = max(self.max_tilt, tilt)
        if tcp is not None:
            self.min_tcp = tcp if self.min_tcp is None else min(self.min_tcp, tcp)
        if low is not None:
            self.min_low = low if self.min_low is None else min(self.min_low, low)
        if coll:
            self.coll_ticks += 1
            self.coll_bodies.update(coll)
        if plan is not None:
            self.plan.append(plan)
        if jerr is not None:
            self.max_jerr = max(self.max_jerr, jerr)

    def summary(self):
        f = lambda v, u="mm": "n/a" if v is None else "%.1f %s" % (v, u)
        pl = "n/a" if not self.plan else "mean %.1f mm, max %.1f mm" % (np.mean(self.plan), np.max(self.plan))
        return ("%d ticks | largest tilt %.2f deg | lowest tool point over the table %s | lowest gripper frame %s | "
                "collision ticks %d %s | tip to plan: %s | largest joint error %.1f mrad" % (
                    self.n, self.max_tilt, f(self.min_tcp), f(self.min_low), self.coll_ticks,
                    sorted(self.coll_bodies) if self.coll_bodies else "", pl, self.max_jerr * 1000.0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "sim",
                                                    "current", "bench.yaml"), help="bench yaml (table height)")
    ap.add_argument("--contract", default="", help="contract json: also show the distance of the tip to the plan")
    ap.add_argument("--world", default="world", help="reference frame (the arm base)")
    ap.add_argument("--tip", default="link_tcp")
    ap.add_argument("--part-frame", default="part")
    ap.add_argument("--group", default="xarm6", help="MoveIt group for the state validity check")
    ap.add_argument("--controller", default="xarm6_traj_controller")
    ap.add_argument("--rate", type=float, default=4.0, help="lines per second")
    ap.add_argument("--no-collision", action="store_true", help="skip the MoveIt state validity service")
    ap.add_argument("--wall-time", action="store_true", help="the simulation does not use sim time")
    ap.add_argument("--csv", default="", help="also write every tick to this csv file")
    ap.add_argument("--tilt-warn", type=float, default=2.0, help="deg")
    a = ap.parse_args(argv)

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from tf2_ros import Buffer, TransformListener

    try:
        from moveit_msgs.msg import RobotState
        from moveit_msgs.srv import GetStateValidity
    except Exception:  # noqa: BLE001
        GetStateValidity = None
    try:
        from control_msgs.msg import JointTrajectoryControllerState
    except Exception:  # noqa: BLE001
        JointTrajectoryControllerState = None

    top_z, table_flag = table_top_z(os.path.abspath(a.bench))
    pts_all, pts_dep = (load_points(a.contract) if a.contract else (None, None))

    rclpy.init()
    node = Node("print_monitor", parameter_overrides=[] if a.wall_time else [
        rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
    buf = Buffer()
    TransformListener(buf, node)
    live = {}
    jerr = {"v": None}

    def on_js(msg):
        for n, p in zip(msg.name, msg.position):
            live[n] = p

    node.create_subscription(JointState, "/joint_states", on_js, 10)
    if JointTrajectoryControllerState is not None:
        def on_state(msg):
            if msg.error.positions:
                jerr["v"] = max(abs(v) for v in msg.error.positions)
        node.create_subscription(JointTrajectoryControllerState, "/%s/controller_state" % a.controller, on_state, 10)

    val = {"coll": [], "ok": None, "pending": None, "asked": 0.0, "note": ""}
    cli = None
    if GetStateValidity is not None and not a.no_collision:
        cli = node.create_client(GetStateValidity, "/check_state_validity")

    def ask_validity():
        if cli is None or val["pending"] is not None or not live or time.time() - val["asked"] < 0.4:
            return
        if not cli.service_is_ready():
            val["note"] = "no /check_state_validity (is move_group up?)"
            return
        req = GetStateValidity.Request()
        req.group_name = a.group
        rs = RobotState()
        rs.joint_state.name = list(live.keys())
        rs.joint_state.position = [float(v) for v in live.values()]
        req.robot_state = rs
        val["pending"] = cli.call_async(req)
        val["asked"] = time.time()

    def read_validity():
        f = val["pending"]
        if f is not None and f.done():
            try:
                r = f.result()
                val["ok"] = bool(r.valid)
                val["coll"] = sorted({"%s~%s" % (c.contact_body_1, c.contact_body_2) for c in r.contacts})
                if not r.valid and not r.contacts:
                    val["coll"] = ["invalid state (limits or collision, no contact info)"]
                val["note"] = ""
            except Exception as e:  # noqa: BLE001
                val["note"] = "validity call failed: %s" % e
            val["pending"] = None

    def pose(frame, ref):
        try:
            t = buf.lookup_transform(ref, frame, rclpy.time.Time()).transform
        except Exception:  # noqa: BLE001
            return None
        R = quat_to_matrix(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w)
        return R, np.array([t.translation.x, t.translation.y, t.translation.z])

    print("monitor: tip %s in %s | table top z %s | table in MoveIt scene: %s | contract: %s" % (
        a.tip, a.world, "%.3f m" % top_z if top_z is not None else "unknown (bench file not found: use --bench)",
        {True: "yes", False: "NO (table_collision false)", None: "unknown"}[table_flag], a.contract or "none"))
    print("%8s  %-22s %6s %8s %8s %7s %6s %6s  %s" % ("t", "tip x y z (m)", "tilt", "tcp-tab", "low-tab", "plan", "jerr",
                                                       "v", "coll"))
    csv = open(a.csv, "w") if a.csv else None
    if csv:
        csv.write("t,x,y,z,tilt_deg,tcp_over_table_mm,low_over_table_mm,plan_mm,joint_err_mrad,speed_mm_s,collision\n")
    st = Stats()
    last = None
    period = 1.0 / max(a.rate, 0.1)
    next_print = time.time()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            ask_validity()
            read_validity()
            if time.time() < next_print:
                continue
            next_print = time.time() + period
            p = pose(a.tip, a.world)
            if p is None:
                print("   waiting for TF %s -> %s ..." % (a.world, a.tip))
                continue
            R, tip = p
            now = node.get_clock().now().nanoseconds * 1e-9
            tilt = tilt_deg(R)
            tcp = None if top_z is None else (tip[2] - top_z) * 1000.0
            low = None
            if top_z is not None:
                zs = [q[1][2] for q in (pose(f, a.world) for f in FRAMES) if q is not None]
                low = (min(zs) - top_z) * 1000.0 if zs else None
            plan = None
            if pts_all is not None:
                pp = pose(a.part_frame, a.world)
                if pp is not None:
                    local = pp[0].T @ (tip - pp[1])           # tip in the part frame
                    plan = nearest(pts_all, local)
                    plan = None if plan is None else plan * 1000.0
            speed = 0.0 if last is None or now <= last[0] else float(np.linalg.norm(tip - last[1]) / (now - last[0])) * 1000.0
            last = (now, tip)
            je = jerr["v"]
            coll = val["coll"] if val["ok"] is False else []
            st.add(tilt, tcp, low, coll, plan, je)
            flags = []
            if tilt > a.tilt_warn:
                flags.append("TILT>%.0f" % a.tilt_warn)
            if low is not None and low < 0:
                flags.append("GRIPPER BELOW TABLE TOP")
            cs = "COLLISION " + ", ".join(coll) if coll else ("ok" if val["ok"] else (val["note"] or "-"))
            print("%8.2f  %7.3f %7.3f %7.3f %6.2f %8s %8s %7s %6s %6.1f  %s %s" % (
                now, tip[0], tip[1], tip[2], tilt, "-" if tcp is None else "%.1f" % tcp, "-" if low is None else "%.1f" % low,
                "-" if plan is None else "%.1f" % plan, "-" if je is None else "%.1f" % (je * 1000), speed, cs,
                ("<< " + " ".join(flags)) if flags else ""))
            if csv:
                csv.write("%.3f,%.5f,%.5f,%.5f,%.3f,%s,%s,%s,%s,%.1f,%s\n" % (
                    now, tip[0], tip[1], tip[2], tilt, "" if tcp is None else "%.2f" % tcp, "" if low is None else "%.2f" % low,
                    "" if plan is None else "%.2f" % plan, "" if je is None else "%.2f" % (je * 1000), speed, ";".join(coll)))
                csv.flush()
    except KeyboardInterrupt:
        pass
    finally:
        print("\nsummary: " + st.summary())
        if csv:
            csv.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
