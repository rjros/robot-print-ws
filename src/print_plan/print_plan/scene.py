"""Work table in the MoveIt planning scene, and the part-on-table check shared by the planning nodes."""
import math
import time

import numpy as np

from print_plan.transforms import make_T, matrix_to_quat
from print_viz.bench import Bench, declare_params, describe

TABLE_ID = "print_table"


class BenchError(RuntimeError):
    """The part cannot be placed on the table."""


def setup_bench(node, lo, hi):
    """Read the bench parameters, check that the part fits, and put the table into the planning scene.
    lo, hi: bounding box of the contract points in the part frame. Raises if the part does not fit
    (unless allow_outside_table). Never raises because of the scene itself."""
    b = Bench.from_node(node)
    f = b.fit(lo, hi)
    log = node.get_logger()
    msg = describe(b, f)
    if f["fits"]:
        log.info(msg)
    elif b.allow_outside_table:
        log.warn(msg + " (allow_outside_table is set)")
    else:
        raise BenchError(msg + ". Move the part with part_x / part_y / part_yaw_deg, change the table in "
                           "bench.yaml, or set allow_outside_table.")
    T = b.T_world_part(lo, hi)
    log.info("part origin in %s: [%.3f, %.3f, %.3f]" % (node.get_parameter("base_frame").value, *T[:3, 3]))
    if b.table_collision:
        apply_table(node, b)
    return b


def _apply(node, objects, timeout=15.0):
    """Apply collision objects to the planning scene (diff). Returns True on success."""
    import rclpy
    from moveit_msgs.msg import PlanningScene
    from moveit_msgs.srv import ApplyPlanningScene

    cli = getattr(node, "_scene_cli", None)
    if cli is None:
        cli = node._scene_cli = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    t0 = time.time()
    while rclpy.ok() and not cli.service_is_ready() and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not cli.service_is_ready():
        return False
    ps = PlanningScene()
    ps.is_diff = True
    ps.world.collision_objects = list(objects)
    req = ApplyPlanningScene.Request()
    req.scene = ps
    fut = cli.call_async(req)
    t0 = time.time()
    while rclpy.ok() and not fut.done() and time.time() - t0 < 10.0:
        rclpy.spin_once(node, timeout_sec=0.02)
    return bool(fut.done() and fut.result() is not None and fut.result().success)


def _box_object(node, obj_id, boxes_world):
    """boxes_world: list of (centre xyz, quaternion xyzw, size xyz) in the base frame."""
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import CollisionObject
    from shape_msgs.msg import SolidPrimitive

    co = CollisionObject()
    co.header.frame_id = node.get_parameter("base_frame").value
    co.id = obj_id
    for c, q, size in boxes_world:
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.BOX
        prim.dimensions = [float(v) for v in size]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = [float(v) for v in c]
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = [float(v) for v in q]
        co.primitives.append(prim)
        co.primitive_poses.append(pose)
    co.operation = CollisionObject.ADD
    return co


def apply_table(node, b, timeout=15.0):
    log = node.get_logger()
    centre, q = b.box_pose_world()
    co = _box_object(node, TABLE_ID, [(centre, q, (b.table_length, b.table_width, b.table_height))])
    if _apply(node, [co], timeout):
        log.info("table: box %.2f x %.2f x %.2f m centred at [%.3f, %.3f, %.3f] added to the planning scene" % (
            b.table_length, b.table_width, b.table_height, *centre))
        return True
    log.warn("table: could not add the box to the planning scene")
    return False


# ------------------------------------------------------------------ printed layers

def simplify(P, tol):
    """Douglas-Peucker: keep the vertices that matter within `tol` metres."""
    P = np.asarray(P, float)
    n = len(P)
    if n <= 2:
        return P
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        d = P[b] - P[a]
        L = np.linalg.norm(d)
        seg = P[a + 1:b] - P[a]
        dist = np.linalg.norm(seg, axis=1) if L < 1e-12 else np.linalg.norm(np.cross(seg, d / L), axis=1)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = a + 1 + k
            keep[m] = True
            stack.append((a, m))
            stack.append((m, b))
    return P[keep]


def polyline_boxes(P, width, height, tol=0.001, pad=0.0):
    """One box per simplified segment of a printed bead (part frame). The bead lies below the nozzle path:
    its top is at the path z. Returns [(centre xyz, yaw rad, size xyz)]. Layers are assumed planar."""
    S = simplify(P, tol)
    out = []
    for p0, p1 in zip(S[:-1], S[1:]):
        d = p1 - p0
        L = math.hypot(d[0], d[1])
        if L < 1e-9:
            continue
        c = (p0 + p1) / 2.0
        out.append(([c[0], c[1], c[2] - height / 2.0], math.atan2(d[1], d[0]), [L + width, width + 2 * pad, height]))
    return out


def layer_polylines(contract):
    """{layer: [ (K,3) arrays ]}: the deposit points, one polyline per contiguous run of a path."""
    runs = {}
    key, cur = None, None
    for p in contract["points"]:
        if not p.get("deposit", True):
            key, cur = None, None
            continue
        k = (p["layer"], p["path"])
        if k != key:
            cur = []
            runs.setdefault(p["layer"], []).append(cur)
            key = k
        cur.append(p["position"])
    return {L: [np.array(r, float) for r in rs if len(r) >= 2] for L, rs in runs.items()}


def boxes_to_world(boxes, T_wp):
    out = []
    for centre, yaw, size in boxes:
        cy, sy = math.cos(yaw), math.sin(yaw)
        M = T_wp @ make_T(np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]), centre)
        out.append((M[:3, 3], matrix_to_quat(M[:3, :3]), size))
    return out


class PrintedScene:
    """Printed material as collision boxes in the planning scene, added layer by layer.
    mode: "below" = only layers under the one being checked (what exists while printing),
          "all"   = every layer at once (sanity test: the arm must then collide everywhere),
          "off"   = nothing."""

    def __init__(self, node, contract, T_wp, mode="below", pad=0.003, tol=0.001):
        self.node, self.mode = node, mode
        meta = contract["meta"]
        width = float(meta.get("bead_width_m", 0.006))
        height = float(meta.get("layer_height_m", 0.003))
        self.layers = {}
        for L, polys in layer_polylines(contract).items():
            boxes = []
            for P in polys:
                boxes += polyline_boxes(P, width, height, tol, pad)
            self.layers[L] = boxes_to_world(boxes, T_wp)
        self.added = set()
        self.n_boxes = 0
        if mode == "off":
            return
        self._remove_all()
        if mode == "all":
            for L in sorted(self.layers):
                self._add(L)
        node.get_logger().info("printed layers: %d layers, %d boxes (mode %s, lateral pad %.1f mm)" % (
            len(self.layers), sum(len(v) for v in self.layers.values()), mode, pad * 1000))

    def _remove_all(self):
        from moveit_msgs.msg import CollisionObject
        objs = []
        for L in self.layers:
            co = CollisionObject()
            co.id = "print_L%d" % L
            co.header.frame_id = self.node.get_parameter("base_frame").value
            co.operation = CollisionObject.REMOVE
            objs.append(co)
        if objs:
            _apply(self.node, objs)

    def _add(self, L):
        boxes = self.layers.get(L, [])
        if boxes and _apply(self.node, [_box_object(self.node, "print_L%d" % L, boxes)]):
            self.n_boxes += len(boxes)
        elif boxes:
            self.node.get_logger().warn("printed layer %d: could not add its boxes to the planning scene" % L)
        self.added.add(L)

    def advance(self, layer):
        """Make sure every layer below `layer` is in the scene."""
        if self.mode != "below":
            return
        for L in sorted(self.layers):
            if L < layer and L not in self.added:
                self._add(L)


def contract_bbox(points):
    P = np.array([p["position"] for p in points], float)
    return P.min(axis=0), P.max(axis=0)
