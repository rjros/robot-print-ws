"""Work table (bench): where parts may be printed, and where the part sits on it. Pure numpy, no ROS.

Frames: `table` has its origin at the centre of the top surface, x along the table length, z up.
        `part`  is the contract frame. The part's bounding-box centre (XY) is put at (part_x, part_y) on the
        table, rotated by part_yaw_deg about that point; the part's own z = 0 sits on the table top.
Defaults put the part at the table centre.
"""
import math
from dataclasses import dataclass

import numpy as np

PARAMS = dict(
    table_length=0.50,        # m, along the table x axis
    table_width=0.40,         # m, along the table y axis
    table_height=0.10,        # m, from floor_z up to the table top
    table_x=0.50,             # m, centre of the table top in the world frame
    table_y=0.0,
    table_yaw_deg=0.0,
    table_margin=0.02,        # m, keep-out border: the print area is the top minus this on every side
    floor_z=0.0,              # m, world z of the table's underside (the arm base plane)
    part_x=0.0,               # m, part bounding-box centre on the table (table frame); 0, 0 = centre
    part_y=0.0,
    part_yaw_deg=0.0,
    part_z=0.0,               # m, the part raised above the table top (gripper clearance in simulation, 0 on a real printer)
    max_part_height=0.0,      # m, 0 = no limit
    table_collision=True,     # add the table to the MoveIt planning scene as a box
    allow_outside_table=False,
)


OVERRIDES = ("part_x", "part_y", "part_yaw_deg")      # may also be set per run (launch arguments)
NOT_SET = float("nan")


def default_file():
    from ament_index_python.packages import get_package_share_directory
    import os
    return os.path.join(get_package_share_directory("print_viz"), "config", "bench.yaml")


def declare_params(node):
    """bench_file: path of the yaml ("" = the packaged one). part_x / part_y / part_yaw_deg: optional overrides."""
    node.declare_parameter("bench_file", "")
    for k in OVERRIDES:
        node.declare_parameter(k, NOT_SET)


def load_file(path):
    """Read the bench yaml (the `ros__parameters` block under any top-level key). Missing keys keep their
    defaults; unknown keys are an error, so a typo does not go unnoticed."""
    import yaml
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    block = {}
    for _, v in data.items():
        if isinstance(v, dict) and "ros__parameters" in v:
            block = v["ros__parameters"] or {}
            break
    unknown = sorted(set(block) - set(PARAMS))
    if unknown:
        raise ValueError("%s: unknown keys %s (valid: %s)" % (path, unknown, ", ".join(PARAMS)))
    out = {}
    for k, default in PARAMS.items():
        v = block.get(k, default)
        out[k] = bool(v) if isinstance(default, bool) else float(v)
    return out


def _rz(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def yaw_quat(deg):
    a = math.radians(deg) / 2.0
    return [0.0, 0.0, math.sin(a), math.cos(a)]


@dataclass
class Bench:
    table_length: float = PARAMS["table_length"]
    table_width: float = PARAMS["table_width"]
    table_height: float = PARAMS["table_height"]
    table_x: float = PARAMS["table_x"]
    table_y: float = PARAMS["table_y"]
    table_yaw_deg: float = PARAMS["table_yaw_deg"]
    table_margin: float = PARAMS["table_margin"]
    floor_z: float = PARAMS["floor_z"]
    part_x: float = PARAMS["part_x"]
    part_y: float = PARAMS["part_y"]
    part_yaw_deg: float = PARAMS["part_yaw_deg"]
    part_z: float = PARAMS["part_z"]
    max_part_height: float = PARAMS["max_part_height"]
    table_collision: bool = PARAMS["table_collision"]
    allow_outside_table: bool = PARAMS["allow_outside_table"]

    @classmethod
    def from_file(cls, path, **overrides):
        vals = load_file(path)
        vals.update({k: v for k, v in overrides.items() if v is not None and not (isinstance(v, float) and math.isnan(v))})
        return cls(**vals)

    @classmethod
    def from_node(cls, node):
        path = node.get_parameter("bench_file").value or default_file()
        b = cls.from_file(path, **{k: node.get_parameter(k).value for k in OVERRIDES})
        node.get_logger().info("work table from %s" % path)
        return b

    @property
    def top_z(self):
        return self.floor_z + self.table_height

    def T_world_table(self):
        return _T(_rz(self.table_yaw_deg), [self.table_x, self.table_y, self.top_z])

    def T_table_part(self, lo, hi):
        cx, cy = (np.asarray(lo, float)[:2] + np.asarray(hi, float)[:2]) / 2.0
        return _T(np.eye(3), [self.part_x, self.part_y, self.part_z]) @ _T(_rz(self.part_yaw_deg), [0, 0, 0]) \
            @ _T(np.eye(3), [-cx, -cy, 0.0])

    def T_world_part(self, lo, hi):
        return self.T_world_table() @ self.T_table_part(lo, hi)

    def box_pose_world(self):
        """(centre xyz, quaternion xyzw) of the table box in the world frame."""
        c = self.T_world_table() @ np.array([0.0, 0.0, -self.table_height / 2.0, 1.0])
        return c[:3], yaw_quat(self.table_yaw_deg)

    def print_area(self):
        """Half sizes (x, y) of the print area in the table frame."""
        return self.table_length / 2.0 - self.table_margin, self.table_width / 2.0 - self.table_margin

    def fit(self, lo, hi):
        """Does the part's bounding box (conservative for rotated parts) lie inside the print area?"""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        T = self.T_table_part(lo, hi)
        corners = np.array([[x, y, 0.0, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
        xy = (T @ corners.T).T[:, :2]
        ext = np.abs(xy).max(axis=0)
        half = np.array(self.print_area())
        over = ext - half                                   # > 0 = beyond the print area
        height_ok = self.max_part_height <= 0 or hi[2] <= self.max_part_height + 1e-9
        fits = bool(np.all(over <= 1e-9) and height_ok)
        return dict(fits=fits, overflow_mm=[float(v) * 1000 for v in over], height_ok=bool(height_ok),
                    footprint_mm=[float(2 * v) * 1000 for v in ext], print_area_mm=[float(2 * v) * 1000 for v in half])


def describe(b, f):
    s = "table %.0f x %.0f x %.0f mm, print area %.0f x %.0f mm; part extent from the table centre %.0f x %.0f mm" % (
        b.table_length * 1000, b.table_width * 1000, b.table_height * 1000, f["print_area_mm"][0], f["print_area_mm"][1],
        f["footprint_mm"][0], f["footprint_mm"][1])
    if f["fits"]:
        return s + ": fits (spare %.0f / %.0f mm per side)" % (-f["overflow_mm"][0], -f["overflow_mm"][1])
    why = []
    if max(f["overflow_mm"]) > 1e-6:
        why.append("sticks out by %.0f mm in x, %.0f mm in y" % (max(f["overflow_mm"][0], 0), max(f["overflow_mm"][1], 0)))
    if not f["height_ok"]:
        why.append("taller than max_part_height")
    return s + ": DOES NOT FIT (" + "; ".join(why) + ")"
