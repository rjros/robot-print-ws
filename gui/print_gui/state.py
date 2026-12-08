"""Application state: plain Python, no Qt, no ROS. Views subscribe and redraw on change."""
import os

import numpy as np

from print_gui import paths, profiles  # noqa: F401  (paths sets sys.path)
from print_gui.robot import RobotModel
from print_viz.bench import Bench
from print_viz.contract import load_contract


class AppState:
    def __init__(self, bench_file=None):
        self.bench_file = bench_file or paths.DEFAULT_BENCH
        self.bench = Bench.from_file(self.bench_file)
        self.stl_path = None
        self.contract_path = None
        self.contract = None
        self.robot_name = None
        self.profile = None
        self.robot = None
        self.q = {}                   # joint name -> value (rad) shown in the 3D view
        self.start = {}               # joint name -> the home/start pose selected in Setup: the seed of every reach and IK check
        self.stl_extent = None        # (lo, hi) in m, part frame, from the STL before a contract exists
        self.reach = None             # ReachRun of the last quick reach check; cleared when its inputs change
        self.collision = None         # CollisionRun over that reach result; cleared with it
        self.tool = dict(profiles.TOOL_DEFAULTS)   # collision model of the arm and tool (from the profile, editable in Setup)
        self._listeners = []

    # ---- observers ----
    def subscribe(self, fn):
        self._listeners.append(fn)

    def _notify(self, what):
        if what in ("part", "placement", "bench", "robot", "start"):
            self.reach = None
            self.collision = None
        if what == "tool":
            self.collision = None
        for fn in list(self._listeners):
            fn(what)

    # ---- part ----
    def set_stl(self, path, extent=None):
        self.stl_path = path
        self.stl_extent = None if extent is None else (np.asarray(extent[0], float), np.asarray(extent[1], float))
        self.contract = None
        self.contract_path = None
        self._notify("part")

    def clear_part(self):
        """Take the part off the table: no STL, no contract; the table, placement and arm stay."""
        self.stl_path = None
        self.stl_extent = None
        self.contract = None
        self.contract_path = None
        self._notify("part")

    def set_contract(self, path):
        self.contract = load_contract(path)
        self.contract_path = path
        self._notify("part")

    @property
    def bbox(self):
        """Contract bounding box (m) in the part frame, or None without a contract."""
        if self.contract is not None:
            return self.contract.bbox()
        return self.stl_extent

    # ---- placement ----
    def set_placement(self, x=None, y=None, yaw_deg=None, z=None):
        if x is not None:
            self.bench.part_x = float(x)
        if y is not None:
            self.bench.part_y = float(y)
        if yaw_deg is not None:
            self.bench.part_yaw_deg = float(yaw_deg)
        if z is not None:
            self.bench.part_z = float(z)
        self._notify("placement")

    def load_bench(self, path):
        self.bench = Bench.from_file(path)
        self.bench_file = path
        self._notify("bench")

    def fit(self):
        b = self.bbox
        if b is None:
            return None
        return self.bench.fit(*b)

    def world_transform(self):
        b = self.bbox
        return None if b is None else self.bench.T_world_part(*b)

    @staticmethod
    def stl_name(path):
        return os.path.splitext(os.path.basename(path))[0] if path else ""

    # ---- robot ----
    def set_robot(self, name):
        prof = profiles.load_profile(name)
        self.robot = RobotModel(prof["urdf_path"])
        self.profile = prof
        self.robot_name = name
        self.tool = dict(prof["tool"])
        self.q = dict(zip(prof["joint_names"], prof["home"]))
        self.start = dict(self.q)
        if prof["gripper_joint"]:
            self.q[prof["gripper_joint"]] = float(prof["gripper_closed"])
        self._notify("robot")

    def set_tool(self, **kw):
        self.tool.update({k: float(v) for k, v in kw.items() if k in profiles.TOOL_DEFAULTS})
        self._notify("tool")

    def tool_saved(self):
        """True when the tool in use equals the one saved in the arm profile."""
        saved = (self.profile or {}).get("tool", profiles.TOOL_DEFAULTS)
        return all(abs(self.tool[k] - saved[k]) < 1e-9 for k in profiles.TOOL_DEFAULTS)

    def save_tool(self):
        path = profiles.save_tool(self.robot_name, self.tool)
        self.profile["tool"] = dict(self.tool)
        return path

    def set_joint(self, name, value):
        """A joint edited by the user in Setup (slider, suggestion, All zero): it also changes the start pose of the checks."""
        self.q[name] = float(value)
        if self.profile and name in self.profile["joint_names"]:
            self.start[name] = float(value)
        self._notify("joints")
        self._notify("start")

    def set_q(self, values, start=False):
        """Show a pose (check previews, simulation). start=True also makes it the start pose of the checks."""
        self.q.update({k: float(v) for k, v in values.items()})
        if start:
            self.start.update({k: float(v) for k, v in values.items()})
        self._notify("joints")
        if start:
            self._notify("start")

    def start_pose(self):
        """Joint values (rad, profile order) the checks start from: the pose selected in Setup, not necessarily the saved home."""
        names = self.profile["joint_names"]
        return [float(self.start.get(n, self.profile["home"][i])) for i, n in enumerate(names)]

    def set_reach(self, run):
        self.reach = run
        self._notify("reach")

    def go_home(self):
        if self.profile:
            self.q.update(dict(zip(self.profile["joint_names"], self.profile["home"])))
            self.start = dict(zip(self.profile["joint_names"], self.profile["home"]))
            self._notify("robot")

    def save_home(self):
        names = self.profile["joint_names"]
        self.profile["home"] = [self.q.get(n, 0.0) for n in names]
        self.start = dict(zip(names, self.profile["home"]))
        return profiles.save_home(self.robot_name, self.profile["home"])

    def tip_world(self):
        """Tip link position in the world (= robot base) frame, or None."""
        if self.robot is None:
            return None
        T = self.robot.fk(self.q).get(self.profile["tip_link"])
        return None if T is None else T[:3, 3].copy()

    def limit_margin(self):
        """Smallest distance to a joint limit over the profile joints: (margin rad, joint name) or None."""
        if self.robot is None:
            return None
        best = None
        for n in self.profile["joint_names"]:
            if n not in self.robot.joints:
                continue
            lo, hi = self.robot.limits(n)
            m = min(self.q.get(n, 0.0) - lo, hi - self.q.get(n, 0.0))
            if best is None or m < best[0]:
                best = (m, n)
        return best

    # ---- work surface ----
    def set_table(self, **kw):
        for k, v in kw.items():
            setattr(self.bench, k, float(v))
        self._notify("bench")

    def table_near_edge(self):
        """Smallest world x of the table corners: how close the table comes to the base (at x = 0)."""
        b = self.bench
        T = b.T_world_table()
        xs = [(T @ [sx * b.table_length / 2, sy * b.table_width / 2, 0.0, 1.0])[0] for sx in (-1, 1) for sy in (-1, 1)]
        return min(xs)

    def clearance_ok(self):
        need = (self.profile or {}).get("base_clearance_m", 0.20)
        return self.table_near_edge() >= need, need
