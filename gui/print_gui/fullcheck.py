"""The full (MoveIt) check from the GUI: build the command for print_plan's ik_check launch and turn its report into something the
Checks tab can show. No Qt and no ROS imports here (print_plan.sampler is pure numpy + ruckig).

ik_check solves IK along the sampled reference through MoveIt's /compute_ik with collision avoidance on (the work table and, with
printed_scene, the printed layers as boxes), then writes /tmp/print_ik_report.json (one entry per path) and /tmp/print_ik_joints.npz
(t_<layer>_<path>, q_<layer>_<path>; a NaN row = no collision-free IK at that sample). The samples carry no positions, so the loader
runs the same sampler again to get them. A failed sample is classed with the quick kinematic IK: reachable there = "blocked" (an
obstacle, by MoveIt's collision model, stands in the way); unreachable there too = not reachable. That is a classification, not a
second collision model: a MoveIt failure for another reason (IK branch, timeout) shows up as blocked as well.
"""
import json
import os
import shlex
from dataclasses import fields
from types import SimpleNamespace

import numpy as np

from print_gui import paths  # noqa: F401  (puts print_plan on sys.path)
from print_gui import collision
from print_gui.reach import ReachRun

REPORT = "/tmp/print_ik_report.json"
JOINTS = "/tmp/print_ik_joints.npz"
DONE_MARK = "wrote " + REPORT
NO_MOVEIT = "timed out waiting for /compute_ik"


def failure(line):
    """A message when a launch output line says the check cannot work (the launch itself never exits then), else None."""
    if NO_MOVEIT in line:
        return ("MoveIt is not running: /compute_ik did not appear. Start the simulation first (the launch that brings up move_group "
                "for this arm) and run the check again.")
    if "ik_check_node" in line and "process has died" in line:
        return "the IK check node stopped (see the log below)."
    return None


def command(contract, bench, profile="", max_layers=0, ik_stride=5, printed_scene="below", close_gripper=False, start_layer=0,
            seed_joints=None):
    """The ros2 launch line (a string for bash -c). profile "" = print_plan's own xarm6.yaml."""
    a = ["ros2", "launch", "print_plan", "ik_check.launch.py", "contract:=" + contract, "bench:=" + bench,
         "start_layer:=%d" % start_layer, "max_layers:=%d" % max_layers, "ik_stride:=%d" % ik_stride,
         "printed_scene:=" + printed_scene, "close_gripper:=" + ("true" if close_gripper else "false")]
    if seed_joints is not None and len(seed_joints):
        a.append("seed_joints:=" + ",".join("%.6f" % float(v) for v in seed_joints))
    if profile:
        a.append("profile:=" + profile)
    return " ".join(shlex.quote(x) for x in a)


def _is_melfa_rv4frl(profile):
    return "rv4frl" in str(profile.get("name", "")).lower()


def moveit_commands(profile, with_gripper):
    """The launch lines (one terminal each) for the simulation with MoveIt that the check needs; [] when not known for this arm.

    profile["moveit_launch"] (robots/<arm>/profile.yaml) is one command or a list of commands for the bare arm, and
    profile["moveit_gripper_args"] is added to the first when the arm carries its gripper. Built in: xArm6 (xarm_moveit_config, fake
    hardware, add_gripper:=true) and the MELFA RV-4FRL (melfa_ros2_driver: the control launch with fake hardware, then the MoveIt
    launch). Other arms need the keys.
    """
    launch = profile.get("moveit_launch")
    extra = profile.get("moveit_gripper_args")
    if not launch:
        name = str(profile.get("name", "")).lower()
        if name.startswith("xarm") and len(profile.get("joint_names") or []) == 6:
            launch = "ros2 launch xarm_moveit_config xarm6_moveit_fake.launch.py"
            extra = extra if extra is not None else "add_gripper:=true"
        elif _is_melfa_rv4frl(profile):
            launch = ["ros2 launch melfa_bringup rv4frl_control.launch.py use_fake_hardware:=true",
                      "ros2 launch melfa_rv4frl_moveit_config rv4frl_moveit.launch.py start_rviz:=false"]
    if not launch:
        return []
    cmds = [launch] if isinstance(launch, str) else [str(c) for c in launch]
    if with_gripper and extra:
        cmds[0] += " " + extra
    return cmds


def moveit_command(profile, with_gripper):
    """First launch line (kept for one-terminal arms), or None."""
    c = moveit_commands(profile, with_gripper)
    return c[0] if c else None


def default_print_plan_profile(profile):
    """Path of the print_plan profile yaml shipped for this arm (src/print_plan/config), "" when none (the node uses xarm6.yaml)."""
    from print_gui import paths
    if _is_melfa_rv4frl(profile):
        p = os.path.join(paths.WORKSPACE, "src", "print_plan", "config", "rv4frl.yaml")
        return p if os.path.isfile(p) else ""
    return ""


def remove_old_report():
    for p in (REPORT, JOINTS):
        try:
            os.remove(p)
        except OSError:
            pass


class _Pts:
    """The few contract fields ReachRun reads, for a set of sample positions (part frame, m)."""

    def __init__(self, pos, layer):
        self.position = np.asarray(pos, float).reshape(-1, 3)
        self.layer = np.asarray(layer, int)
        self.meta = {}

    def __len__(self):
        return len(self.layer)


class FullReach:
    """Same fields the Checks tab reads from a ReachRun, built from the MoveIt result (every sample is 'checked')."""

    def __init__(self, chain, T, layers, path_ids, pos_world, q, ok_moveit, ok_reach, jump_thr=0.5):
        self.chain, self.T = chain, np.asarray(T, float)
        n = len(layers)
        self.total = self.k = n
        self.idx = np.arange(n)
        self.stride = -1                                    # never reused by a quick run
        self.contract = SimpleNamespace(layer=np.asarray(layers, int))
        self.pos_world = pos_world
        self.q = q
        self.ok = ok_reach
        self.moveit_ok = ok_moveit
        self.margin = np.full(n, np.nan)
        self.jump = np.zeros(n, bool)
        for i in np.where(ok_reach)[0]:
            self.margin[i] = chain.margin(q[i])
        prev = None
        for i in range(n):
            if not ok_reach[i]:
                continue
            if prev is not None and path_ids[i] == path_ids[prev] and np.max(np.abs(q[i] - q[prev])) > jump_thr:
                self.jump[i] = True
            prev = i

    def summary(self):
        layers = self.contract.layer
        rows = []
        for layer in sorted(set(layers.tolist())):
            s = layers == layer
            mm = self.margin[s & self.ok]
            rows.append((int(layer), int(s.sum()), int((~self.ok[s]).sum()), float(mm.min()) if len(mm) else float("nan"),
                         int(self.jump[s].sum())))
        failed = np.where(~self.ok)[0]
        return dict(points=int(self.total), failed=int((~self.ok).sum()), jumps=int(self.jump.sum()),
                    first_fail=None if len(failed) == 0 else int(failed[0]),
                    first_fail_layer=None if len(failed) == 0 else int(layers[failed[0]]),
                    min_margin=float(np.nanmin(self.margin)) if np.isfinite(self.margin).any() else float("nan"), rows=rows)


class FullColl:
    """Same fields the Checks tab reads from a CollisionRun: blocked samples carry kind BLOCKED."""

    def __init__(self, reach, blocked):
        self.reach = reach
        self.total = self.k = reach.total
        self.kind = np.where(blocked, collision.BLOCKED, 0).astype(np.int8)
        self.where = ["MoveIt: no collision-free IK" if b else "" for b in blocked]
        self.hit = np.where(blocked[:, None], reach.pos_world, np.nan)
        self.table_clr = np.full(self.total, np.nan)
        self.part_clr = np.full(self.total, np.nan)
        self.layers = reach.contract.layer
        self.cloud = np.zeros((0, 3))
        self.cloud_layer = np.zeros(0, int)
        self.rxy = self.rz = 0.0

    @property
    def coll(self):
        return self.kind != collision.NONE


class FullLoader:
    """Reads the report in steps (the sampler takes a moment on a big part): call step(budget_s) until it returns True."""

    def __init__(self, contract_path, chain, T_world_part, ik_stride, report_path=REPORT, joints_path=JOINTS, seed=None):
        from print_plan.sampler import SamplerParams, load_paths
        with open(report_path) as f:
            self.report = json.load(f)
        self.npz = np.load(joints_path)
        with open(contract_path) as f:
            contract = json.load(f)
        self.chain, self.T = chain, np.asarray(T_world_part, float)
        self.stride = max(1, int(ik_stride))
        self.sp = SamplerParams()
        for fld in fields(SamplerParams):
            if fld.name in self.report["sampler"]:
                v = self.report["sampler"][fld.name]
                setattr(self.sp, fld.name, tuple(v) if isinstance(v, list) else v)
        wanted = {(p["layer"], p["path"]) for p in self.report["paths"]}
        self.paths = [p for p in load_paths(contract) if (p["layer"], p["path"]) in wanted]
        self.seed = np.zeros(len(chain.names)) if seed is None else np.asarray(seed, float)
        self.names = list(self.report["joints"])
        if self.names != list(chain.names):
            raise ValueError("the report is for joints %s, the arm profile has %s" % (self.names, chain.names))
        self.k, self.prev_end = 0, None
        self.layer, self.pid, self.pos, self.q = [], [], [], []
        self.phase = "sample"
        self.classify = None
        self.reach = self.coll = None

    @property
    def progress(self):
        return self.k / max(1, len(self.paths))

    def step(self, budget_s=0.03):
        import time
        from print_plan.sampler import sample_path
        t0 = time.perf_counter()
        if self.phase == "sample":
            while self.k < len(self.paths) and time.perf_counter() - t0 < budget_s:
                pa = self.paths[self.k]
                refs, _info = sample_path(pa["P"], pa["Q"], self.sp, prev_end=self.prev_end)
                self.prev_end = refs["pos"][-1]
                n = len(refs["t"])
                idx = np.unique(np.append(np.arange(0, n, self.stride), n - 1))
                q = self.npz["q_%d_%d" % (pa["layer"], pa["path"])]
                if len(q) != len(idx):
                    raise ValueError("layer %d path %d: the report has %d samples, the GUI settings give %d (is the 'every Nth' "
                                     "value the one used for the run?)" % (pa["layer"], pa["path"], len(q), len(idx)))
                self.layer += [pa["layer"]] * len(idx)
                self.pid += [self.k] * len(idx)
                self.pos.append(refs["pos"][idx])
                self.q.append(q)
                self.k += 1
            if self.k < len(self.paths):
                return False
            self.layer = np.asarray(self.layer, int)
            self.pid = np.asarray(self.pid, int)
            self.pos = np.vstack(self.pos) if self.pos else np.zeros((0, 3))
            self.q = np.vstack(self.q) if self.q else np.zeros((0, len(self.names)))
            self.ok_moveit = ~np.isnan(self.q).any(axis=1)
            fail = np.where(~self.ok_moveit)[0]
            self.fail = fail
            self.pos_world = (self.T @ np.c_[self.pos, np.ones(len(self.pos))].T).T[:, :3]
            if len(fail):
                self.classify = ReachRun(self.chain, _Pts(self.pos[fail], self.layer[fail]), self.T, self.seed, stride=1)
            self.phase = "classify"
            return False
        if self.phase == "classify":
            if self.classify is not None and not self.classify.step(max(0.005, budget_s - (time.perf_counter() - t0))):
                return False
            self._finish()
            self.phase = "done"
        return True

    def _finish(self):
        n = len(self.layer)
        ok_reach = self.ok_moveit.copy()
        q = self.q.copy()
        blocked = np.zeros(n, bool)
        if self.classify is not None:
            kin = self.classify
            for j, i in enumerate(self.fail):
                if kin.ok[j]:
                    ok_reach[i], q[i], blocked[i] = True, kin.q[j], True      # reachable without obstacles, but MoveIt found none
        self.reach = FullReach(self.chain, self.T, self.layer, self.pid, self.pos_world, q, self.ok_moveit, ok_reach)
        self.coll = FullColl(self.reach, blocked)
        self.paths_report = self.report["paths"]

    def rows(self):
        """Per layer: (layer, samples, not reachable, nearest joint limit rad, jumps, blocked, peak joint speed ratio)."""
        r, c = self.reach, self.coll
        peak = {}
        for p in self.report["paths"]:
            peak[p["layer"]] = max(peak.get(p["layer"], 0.0), p.get("peak_speed_ratio", 0.0))
        out = []
        for layer, n, unreach, marg, jumps in r.summary()["rows"]:
            s = r.contract.layer == layer
            out.append((layer, n, unreach, marg, jumps, int(c.coll[s].sum()), peak.get(layer, float("nan"))))
        return out

    def totals(self):
        r, c = self.reach, self.coll
        s = r.summary()
        speeds = [p.get("peak_speed_ratio") for p in self.report["paths"] if p.get("peak_speed_ratio") is not None]
        first = None
        bad = np.where(c.coll)[0]
        if len(bad):
            first = dict(i=int(bad[0]), layer=int(r.contract.layer[bad[0]]))
        return dict(samples=s["points"], unreachable=s["failed"], blocked=int(c.coll.sum()), jumps=s["jumps"],
                    min_margin=s["min_margin"], first_blocked=first, first_fail_layer=s["first_fail_layer"],
                    moveit_fails=int((~self.ok_moveit).sum()), peak_speed=max(speeds) if speeds else float("nan"),
                    paths=len(self.report["paths"]))
