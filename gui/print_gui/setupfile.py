"""Save and load the whole print setup (arm, pose, tool, table and placement, part and slicer settings) as one YAML file.

Files live in data/setups/ by default. Paths inside the workspace are stored relative to it, so a setup moves with the folder.
No Qt, no ROS: apply() only talks to AppState and returns what the window must also set (part and slicer fields).
"""
import dataclasses
import os

import yaml

from print_gui import paths
from print_viz.bench import Bench, PARAMS

VERSION = 1
SETUPS = os.path.join(paths.WORKSPACE, "data", "setups")


def _rel(path):
    if not path:
        return None
    p = os.path.abspath(path)
    ws = os.path.abspath(paths.WORKSPACE)
    return os.path.relpath(p, ws) if p == ws or p.startswith(ws + os.sep) else p


def _abs(path):
    if not path:
        return None
    return path if os.path.isabs(path) else os.path.join(paths.WORKSPACE, path)


def snapshot(state, layer_h=None, bead_w=None, spacing=None):
    """Plain dict of the current setup."""
    d = {"version": VERSION,
         "robot": None, "joints": {}, "tool": {},
         "bench": {k: v for k, v in dataclasses.asdict(state.bench).items() if k in PARAMS},
         "part": {"stl": _rel(state.stl_path), "contract": _rel(state.contract_path)},
         "slicer": {}}
    if state.robot_name:
        d["robot"] = state.robot_name
        names = state.profile["joint_names"]
        d["joints"] = {n: float(state.q.get(n, 0.0)) for n in names}
        d["tool"] = {k: float(v) for k, v in state.tool.items()}
    if layer_h is not None:
        d["slicer"]["layer_height_mm"] = float(layer_h)
    if bead_w is not None:
        d["slicer"]["bead_width_mm"] = float(bead_w)
    if spacing is not None:
        d["slicer"]["point_spacing_mm"] = float(spacing)
    return d


def save(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("# print setup: arm, tool, table, placement and part (saved by the GUI)\n")
        yaml.safe_dump(data, f, sort_keys=False)
    return path


def load(path):
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or "bench" not in data:
        raise ValueError("%s is not a print setup file" % path)
    unknown = sorted(set(data["bench"]) - set(PARAMS))
    if unknown:
        raise ValueError("%s: unknown bench keys %s" % (path, unknown))
    return data


def apply_robot_and_table(state, data, profile_exists):
    """Set arm, tool, pose and table/placement on the state. Returns a list of warnings. The part is left to the window."""
    warns = []
    name = data.get("robot")
    if name:
        if not profile_exists(name):
            warns.append("arm '%s' is not in robots/ (kept the current arm)" % name)
        else:
            state.set_robot(name)
            if data.get("tool"):
                state.set_tool(**data["tool"])
            joints = {k: v for k, v in (data.get("joints") or {}).items() if k in state.profile["joint_names"]}
            if joints:
                state.set_q(joints, start=True)
    b = {}
    for k, default in PARAMS.items():
        v = data["bench"].get(k, default)
        b[k] = bool(v) if isinstance(default, bool) else float(v)
    state.bench = Bench(**b)
    state._notify("bench")
    return warns


def part_paths(data):
    """(stl, contract) absolute paths from a setup dict, or None for each that is not set."""
    p = data.get("part") or {}
    return _abs(p.get("stl")), _abs(p.get("contract"))
