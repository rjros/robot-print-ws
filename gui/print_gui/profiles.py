"""Robot profiles: robots/<name>/profile.yaml next to robot.urdf (made by scripts/export_robot.py). No Qt, no ROS."""
import os

import yaml

from print_gui import paths

# Collision model of the arm and tool (metres); see collision.py. Saved in the profile as `tool:` so the plan and the check use one tool.
TOOL_DEFAULTS = dict(link_radius=0.06, body_radius=0.04, nozzle_radius=0.008, nozzle_length=0.05, margin=0.0005)

DEFAULTS = dict(label=None, urdf="robot.urdf", base_link="link_base", tip_link="link_tcp", joint_names=[],
                home=None, moveit_launch=None, moveit_gripper_args=None, gripper_joint=None, gripper_closed=0.0, base_clearance_m=0.20)


def robots_dir():
    return os.path.join(paths.WORKSPACE, "robots")


def list_profiles():
    out = []
    root = robots_dir()
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            p = os.path.join(root, name, "profile.yaml")
            if os.path.isfile(p):
                out.append((name, load_profile(name).get("label") or name))
    return out


def load_profile(name):
    d = os.path.join(robots_dir(), name)
    with open(os.path.join(d, "profile.yaml")) as f:
        prof = yaml.safe_load(f) or {}
    out = dict(DEFAULTS)
    out.update(prof)
    out["name"] = name
    out["dir"] = d
    out["urdf_path"] = os.path.join(d, out["urdf"])
    if out["home"] is None:
        out["home"] = [0.0] * len(out["joint_names"])
    if out["label"] is None:
        out["label"] = name
    out["tool"] = dict(TOOL_DEFAULTS, **{k: float(v) for k, v in (prof.get("tool") or {}).items() if k in TOOL_DEFAULTS})
    return out


def save_home(name, home):
    p = os.path.join(robots_dir(), name, "profile.yaml")
    with open(p) as f:
        prof = yaml.safe_load(f) or {}
    prof["home"] = [float(v) for v in home]
    with open(p, "w") as f:
        yaml.safe_dump(prof, f, sort_keys=False)
    return p


def save_tool(name, tool):
    p = os.path.join(robots_dir(), name, "profile.yaml")
    with open(p) as f:
        prof = yaml.safe_load(f) or {}
    prof["tool"] = {k: float(tool[k]) for k in TOOL_DEFAULTS}
    with open(p, "w") as f:
        yaml.safe_dump(prof, f, sort_keys=False)
    return p
