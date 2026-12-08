"""Bring a robot into robots/<name>/ (robot.urdf, meshes/, profile.yaml). No Qt. ROS modules are imported only when used.

Three sources:
  xarm  - build the URDF from the xarm_description xacro (no simulation, no rviz, no second terminal)
  node  - read robot_description from a running node (default /robot_state_publisher)
  file  - a .urdf or .xacro file you point at (also the way in for other arms, e.g. MELFA)

Run as a script (also what the GUI does, in a subprocess so its own ROS context stays untouched):
    python -m print_gui.robotimport --source xarm --dof 6 --gripper --name xarm6_gripper
    python -m print_gui.robotimport --source node --name xarm6_sim
    python -m print_gui.robotimport --source file --file my_arm.urdf.xacro --arg dof=6 --name my_arm
"""
import argparse
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

import yaml

from print_gui import paths

XARM_XACRO = ("xarm_description", "urdf/xarm_device.urdf.xacro")
XARM_DOFS = (5, 6, 7)
TIP_CANDIDATES = ("link_tcp", "link_eef", "tool0", "flange", "tcp", "ee_link", "link_ee")
ACTUATED = ("revolute", "continuous", "prismatic")


# ---------------------------------------------------------------- sources
def package_share(pkg):
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory(pkg)


def xarm_name(dof, gripper):
    return "xarm%d%s" % (dof, "_gripper" if gripper else "")


def xarm_mappings(dof, gripper, extra=None):
    m = dict(robot_type="xarm", dof=str(int(dof)), add_gripper="true" if gripper else "false")
    m.update(extra or {})
    return m


def urdf_from_xacro(path, mappings=None):
    try:
        import xacro
    except ImportError as e:
        raise RuntimeError("the xacro module is not available: start from the ROS environment (env_xarm) with the venv "
                           "made with --system-site-packages (%s)" % e)
    doc = xacro.process_file(path, mappings=dict(mappings or {}))
    return doc.toxml()


def urdf_from_xarm(dof, gripper, extra=None, share=package_share):
    pkg, rel = XARM_XACRO
    path = os.path.join(share(pkg), rel)
    if not os.path.isfile(path):
        raise RuntimeError("%s not found: is xarm_ros2 built and sourced (env_xarm)?" % path)
    return urdf_from_xacro(path, xarm_mappings(dof, gripper, extra))


def urdf_from_file(path, mappings=None):
    with open(path) as f:
        head = f.read()
    if path.endswith(".xacro") or "xmlns:xacro" in head:
        return urdf_from_xacro(path, mappings)
    return head


def urdf_from_node(node_name="/robot_state_publisher", timeout=10.0):
    import rclpy
    from rcl_interfaces.msg import ParameterType
    from rcl_interfaces.srv import GetParameters
    rclpy.init()
    node = rclpy.create_node("export_robot")
    try:
        cli = node.create_client(GetParameters, node_name + "/get_parameters")
        if not cli.wait_for_service(timeout_sec=timeout):
            raise RuntimeError("no %s/get_parameters: is the simulation running?" % node_name)
        req = GetParameters.Request()
        req.names = ["robot_description"]
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout)
        v = fut.result().values[0]
        if v.type != ParameterType.PARAMETER_STRING or not v.string_value:
            raise RuntimeError("%s has no robot_description" % node_name)
        return v.string_value
    finally:
        node.destroy_node()
        rclpy.shutdown()


# ---------------------------------------------------------------- meshes
def _source_of(value, share):
    """Absolute path a mesh filename points at, or None if it is already relative / unresolvable."""
    if value.startswith("package://"):
        pkg, _, rel = value[len("package://"):].partition("/")
        try:
            return os.path.join(share(pkg), rel), os.path.join("meshes", pkg, rel)
        except Exception:  # noqa: BLE001
            return "", None
    path = value[len("file://"):] if value.startswith("file://") else value if value.startswith("/") else None
    if path is None:
        return None
    m = re.search(r"/share/([^/]+)/(.+)$", path)
    return path, (os.path.join("meshes", m.group(1), m.group(2)) if m else None)


def localise(urdf, out_dir, share=package_share):
    """Copy every mesh (package://, file:// or absolute) under out_dir/meshes and rewrite the URDF to relative paths.
    Returns (urdf text, copied list, missing list)."""
    copied, missing, by_src = [], [], {}

    def repl(m):
        value = m.group(2)
        found = _source_of(value, share)
        if found is None:
            return m.group(0)
        src, dst = found
        if not src or not os.path.isfile(src):
            missing.append(value)
            return m.group(0)
        if src not in by_src:
            if dst is None or dst in copied:
                dst = os.path.join("meshes", "_abs", "%d_%s" % (len(by_src), os.path.basename(src)))
            os.makedirs(os.path.dirname(os.path.join(out_dir, dst)), exist_ok=True)
            shutil.copy2(src, os.path.join(out_dir, dst))
            by_src[src] = dst
            copied.append(dst)
        return m.group(1) + by_src[src] + m.group(3)

    text = re.sub(r"""(filename\s*=\s*["'])([^"']+)(["'])""", repl, urdf)
    return text, copied, missing


# ---------------------------------------------------------------- profile
def _parse(urdf):
    root = ET.fromstring(urdf)
    links = {el.get("name") for el in root.findall("link")}
    joints = {}
    for el in root.findall("joint"):
        joints[el.get("name")] = dict(type=el.get("type"), parent=el.find("parent").get("link"),
                                      child=el.find("child").get("link"), mimic=el.find("mimic") is not None)
    return links, joints


def _chain(joints, base, tip):
    by_child = {j["child"]: n for n, j in joints.items()}
    out, link = [], tip
    while link != base:
        n = by_child.get(link)
        if n is None:
            return None
        out.append(n)
        link = joints[n]["parent"]
    return out[::-1]


def guess_profile(urdf, name, label=None):
    """Work out base link, tip link, arm joints and gripper joint from the URDF alone."""
    links, joints = _parse(urdf)
    children = {j["child"] for j in joints.values()}
    roots = [lk for lk in links if lk not in children]
    if "link_base" in links:
        base = "link_base"
    else:
        under_world = [j["child"] for j in joints.values() if j["parent"] in roots and j["type"] == "fixed"]
        base = (under_world or roots or sorted(links))[0]
    tip = next((t for t in TIP_CANDIDATES if t in links and _chain(joints, base, t) is not None), None)
    if tip is None:  # prefixed names such as MELFA's rv4frl_default_tcp
        tip = next((t for t in sorted(links) if t.endswith("_tcp") and _chain(joints, base, t) is not None), None)
    if tip is None:  # the link reached through the most actuated joints
        best = (-1, None)
        for lk in links:
            ch = _chain(joints, base, lk)
            if ch is not None:
                n = sum(1 for j in ch if joints[j]["type"] in ACTUATED)
                if n > best[0]:
                    best = (n, lk)
        tip = best[1] or base
    arm = [j for j in (_chain(joints, base, tip) or []) if joints[j]["type"] in ACTUATED and not joints[j]["mimic"]]
    rest = [n for n, j in joints.items() if j["type"] in ACTUATED and not j["mimic"] and n not in arm]
    grip = "drive_joint" if "drive_joint" in rest else (rest[0] if rest else None)
    return dict(name=name, label=label or name, urdf="robot.urdf", base_link=base, tip_link=tip, joint_names=arm,
                home=[0.0] * len(arm), gripper_joint=grip, gripper_closed=0.85 if grip == "drive_joint" else 0.0,
                base_clearance_m=0.20)


def import_robot(name, urdf, out_root=None, label=None, reset_profile=False, share=package_share):
    """Write robots/<name>/robot.urdf + meshes; write profile.yaml if missing (or reset_profile). Returns a summary."""
    out_dir = os.path.abspath(os.path.join(out_root or os.path.join(paths.WORKSPACE, "robots"), name))
    os.makedirs(out_dir, exist_ok=True)
    text, copied, missing = localise(urdf, out_dir, share)
    with open(os.path.join(out_dir, "robot.urdf"), "w") as f:
        f.write(text)
    prof_path = os.path.join(out_dir, "profile.yaml")
    wrote = reset_profile or not os.path.exists(prof_path)
    prof = guess_profile(text, name, label)
    if wrote:
        with open(prof_path, "w") as f:
            yaml.safe_dump(prof, f, sort_keys=False)
    return dict(name=name, dir=out_dir, meshes=len(copied), missing=missing, profile_written=wrote,
                tip_link=prof["tip_link"], joints=prof["joint_names"], gripper_joint=prof["gripper_joint"],
                formats=sorted({os.path.splitext(c)[1].lower() for c in copied}))


# ---------------------------------------------------------------- command line
def stem(path):
    """my_arm.urdf.xacro -> my_arm"""
    return re.sub(r"\.(urdf|xacro)$", "", re.sub(r"\.(urdf|xacro)$", "", os.path.basename(path)))


def _kv(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition(":=") if ":=" in it else it.partition("=")
        out[k.strip()] = v.strip()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("node", "xarm", "file"), default="node")
    ap.add_argument("--name", help="folder name under robots/ (default: derived from the source)")
    ap.add_argument("--label")
    ap.add_argument("--out", default=None, help="robots folder (default: <workspace>/robots)")
    ap.add_argument("--node", default="/robot_state_publisher")
    ap.add_argument("--dof", type=int, default=6, choices=XARM_DOFS)
    ap.add_argument("--gripper", action="store_true")
    ap.add_argument("--file")
    ap.add_argument("--arg", action="append", help="xacro argument key=value (repeatable)")
    ap.add_argument("--reset-profile", action="store_true", help="rewrite profile.yaml (loses the saved home pose)")
    ap.add_argument("--json", action="store_true", help="print a final 'RESULT {json}' line for the GUI")
    a = ap.parse_args(argv)
    try:
        extra = _kv(a.arg)
        if a.source == "xarm":
            urdf = urdf_from_xarm(a.dof, a.gripper, extra)
            name = a.name or xarm_name(a.dof, a.gripper)
        elif a.source == "file":
            if not a.file:
                sys.exit("--file is required for --source file")
            urdf = urdf_from_file(a.file, extra)
            name = a.name or stem(a.file)
        else:
            urdf = urdf_from_node(a.node)
            name = a.name or "robot_sim"
        res = import_robot(name, urdf, a.out, a.label, a.reset_profile)
    except Exception as e:  # noqa: BLE001
        print("ERROR: %s" % e)
        return 1
    print("wrote %s/robot.urdf, %d mesh files copied" % (res["dir"], res["meshes"]))
    if res["missing"]:
        print("WARNING: %d mesh references not found (shown without geometry): %s" % (len(res["missing"]), res["missing"][:5]))
    print("mesh formats: %s (the GUI reads .stl/.obj/.ply, and .dae when trimesh and pycollada are installed)" % res["formats"])
    print(("wrote profile.yaml" if res["profile_written"] else "kept the existing profile.yaml (use --reset-profile to rewrite)") +
          ": tip %s, joints %s, gripper joint %s" % (res["tip_link"], res["joints"], res["gripper_joint"]))
    if a.json:
        print("RESULT " + json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
