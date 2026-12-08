import json
import os
import subprocess
import sys

import pytest
import yaml

from print_gui import robotimport as ri
from print_gui.robot import RobotModel

ARM = """<robot name="a">
<link name="world"/><link name="link_base"><visual><geometry><mesh filename="{m0}"/></geometry></visual></link>
{links}
<joint name="world_joint" type="fixed"><parent link="world"/><child link="link_base"/></joint>
{joints}
</robot>"""


def arm_urdf(m0, m1, gripper):
    links = ['<link name="link1"><visual><geometry><mesh filename="%s"/></geometry></visual></link>' % m1,
             '<link name="link_eef"/>']
    joints = ['<joint name="joint1" type="revolute"><parent link="link_base"/><child link="link1"/><axis xyz="0 0 1"/>'
              '<limit lower="-3" upper="3"/></joint>',
              '<joint name="joint_eef" type="fixed"><parent link="link1"/><child link="link_eef"/></joint>']
    if gripper:
        links += ['<link name="link_tcp"/>', '<link name="left_finger"/>', '<link name="right_finger"/>']
        joints += ['<joint name="tcp_joint" type="fixed"><parent link="link_eef"/><child link="link_tcp"/></joint>',
                   '<joint name="drive_joint" type="revolute"><parent link="link_eef"/><child link="left_finger"/>'
                   '<limit lower="0" upper="0.85"/></joint>',
                   '<joint name="right_joint" type="revolute"><parent link="link_eef"/><child link="right_finger"/>'
                   '<limit lower="0" upper="0.85"/><mimic joint="drive_joint"/></joint>']
    return ARM.format(m0=m0, links="\n".join(links), joints="\n".join(joints))


@pytest.fixture
def share(tmp_path):
    pk = tmp_path / "install" / "share" / "xarm_description" / "meshes"
    pk.mkdir(parents=True)
    (pk / "base.stl").write_text("solid x\nendsolid x\n")
    (pk / "l1.stl").write_text("solid y\nendsolid y\n")
    return tmp_path / "install" / "share", lambda pkg: str(tmp_path / "install" / "share" / pkg)


def test_localise_package_file_and_absolute(tmp_path, share):
    root, resolver = share
    absmesh = str(root / "xarm_description" / "meshes" / "l1.stl")
    odd = tmp_path / "elsewhere"
    odd.mkdir()
    (odd / "tool.stl").write_text("solid z\nendsolid z\n")
    urdf = arm_urdf("package://xarm_description/meshes/base.stl", "file://" + absmesh, False)
    urdf = urdf.replace('<link name="link_eef"/>',
                        '<link name="link_eef"><visual><geometry><mesh filename="%s"/></geometry></visual></link>' % (odd / "tool.stl"))
    out = tmp_path / "out"
    text, copied, missing = ri.localise(urdf, str(out), resolver)
    assert not missing and len(copied) == 3
    assert "package://" not in text and "file://" not in text and str(odd) not in text
    for c in copied:
        assert (out / c).is_file()
    assert "meshes/xarm_description/meshes/l1.stl" in text
    assert any("_abs" in c for c in copied)


def test_localise_reports_missing_and_keeps_relative(tmp_path, share):
    _, resolver = share
    urdf = arm_urdf("package://nope/meshes/x.stl", "meshes/already/relative.stl", False)
    text, copied, missing = ri.localise(urdf, str(tmp_path / "o"), resolver)
    assert copied == [] and missing == ["package://nope/meshes/x.stl"]
    assert "meshes/already/relative.stl" in text


def test_guess_profile_bare_and_gripper():
    bare = ri.guess_profile(arm_urdf("a", "b", False), "bare")
    assert bare["base_link"] == "link_base" and bare["tip_link"] == "link_eef"
    assert bare["joint_names"] == ["joint1"] and bare["gripper_joint"] is None
    g = ri.guess_profile(arm_urdf("a", "b", True), "grip")
    assert g["tip_link"] == "link_tcp" and g["joint_names"] == ["joint1"]
    assert g["gripper_joint"] == "drive_joint" and g["gripper_closed"] == 0.85


def test_import_robot_keeps_saved_home(tmp_path, share):
    _, resolver = share
    urdf = arm_urdf("package://xarm_description/meshes/base.stl", "package://xarm_description/meshes/l1.stl", False)
    res = ri.import_robot("t", urdf, str(tmp_path / "robots"), share=resolver)
    assert res["meshes"] == 2 and res["profile_written"]
    p = tmp_path / "robots" / "t" / "profile.yaml"
    prof = yaml.safe_load(p.read_text())
    prof["home"] = [0.5]
    p.write_text(yaml.safe_dump(prof))
    res = ri.import_robot("t", urdf, str(tmp_path / "robots"), share=resolver)
    assert not res["profile_written"] and yaml.safe_load(p.read_text())["home"] == [0.5]
    assert ri.import_robot("t", urdf, str(tmp_path / "robots"), reset_profile=True, share=resolver)["profile_written"]
    assert yaml.safe_load(p.read_text())["home"] == [0.0]
    RobotModel(str(tmp_path / "robots" / "t" / "robot.urdf"))  # the rewritten URDF still loads


def test_xacro_file_with_arguments(tmp_path):
    pytest.importorskip("xacro")
    x = tmp_path / "arm.urdf.xacro"
    x.write_text('<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="a"><xacro:arg name="dof" default="false"/>'
                 '<link name="link_base"/><link name="link1"/>'
                 '<joint name="joint1" type="revolute"><parent link="link_base"/><child link="link1"/>'
                 '<limit lower="-1" upper="1"/></joint>'
                 '<xacro:if value="$(arg dof)"><link name="seven"/></xacro:if></robot>')
    assert "seven" not in ri.urdf_from_file(str(x))
    assert "seven" in ri.urdf_from_file(str(x), {"dof": "true"})
    assert ri.stem(str(x)) == "arm"
    out = tmp_path / "robots"
    r = subprocess.run([sys.executable, "-m", "print_gui.robotimport", "--source", "file", "--file", str(x), "--arg", "dof=true",
                        "--out", str(out), "--json"], capture_output=True, text=True,
                       cwd=os.path.join(os.path.dirname(__file__), ".."))
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.loads([l for l in r.stdout.splitlines() if l.startswith("RESULT ")][0][7:])
    assert res["name"] == "arm" and res["joints"] == ["joint1"]


def test_xarm_source_explains_missing_package():
    def nope(pkg):
        raise KeyError(pkg)
    with pytest.raises(Exception):
        ri.urdf_from_xarm(6, True, share=nope)
    assert ri.xarm_name(6, True) == "xarm6_gripper" and ri.xarm_mappings(7, False)["dof"] == "7"
