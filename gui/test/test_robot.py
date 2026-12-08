import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from print_gui.robot import RobotModel  # noqa: E402

URDF = """<robot name="r">
<material name="blue"><color rgba="0 0 1 1"/></material>
<link name="base"><visual><geometry><box size="0.1 0.1 0.1"/></geometry><material name="blue"/></visual></link>
<link name="l1"/><link name="l2"/><link name="tool"/><link name="finger"/>
<joint name="j1" type="revolute"><parent link="base"/><child link="l1"/><origin xyz="0 0 0.2" rpy="0 0 0"/>
  <axis xyz="0 0 1"/><limit lower="-3" upper="3" velocity="1" effort="1"/></joint>
<joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0.3 0 0" rpy="0 0 0"/>
  <axis xyz="0 1 0"/><limit lower="-2" upper="2" velocity="1" effort="1"/></joint>
<joint name="fix" type="fixed"><parent link="l2"/><child link="tool"/><origin xyz="0.1 0 0"/></joint>
<joint name="grip" type="prismatic"><parent link="l2"/><child link="finger"/><origin xyz="0 0 0"/>
  <axis xyz="1 0 0"/><limit lower="0" upper="0.1" effort="1" velocity="1"/></joint>
<joint name="grip2" type="revolute"><parent link="l2"/><child link="finger"/><origin xyz="0 0 0"/>
  <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/><mimic joint="j1" multiplier="2" offset="0.1"/></joint>
</robot>"""


@pytest.fixture
def model(tmp_path):
    p = tmp_path / "r.urdf"
    p.write_text(URDF)
    return RobotModel(str(p))


def test_actuated_joints_exclude_mimic_and_fixed(model):
    assert model.actuated == ["j1", "j2", "grip"]
    assert model.limits("j2") == (-2.0, 2.0)


def test_fk_zero_and_rotated(model):
    T = model.fk({})["tool"]
    assert T[:3, 3] == pytest.approx([0.4, 0.0, 0.2])
    T = model.fk({"j1": math.pi / 2})["tool"]
    assert T[:3, 3] == pytest.approx([0.0, 0.4, 0.2], abs=1e-9)


def test_pitch_joint_lifts_the_tool(model):
    T = model.fk({"j2": -math.pi / 2})["tool"]          # rotation about +y by -90 deg turns +x into +z
    assert T[:3, 3] == pytest.approx([0.3, 0.0, 0.2 + 0.1], abs=1e-9)


def test_visual_has_colour_from_named_material(model):
    assert model.visuals[0].kind == "box" and model.visuals[0].rgba == [0, 0, 1, 1]


def test_unrewritten_package_uri(tmp_path):
    import os
    from print_gui.robot import RobotModel
    d = tmp_path / "r"
    (d / "meshes" / "pkg" / "meshes" / "v").mkdir(parents=True)
    (d / "meshes" / "pkg" / "meshes" / "v" / "a.stl").write_text("x")
    (d / "robot.urdf").write_text(
        '<robot name="r"><link name="b"><visual><geometry><mesh filename="package://pkg/meshes/v/a.stl"/></geometry></visual></link></robot>')
    m = RobotModel(str(d / "robot.urdf"))
    v = m.visuals[0]
    assert m.mesh_path(v).endswith(os.path.join("meshes", "pkg", "meshes", "v", "a.stl"))
    (d / "meshes" / "pkg" / "meshes" / "v" / "a.stl").rename(d / "other.stl")
    v.mesh = "package:/pkg/meshes/v/other.stl"
    assert m.mesh_path(v).endswith("other.stl")


def test_shade_fixes_flipped_faces():
    import numpy as np
    import pyvista as pv
    from print_gui import scene
    s = pv.Sphere(radius=0.1).triangulate()
    faces = s.faces.reshape(-1, 4).copy()
    faces[::7, 1:] = faces[::7, :0:-1]          # flip every 7th triangle
    bad = pv.PolyData(s.points, faces.ravel())
    m = scene.shade(bad)
    assert m.n_cells == bad.n_cells and "Normals" in m.point_data
    c = m.cell_centers().points
    n = m.compute_normals(cell_normals=True, point_normals=False, consistent_normals=False)["Normals"]
    assert np.mean(np.einsum("ij,ij->i", n, c - m.center) > 0) in (0.0, 1.0) or \
        max(np.mean(np.einsum("ij,ij->i", n, c - m.center) > 0), 1 - np.mean(np.einsum("ij,ij->i", n, c - m.center) > 0)) > 0.98
