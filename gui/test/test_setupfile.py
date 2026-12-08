import os

import numpy as np
import pytest

from print_gui import profiles, setupfile
from print_gui.state import AppState


def _arm():
    names = [n for n, _ in profiles.list_profiles()]
    if not names:
        pytest.skip("no robot profile in robots/")
    return names[0]


def test_roundtrip(tmp_path):
    st = AppState()
    st.set_robot(_arm())
    st.set_tool(nozzle_length=0.07)
    st.set_q({st.profile["joint_names"][0]: 0.3})
    st.set_placement(x=0.02, y=-0.01, yaw_deg=15.0, z=0.003)
    st.bench.table_length = 0.6
    d = setupfile.snapshot(st, 3.0, 6.0, 2.5)
    assert d["slicer"]["point_spacing_mm"] == 2.5
    path = setupfile.save(str(tmp_path / "s.yaml"), d)
    st2 = AppState()
    warns = setupfile.apply_robot_and_table(st2, setupfile.load(path), lambda n: True)
    assert warns == []
    assert st2.robot_name == st.robot_name
    assert abs(st2.tool["nozzle_length"] - 0.07) < 1e-12
    assert abs(st2.q[st.profile["joint_names"][0]] - 0.3) < 1e-12
    assert st2.bench.part_yaw_deg == 15.0 and st2.bench.table_length == 0.6 and st2.bench.part_z == 0.003


def test_missing_arm_is_a_warning(tmp_path):
    st = AppState()
    d = setupfile.snapshot(st)
    d["robot"] = "nope"
    d["joints"] = {"j1": 0.1}
    warns = setupfile.apply_robot_and_table(st, d, lambda n: False)
    assert warns and "nope" in warns[0] and st.robot_name is None


def test_paths_relative_inside_workspace(tmp_path):
    st = AppState()
    inside = os.path.join(setupfile.paths.WORKSPACE, "data", "shapes", "x.stl")
    st.stl_path = inside
    d = setupfile.snapshot(st)
    assert d["part"]["stl"] == os.path.join("data", "shapes", "x.stl")
    assert setupfile.part_paths(d)[0] == inside
    st.stl_path = "/somewhere/else/y.stl"
    assert setupfile.snapshot(st)["part"]["stl"] == "/somewhere/else/y.stl"


def test_load_rejects_other_yaml(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("foo: 1\n")
    with pytest.raises(ValueError):
        setupfile.load(str(p))
