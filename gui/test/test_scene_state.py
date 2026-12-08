import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from print_gui import backend, paths  # noqa: E402
from print_gui.state import AppState  # noqa: E402

CUBE = os.path.join(paths.CONTRACTS, "cube_100.json")


def test_fit_follows_placement():
    s = AppState()
    s.set_contract(CUBE)
    s.set_placement(x=0.0, y=0.0, yaw_deg=0.0)
    assert s.fit()["fits"]
    s.set_placement(x=0.25)
    f = s.fit()
    assert not f["fits"] and f["overflow_mm"][0] == pytest.approx(70.0, abs=1.0)


def test_world_transform_matches_bench_default():
    s = AppState()
    s.set_contract(CUBE)
    s.set_placement(x=0.0, y=0.0, yaw_deg=0.0)
    T = s.world_transform()
    assert T[:3, 3] == pytest.approx([s.bench.table_x - 0.05, -0.05, s.bench.top_z], abs=1e-6)


def test_observers_are_called():
    s = AppState()
    seen = []
    s.subscribe(seen.append)
    s.set_placement(x=0.1)
    assert seen == ["placement"]


def test_bench_yaml_roundtrip(tmp_path):
    from print_viz.bench import Bench
    s = AppState()
    s.set_placement(x=0.05, y=-0.02, yaw_deg=30)
    p = backend.save_bench(s.bench, str(tmp_path / "b.yaml"))
    b = Bench.from_file(p)
    assert (b.part_x, b.part_y, b.part_yaw_deg) == (0.05, -0.02, 30.0)


def test_slice_command_uses_slicer_python():
    c = backend.slice_command("a.stl", "a.json", 3, 6)
    assert c[-2:] == ["--spacing", "5"]
    assert backend.slice_command("a.stl", "a.json", 3, 6, spacing_mm=2.5)[-2:] == ["--spacing", "2.5"]
    assert c[0] == paths.SLICER_PY and "--layer-height" in c and c[c.index("--layer-height") + 1] == "3"


def test_bed_and_floor_meshes():
    from print_gui import scene
    from print_viz.bench import Bench
    b = Bench()
    plate, minor, major = scene.bed_meshes(b)
    hx, hy = b.print_area()
    assert plate.n_points == 4
    assert minor.n_cells > major.n_cells > 0
    # grid lines run through the table centre: a 460 x 360 mm bed has 47 + 37 lines at 10 mm, 9 + 7 at 50 mm
    assert minor.n_cells == 47 + 37 and major.n_cells == 9 + 7
    fl, fg = scene.floor_meshes(b)
    assert fl.n_points == 4 and fg.n_cells > 0


def test_tool_is_part_of_the_arm_and_clears_the_collision_result():
    from print_gui import profiles
    s = AppState()
    s.set_robot("demo_arm")
    assert s.tool == profiles.load_profile("demo_arm")["tool"] and s.tool_saved()
    s.collision = object()
    s.set_tool(nozzle_length=0.08)
    assert s.collision is None and s.tool["nozzle_length"] == 0.08 and not s.tool_saved()
    s.set_robot("demo_arm")                              # switching arms loads the saved tool again
    assert s.tool_saved()


def test_start_pose_follows_selection():
    import pytest
    from print_gui import profiles
    from print_gui.state import AppState
    names = [n for n, _ in profiles.list_profiles()]
    if not names:
        pytest.skip("no robot profile")
    st = AppState()
    st.set_robot(names[0])
    j = st.profile["joint_names"][0]
    saved = st.start_pose()
    st.set_joint(j, 0.4)                       # picked in Setup but not saved
    assert abs(st.start_pose()[0] - 0.4) < 1e-12 and abs(st.profile["home"][0] - saved[0]) < 1e-12
    st.set_q({j: -0.2})                        # a check preview moves the arm, not the start
    assert abs(st.start_pose()[0] - 0.4) < 1e-12
    st.st = st.reach = object()
    st.set_joint(j, 0.5)
    assert st.reach is None                    # results of the old start pose are dropped
    st.go_home()
    assert abs(st.start_pose()[0] - saved[0]) < 1e-12


def test_clear_part():
    import numpy as np
    from print_gui.state import AppState
    st = AppState()
    st.set_stl("/x/a.stl", (np.zeros(3), np.ones(3) * 0.1))
    seen = []
    st.subscribe(seen.append)
    st.clear_part()
    assert st.stl_path is None and st.contract is None and st.bbox is None and st.fit() is None and seen == ["part"]


def test_launch_command_picks_the_arm_launch():
    from print_gui import simscene
    melfa = simscene.launch_command("/tmp/scn", {"name": "rv4frl", "joint_names": list("abcdef")}, slide=True, servo=True)
    assert melfa.startswith("ros2 launch print_sim rv4frl_sim.launch.py mode:=gazebo scene:=/tmp/scn")
    assert "slide_profile:=off" in melfa and "servo:=true" in melfa and "dof:=" not in melfa
    assert simscene.launch_command("/tmp/scn", {"name": "rv4frl", "joint_names": list("abcdef")}) == \
        "ros2 launch print_sim rv4frl_sim.launch.py mode:=gazebo scene:=/tmp/scn"
    xarm = simscene.launch_command("/tmp/scn", {"name": "xarm6", "joint_names": list("abcdef")})
    assert xarm.startswith("ros2 launch print_sim sim.launch.py scene:=/tmp/scn dof:=6")
