import numpy as np
import pytest

from print_viz.bench import Bench, describe

LO, HI = np.array([0.0, 0.0, 0.003]), np.array([0.1, 0.1, 0.099])      # the cube contract


def test_default_reproduces_the_original_placement():
    # part origin at (0.45, -0.05, 0.10) in the world, no rotation: the setup used before the table existed
    T = Bench().T_world_part(LO, HI)
    assert T[:3, 3] == pytest.approx([0.45, -0.05, 0.10])
    assert T[:3, :3] == pytest.approx(np.eye(3))


def test_part_bbox_centre_lands_on_part_x_y_and_rotates_about_it():
    b = Bench(part_x=0.05, part_y=-0.03, part_yaw_deg=90.0)
    T = b.T_world_part(LO, HI) 
    centre_world = T @ np.array([0.05, 0.05, 0.0, 1.0])
    assert centre_world[:3] == pytest.approx([0.50 + 0.05, 0.0 - 0.03, 0.10])
    # a +x step in the part frame points along +y of the table after a 90 degree turn
    step = (T @ np.array([1.0, 0.0, 0.0, 0.0]))[:3]
    assert step == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)


def test_table_yaw_moves_the_part_with_the_table():
    b = Bench(table_yaw_deg=90.0)
    T = b.T_world_part(LO, HI)
    assert (T @ np.array([0.05, 0.05, 0.0, 1.0]))[:3] == pytest.approx([0.50, 0.0, 0.10])


def test_fit_and_overflow():
    f = Bench().fit(LO, HI)
    assert f["fits"] and f["overflow_mm"][0] == pytest.approx(-(250 - 20 - 50))      # 180 mm spare in x
    big = Bench(part_x=0.2).fit(LO, HI)                                              # 0.25 + 0.05... beyond 0.23
    assert not big["fits"] and big["overflow_mm"][0] == pytest.approx(20.0)
    assert "DOES NOT FIT" in describe(Bench(part_x=0.2), big)


def test_rotated_footprint_is_conservative():
    f = Bench(part_yaw_deg=45.0).fit(LO, HI)
    assert f["footprint_mm"][0] == pytest.approx(100 * np.sqrt(2), rel=1e-6)


def test_height_limit():
    assert not Bench(max_part_height=0.05).fit(LO, HI)["fits"]
    assert Bench(max_part_height=0.2).fit(LO, HI)["fits"]


def test_box_pose_centre_is_below_the_top():
    c, q = Bench().box_pose_world()
    assert c == pytest.approx([0.50, 0.0, 0.05]) and q[3] == pytest.approx(1.0)


def test_yaml_file_loads_and_overrides(tmp_path):
    import os
    here = os.path.join(os.path.dirname(__file__), "..", "config", "bench.yaml")
    b = Bench.from_file(here)
    assert (b.table_length, b.table_width, b.table_height) == (0.5, 0.4, 0.1) and b.table_collision
    assert Bench.from_file(here, part_x=0.05, part_y=float("nan")).part_x == 0.05
    assert Bench.from_file(here, part_y=float("nan")).part_y == 0.0          # nan = not overridden


def test_yaml_integers_and_typos(tmp_path):
    from print_viz.bench import load_file
    ok = tmp_path / "a.yaml"
    ok.write_text("x:\n  ros__parameters:\n    table_length: 1\n")
    assert load_file(str(ok))["table_length"] == 1.0
    bad = tmp_path / "b.yaml"
    bad.write_text("x:\n  ros__parameters:\n    table_lenght: 1.0\n")
    with pytest.raises(ValueError, match="unknown keys"):
        load_file(str(bad))
