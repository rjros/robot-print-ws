import os
import sys

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from print_gui import paths, scene  # noqa: E402
from print_gui.state import AppState  # noqa: E402


def _state():
    s = AppState()
    s.set_contract(os.path.join(paths.CONTRACTS, "cube_100.json"))
    s.set_placement(x=0.0, y=0.0, yaw_deg=0.0)
    return s


def test_part_mesh_sits_on_the_table_top():
    s = _state()
    m = scene.part_mesh(os.path.join(paths.SHAPES, "cube_100.stl"), s.world_transform())
    b = m.bounds
    assert b[4] == pytest.approx(s.bench.top_z, abs=1e-6)
    assert (b[0] + b[1]) / 2 == pytest.approx(s.bench.table_x, abs=1e-6)


def test_path_mesh_has_a_cell_per_layer_path_and_layers_filter():
    s = _state()
    poly = scene.path_mesh(s.contract, s.world_transform())
    assert poly.n_cells == 33
    assert scene.layers_up_to(poly, 5).n_cells == 5


def test_table_top_is_at_top_z():
    s = _state()
    assert scene.table_mesh(s.bench).bounds[5] == pytest.approx(s.bench.top_z)


def test_click_ray_hits_the_table_plane_where_the_world_point_projects():
    pl = pv.Plotter(off_screen=True, window_size=(800, 600))
    pl.add_mesh(pv.Sphere(radius=0.01, center=(0.5, 0.1, 0.1)))
    pl.camera_position = [(-0.5, -1.0, 0.7), (0.5, 0.0, 0.1), (0, 0, 1)]
    pl.render()
    ren = pl.renderer
    ren.SetWorldPoint(0.62, -0.07, 0.10, 1.0)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    hit = scene.click_to_plane(ren, x, y, 0.10)
    assert hit == pytest.approx([0.62, -0.07, 0.10], abs=1e-3)
    pl.close()


def test_ray_plane_hit_parallel_is_none():
    assert scene.ray_plane_hit([0, 0, 1], [1, 0, 1], 0.5) is None
