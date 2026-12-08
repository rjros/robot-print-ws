import numpy as np


def test_highlight_region(tmp_path=None):
    import pyvista as pv
    from print_gui.viewcube import ViewCube
    pl = pv.Plotter(off_screen=True, window_size=(300, 200))
    vc = ViewCube(pl, lambda d: None, size_px=100)
    assert vc.highlight(np.array([0.0, -1.0, 0.0])) and vc.hl.GetVisibility()
    assert not vc.highlight(np.array([0.0, -1.0, 0.0]))
    b = vc.hl.GetMapper().GetInput().GetBounds()
    assert b[2] < -1.0 and abs(b[3] + 0.55) < 1e-4 and abs(b[0] + 0.55) < 1e-4 and abs(b[1] - 0.55) < 1e-4
    assert vc.highlight(None) and not vc.hl.GetVisibility()
