from print_gui import gzmarkers


def test_marker_text_alpha_and_namespace():
    t = gzmarkers.marker_text([(1, (0.1, 0.2, 0.3), (0.85, 0.85, 0.85))], 0.004, "print_ghost", 0.5)
    assert 'ns: "print_ghost"' in t and "a: 0.50" in t
    assert "a: 1.00" in gzmarkers.marker_text([(1, (0, 0, 0), (1, 0, 0))])


def test_ghost_instance_is_translucent_and_separate():
    g = gzmarkers.GzMarkers(ns="print_ghost", alpha=0.5, native=None)
    m = gzmarkers.GzMarkers(native=None)
    assert g.alpha == 0.5 and g.ns != m.ns and m.alpha == 1.0
