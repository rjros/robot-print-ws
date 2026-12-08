import math
import os
import sys
from collections import Counter

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from print_gui import primitives as P  # noqa: E402


def _closed_and_outward(tris):
    """Every directed edge appears once and its reverse once (a closed, consistently wound surface)."""
    edges = Counter()
    for t in tris:
        for i in range(3):
            edges[(tuple(round(c, 6) for c in t[i]), tuple(round(c, 6) for c in t[(i + 1) % 3]))] += 1
    return all(n == 1 and edges.get((b, a)) == 1 for (a, b), n in edges.items())


def _bounds(tris):
    pts = [p for t in tris for p in t]
    return [min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]


def test_box_volume_bounds_and_closed():
    name, tris = P.build("box", length=120, width=60, height=40)
    assert name == "box_120x60x40"
    assert P.volume(tris) == pytest.approx(120 * 60 * 40)
    lo, hi = _bounds(tris)
    assert lo == pytest.approx([-60, -30, 0]) and hi == pytest.approx([60, 30, 40])
    assert _closed_and_outward(tris)


def test_cylinder_volume_close_to_the_circle():
    name, tris = P.build("cylinder", diameter=80, height=50)
    assert name == "cylinder_d80_h50"
    exact = math.pi * 40 ** 2 * 50
    assert P.volume(tris) == pytest.approx(exact, rel=0.01)       # 64 sides inscribed in the circle
    lo, hi = _bounds(tris)
    assert hi[2] == pytest.approx(50) and hi[0] == pytest.approx(40)
    assert _closed_and_outward(tris)


@pytest.mark.parametrize("n", [3, 5, 6, 8, 12])
def test_polygon_prism(n):
    r = 45.0
    name, tris = P.build("polygon", sides=n, circumradius=r, height=30)
    assert name == "polygon%d_r45_h30" % n
    area = 0.5 * n * r * r * math.sin(2 * math.pi / n)
    assert P.volume(tris) == pytest.approx(area * 30)
    assert _closed_and_outward(tris)


@pytest.mark.parametrize("kw", [dict(kind="box", length=0), dict(kind="cylinder", diameter=-1), dict(kind="polygon", sides=2),
                                dict(kind="polygon", sides=500), dict(kind="box", height=0), dict(kind="sphere")])
def test_bad_sizes_are_rejected(kw):
    with pytest.raises(ValueError):
        P.build(**kw)


def test_create_writes_a_readable_stl(tmp_path):
    path = P.create("polygon", out_dir=str(tmp_path), sides=6, circumradius=50, height=20)
    assert os.path.basename(path) == "polygon6_r50_h20.stl"
    text = open(path).read()
    assert text.startswith("solid ") and text.count("facet normal") == 6 * 2 + 4 * 2
