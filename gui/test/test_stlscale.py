import os
import struct

import numpy as np
import pytest

from print_gui import stlscale


def _cube_tris(s=10.0):
    v = np.array([(0, 0, 0), (s, 0, 0), (s, s, 0), (0, s, 0), (0, 0, s), (s, 0, s), (s, s, s), (0, s, s)], float)
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return np.array([[v[a], v[b], v[c]] for q in quads for a, b, c in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])


def _write_binary(path, tris):
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<3f", 0, 0, 0) + b"".join(struct.pack("<3f", *p) for p in t) + b"\0\0")


def test_ascii_roundtrip_and_scale(tmp_path):
    src = tmp_path / "cube.stl"
    stlscale.write_ascii(str(src), _cube_tris(10.0), "cube")
    out = stlscale.scale_file(str(src), 1.5, str(tmp_path))
    assert os.path.basename(out) == "cube_x1.5.stl"
    assert np.allclose(stlscale.size_mm(out), (15, 15, 15))
    assert np.allclose(stlscale.read_triangles(out).reshape(-1, 3).min(0), 0)          # base stays on z = 0


def test_binary_input(tmp_path):
    src = tmp_path / "bin.stl"
    _write_binary(str(src), _cube_tris(20.0))
    assert np.allclose(stlscale.size_mm(str(src)), (20, 20, 20))
    out = stlscale.scale_file(str(src), 0.5, str(tmp_path))
    assert np.allclose(stlscale.size_mm(out), (10, 10, 10))


def test_scaling_a_scaled_copy_multiplies(tmp_path):
    src = tmp_path / "part.stl"
    stlscale.write_ascii(str(src), _cube_tris(10.0), "part")
    a = stlscale.scale_file(str(src), 2.0, str(tmp_path))
    b = stlscale.scale_file(a, 1.5, str(tmp_path))
    assert os.path.basename(b) == "part_x3.stl" and np.allclose(stlscale.size_mm(b), (30, 30, 30))


def test_bad_factors(tmp_path):
    src = tmp_path / "c.stl"
    stlscale.write_ascii(str(src), _cube_tris(), "c")
    for bad in (0, -1, 1.0):
        with pytest.raises(ValueError):
            stlscale.scale_file(str(src), bad, str(tmp_path))
