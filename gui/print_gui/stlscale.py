"""Scale an STL (ASCII or binary, millimetres) by a uniform factor and write the result as ASCII STL. No Qt, no ROS, numpy only.

The scale is about the origin of the file, so a part that sits on z = 0 keeps its base on z = 0 (the bench centres the bounding box on the
placement point anyway). A scaled copy is written next to the original as <name>_x<total factor>.stl; scaling a scaled copy again
multiplies the factors instead of stacking suffixes.
"""
import os
import re
import struct

import numpy as np

from print_gui import paths

_SUFFIX = re.compile(r"^(?P<base>.*)_x(?P<f>\d+(?:\.\d+)?)$")


def read_triangles(path):
    """(n, 3, 3) float array of triangle corners (mm), from an ASCII or a binary STL."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):                                  # binary: the size matches the triangle count exactly
            rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
            return rec["v"].astype(float)
    nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
    if not nums or len(nums) % 3:
        raise ValueError("%s is not a readable STL" % os.path.basename(path))
    return np.array([[float(x) for x in v] for v in nums]).reshape(-1, 3, 3)


def write_ascii(path, tris, name="part"):
    with open(path, "w") as f:
        f.write("solid %s\n" % name)
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            n = n / (np.linalg.norm(n) or 1.0)
            f.write("  facet normal %.6f %.6f %.6f\n    outer loop\n" % tuple(n))
            for p in t:
                f.write("      vertex %.6f %.6f %.6f\n" % tuple(p))
            f.write("    endloop\n  endfacet\n")
        f.write("endsolid %s\n" % name)


def scaled_name(path, factor):
    """File stem of the scaled copy: <base>_x<total>, the factors of earlier scalings multiplied in."""
    stem = os.path.splitext(os.path.basename(path))[0]
    m = _SUFFIX.match(stem)
    base, total = (m.group("base"), float(m.group("f")) * factor) if m else (stem, factor)
    return "%s_x%s" % (base, ("%.3f" % total).rstrip("0").rstrip("."))


def scale_file(path, factor, out_dir=None):
    """Write the scaled copy into out_dir (default data/shapes) and return its path. factor > 0, 1.0 is refused (nothing to do)."""
    if not factor > 0:
        raise ValueError("the scale must be positive")
    if abs(factor - 1.0) < 1e-9:
        raise ValueError("a scale of 100 % changes nothing")
    tris = read_triangles(path) * factor
    out_dir = out_dir or paths.SHAPES
    os.makedirs(out_dir, exist_ok=True)
    name = scaled_name(path, factor)
    out = os.path.join(out_dir, name + ".stl")
    write_ascii(out, tris, name)
    return out


def size_mm(path):
    """(dx, dy, dz) of the STL's bounding box in mm."""
    t = read_triangles(path).reshape(-1, 3)
    return tuple(t.max(0) - t.min(0))
