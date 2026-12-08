#!/usr/bin/env python
"""Write two test meshes (ASCII STL, millimetres, outward-wound) with no dependencies.

  cube_100.stl      100 mm cube, min corner at the origin
  cylinder_r40.stl  radius 40 mm, height 80 mm, 48 sides, base centred at the origin

Usage: python make_test_shapes.py [out_dir]
"""
import math
import os
import sys


def _normal(a, b, c):
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    L = math.sqrt(sum(x * x for x in n)) or 1.0
    return [x / L for x in n]


def write_stl(path, tris, name):
    with open(path, "w") as f:
        f.write("solid %s\n" % name)
        for a, b, c in tris:
            n = _normal(a, b, c)
            f.write("  facet normal %.6f %.6f %.6f\n    outer loop\n" % tuple(n))
            for p in (a, b, c):
                f.write("      vertex %.6f %.6f %.6f\n" % tuple(p))
            f.write("    endloop\n  endfacet\n")
        f.write("endsolid %s\n" % name)


def cube(s=100.0):
    v = [(0, 0, 0), (s, 0, 0), (s, s, 0), (0, s, 0), (0, 0, s), (s, 0, s), (s, s, s), (0, s, s)]
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    tris = []
    for a, b, c, d in quads:
        tris.append((v[a], v[b], v[c]))
        tris.append((v[a], v[c], v[d]))
    return tris


def cylinder(r=40.0, h=80.0, n=48):
    tris = []
    for i in range(n):
        a0 = 2 * math.pi * i / n
        a1 = 2 * math.pi * (i + 1) / n
        p0 = (r * math.cos(a0), r * math.sin(a0))
        p1 = (r * math.cos(a1), r * math.sin(a1))
        b0, b1 = (p0[0], p0[1], 0.0), (p1[0], p1[1], 0.0)
        t0, t1 = (p0[0], p0[1], h), (p1[0], p1[1], h)
        tris.append((b0, b1, t1))
        tris.append((b0, t1, t0))
        tris.append(((0.0, 0.0, 0.0), b1, b0))      # bottom cap, faces -z
        tris.append(((0.0, 0.0, h), t0, t1))        # top cap, faces +z
    return tris


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    write_stl(os.path.join(out, "cube_100.stl"), cube(), "cube_100")
    write_stl(os.path.join(out, "cylinder_r40.stl"), cylinder(), "cylinder_r40")
    print("wrote cube_100.stl and cylinder_r40.stl to", os.path.abspath(out))
