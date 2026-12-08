"""Primitive parts (box, cylinder, regular polygon prism) as ASCII STL in millimetres. No Qt, no ROS, no numpy.

Every solid is a vertical prism: a convex outline in the XY plane extruded from z = 0 to z = height, base centred on
the origin. The bench centres the part's bounding box on the placement x, y, so the position of a primitive is the
Placement group of the Part tab; this module only makes the shape.
"""
import math
import os

from print_gui import paths

KINDS = ("box", "cylinder", "polygon")
CYLINDER_SIDES = 64
MAX_SIDES = 128


def _normal(a, b, c):
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    length = math.sqrt(sum(x * x for x in n)) or 1.0
    return [x / length for x in n]


def prism(outline, height):
    """Triangles of the prism over a convex counter-clockwise outline [(x, y), ...] (mm), outward-wound."""
    n = len(outline)
    if n < 3:
        raise ValueError("an outline needs at least 3 corners")
    if height <= 0:
        raise ValueError("height must be positive")
    base = [(x, y, 0.0) for x, y in outline]
    top = [(x, y, float(height)) for x, y in outline]
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris.append((base[i], base[j], top[j]))
        tris.append((base[i], top[j], top[i]))
    for i in range(1, n - 1):                         # caps as fans from corner 0 (convex outline)
        tris.append((base[0], base[i + 1], base[i]))  # bottom, faces -z
        tris.append((top[0], top[i], top[i + 1]))     # top, faces +z
    return tris


def regular_outline(sides, circumradius):
    """Regular polygon, counter-clockwise, first corner on +x, centred on the origin."""
    return [(circumradius * math.cos(2 * math.pi * i / sides), circumradius * math.sin(2 * math.pi * i / sides))
            for i in range(sides)]


def box(length, width, height):
    hx, hy = length / 2.0, width / 2.0
    return prism([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)], height)


def cylinder(diameter, height, sides=CYLINDER_SIDES):
    return prism(regular_outline(sides, diameter / 2.0), height)


def polygon(sides, circumradius, height):
    """Regular polygon prism; circumradius = centre to corner."""
    return prism(regular_outline(sides, circumradius), height)


def _check(**sizes):
    for k, v in sizes.items():
        if not v > 0:
            raise ValueError("%s must be positive" % k)


def build(kind, length=100.0, width=100.0, height=50.0, diameter=80.0, sides=6, circumradius=50.0):
    """(name, triangles) for a primitive. The name encodes the kind and sizes, so the same shape maps to the same file."""
    if kind == "box":
        _check(length=length, width=width, height=height)
        return "box_%gx%gx%g" % (length, width, height), box(length, width, height)
    if kind == "cylinder":
        _check(diameter=diameter, height=height)
        return "cylinder_d%g_h%g" % (diameter, height), cylinder(diameter, height)
    if kind == "polygon":
        sides = int(sides)
        if not 3 <= sides <= MAX_SIDES:
            raise ValueError("a polygon has 3 to %d sides" % MAX_SIDES)
        _check(circumradius=circumradius, height=height)
        return "polygon%d_r%g_h%g" % (sides, circumradius, height), polygon(sides, circumradius, height)
    raise ValueError("unknown primitive %r (use one of %s)" % (kind, ", ".join(KINDS)))


def write_stl(path, tris, name="part"):
    with open(path, "w") as f:
        f.write("solid %s\n" % name)
        for a, b, c in tris:
            f.write("  facet normal %.6f %.6f %.6f\n    outer loop\n" % tuple(_normal(a, b, c)))
            for p in (a, b, c):
                f.write("      vertex %.6f %.6f %.6f\n" % tuple(p))
            f.write("    endloop\n  endfacet\n")
        f.write("endsolid %s\n" % name)


def create(kind, out_dir=None, **sizes):
    """Write the STL into data/shapes (or out_dir) and return its path."""
    name, tris = build(kind, **sizes)
    out_dir = out_dir or paths.SHAPES
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name + ".stl")
    write_stl(path, tris, name)
    return path


def volume(tris):
    """Signed volume (mm^3): positive when the triangles wind outward."""
    v = 0.0
    for a, b, c in tris:
        v += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    return v
