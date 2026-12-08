import math

import numpy as np
import pytest

from print_plan.scene import boxes_to_world, layer_polylines, polyline_boxes, simplify


def _square_loop(side=0.1, step=0.005, z=0.003):
    pts = []
    for (x0, y0), (x1, y1) in zip([(0, 0), (side, 0), (side, side), (0, side)], [(side, 0), (side, side), (0, side), (0, 0)]):
        for k in range(int(round(side / step))):
            pts.append([x0 + (x1 - x0) * k / round(side / step), y0 + (y1 - y0) * k / round(side / step), z])
    pts.append([0.0, 0.0, z])
    return np.array(pts)


def test_simplify_keeps_corners_only_on_a_square():
    S = simplify(_square_loop(), 0.001)
    assert len(S) == 5                                           # 4 corners + the closing point
    assert np.allclose(S[0], S[-1])


def test_simplify_keeps_a_circle_within_tolerance():
    a = np.linspace(0, 2 * math.pi, 400)
    P = np.column_stack([0.04 * np.cos(a), 0.04 * np.sin(a), np.full(400, 0.003)])
    S = simplify(P, 0.001)
    assert 8 < len(S) < 40
    # every original point is within the tolerance of the simplified polygon
    d = []
    for p in P[::7]:
        seg = [np.linalg.norm(np.cross(p - s0, (s1 - s0) / np.linalg.norm(s1 - s0))) if np.dot(p - s0, s1 - s0) >= 0 and np.dot(p - s1, s0 - s1) >= 0
               else min(np.linalg.norm(p - s0), np.linalg.norm(p - s1)) for s0, s1 in zip(S[:-1], S[1:])]
        d.append(min(seg))
    assert max(d) <= 0.0011


def test_boxes_hang_below_the_path_and_cover_it():
    boxes = polyline_boxes(_square_loop(), width=0.006, height=0.003, tol=0.001, pad=0.002)
    assert len(boxes) == 4
    c, yaw, size = boxes[0]
    assert c[2] == pytest.approx(0.003 - 0.0015)                 # top of the bead at the path z
    assert size == pytest.approx([0.1 + 0.006, 0.006 + 0.004, 0.003])
    assert yaw == pytest.approx(0.0)


def test_layer_polylines_use_deposit_points_only():
    pts = [dict(layer=1, path=0, deposit=False, position=[0, 0, 0.003]),
           dict(layer=1, path=0, deposit=True, position=[0, 0, 0.003]),
           dict(layer=1, path=0, deposit=True, position=[0.1, 0, 0.003]),
           dict(layer=2, path=0, deposit=True, position=[0, 0, 0.006]),
           dict(layer=2, path=0, deposit=True, position=[0, 0.1, 0.006])]
    out = layer_polylines({"points": pts})
    assert sorted(out) == [1, 2] and len(out[1][0]) == 2 and out[2][0][1][1] == 0.1


def test_world_pose_follows_the_part_frame():
    T = np.eye(4)
    T[:3, 3] = [0.3, -0.05, 0.10]
    (c, q, size), = boxes_to_world([([0.05, 0.0, 0.0015], 0.0, [0.1, 0.006, 0.003])], T)
    assert c == pytest.approx([0.35, -0.05, 0.1015]) and q == pytest.approx([0, 0, 0, 1])
