import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from print_sim import mocap_core as mc  # noqa: E402


def test_quat_roundtrip():
    R = mc.rpy_to_R(0.3, -0.4, 1.2)
    assert np.allclose(mc.quat_to_R(mc.R_to_quat(R)), R, atol=1e-9)
    for q in ([0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]):       # all four branches of R_to_quat
        assert np.allclose(mc.quat_to_R(mc.R_to_quat(mc.quat_to_R(q))), mc.quat_to_R(q), atol=1e-9)


def test_find_body_exact_then_scoped():
    poses = [("UF_ROBOT", [0, 0, 0], [0, 0, 0, 1]), ("UF_ROBOT/link6", [1, 2, 3], [0, 0, 0, 1]), ("link6", [9, 9, 9], [0, 0, 0, 1])]
    assert np.allclose(mc.find_body(poses, "link6")[:3, 3], [9, 9, 9])                 # exact wins
    assert np.allclose(mc.find_body(poses[:2], "link6")[:3, 3], [1, 2, 3])             # scoped name
    assert mc.find_body(poses, "nothing") is None


def test_tool_pivot_is_offset_along_the_tool_axis():
    # link6 pointing down (rotated 180 deg about x) at (0.35, 0, 0.5): the tool point 0.172 m along its z is lower
    T = mc.make_T([0.35, 0.0, 0.5], mc.R_to_quat(mc.rpy_to_R(math.pi, 0, 0)))
    tip = T @ mc.offset_T([0, 0, 0.172])
    assert np.allclose(tip[:3, 3], [0.35, 0.0, 0.328], atol=1e-9)


def test_jitter_is_zero_by_default_and_has_the_requested_spread():
    rng = np.random.default_rng(0)
    T = mc.make_T([1, 2, 3], [0, 0, 0, 1])
    assert np.allclose(mc.jitter(T, rng), T)
    xs = np.array([mc.jitter(T, rng, pos_sigma=0.001)[:3, 3] for _ in range(4000)])
    assert np.allclose(xs.std(axis=0), 0.001, atol=1e-4) and np.allclose(xs.mean(axis=0), [1, 2, 3], atol=1e-4)
    R = np.array([mc.jitter(T, rng, rot_sigma=math.radians(1.0))[:3, :3] for _ in range(200)])
    tilt = [math.degrees(math.acos(min(1.0, r[2, 2]))) for r in R]
    assert 0.2 < np.mean(tilt) < 2.5                                  # about a degree


def test_delay_line():
    d = mc.DelayLine()
    for i in range(10):
        d.push(i * 0.1, i)
    assert d.get(0.55, 0.0) == 5
    assert d.get(0.55, 0.2) == 3                                       # newest sample at least 0.2 s old
    assert d.get(0.05, 0.2) is None


def test_slide_profiles():
    assert mc.slide_profile(0.0) == 0.0 and mc.slide_profile(2.9) == 0.0           # waits start_delay
    assert abs(mc.slide_profile(3.0 + 3.0, "sine", 0.1, 12.0) - 0.1) < 1e-9        # quarter period = peak
    assert abs(mc.slide_profile(3.0 + 6.0, "sine", 0.1, 12.0)) < 1e-9
    vals = [mc.slide_profile(3.0 + t * 0.05, "ramp", 0.1, speed=0.02) for t in range(0, 800)]
    assert max(vals) <= 0.1 + 1e-9 and min(vals) >= -0.1 - 1e-9 and abs(max(vals) - 0.1) < 2e-3
    assert max(abs(b - a) for a, b in zip(vals, vals[1:])) < 0.02 * 0.05 + 1e-9    # speed limit respected, no jumps
    assert mc.slide_profile(10.0, "hold") == 0.0
    try:
        mc.slide_profile(10.0, "zigzag")
        raise AssertionError("unknown profile accepted")
    except ValueError:
        pass
