import json
import os

import numpy as np
import pytest

from print_plan.sampler import SamplerParams, load_paths, sample_path

Q0 = [0.0, 0.0, 0.0, 1.0]


def _square(side=0.1, spacing=0.005, closed=True):
    pts = []
    corners = [(0, 0), (side, 0), (side, side), (0, side), (0, 0)]
    for (x0, y0), (x1, y1) in zip(corners[:-1], corners[1:]):
        n = int(round(side / spacing))
        for k in range(n):
            pts.append([x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, 0.0])
    if closed:
        pts.append([0.0, 0.0, 0.0])
    P = np.array(pts)
    return P, np.tile(Q0, (len(P), 1))


def _line(length=0.2, spacing=0.005):
    n = int(round(length / spacing))
    P = np.array([[length * k / n, 0.0, 0.0] for k in range(n + 1)])
    return P, np.tile(Q0, (len(P), 1))


def test_straight_line_profile():
    p = SamplerParams()
    refs, info = sample_path(*_line(0.2), p)
    assert info["n_corners"] == 0
    assert refs["t"][0] == 0.0 and refs["vel"][0] == pytest.approx(0, abs=1e-9)
    assert refs["vel"][-1] == pytest.approx(0, abs=1e-6)
    assert refs["vel"].max() <= p.v_max + 1e-9
    assert refs["pos"][-1] == pytest.approx([0.2, 0.0, 0.0], abs=1e-6)
    assert info["length"] == pytest.approx(0.2, abs=1e-9)
    assert np.all(np.diff(refs["s"]) >= -1e-9)


def test_ticks_uniform_and_limits_respected():
    p = SamplerParams()
    refs, _ = sample_path(*_square(), p)
    dts = np.diff(refs["t"])
    assert np.allclose(dts[:-1], p.dt)
    assert np.abs(refs["acc"]).max() <= p.a_max + 1e-9
    jerk = np.diff(refs["acc"][:-1]) / p.dt
    assert np.abs(jerk).max() <= p.j_max * 1.02
    assert refs["vel"].max() <= p.v_max + 1e-9


def test_square_corners_detected_and_rounded_within_d():
    p = SamplerParams(corner_d=0.002)
    P, Q = _square()
    refs, info = sample_path(P, Q, p)
    assert info["n_corners"] == 4 and info["n_rounded"] == 4
    assert info["corner_dev_max"] == pytest.approx(0.002, rel=1e-6)
    assert info["length"] < 0.4                     # corners are cut
    # distance of the original corner vertices to the sampled path is about d
    for c in ([0.1, 0.0], [0.1, 0.1], [0.0, 0.1]):
        dist = np.linalg.norm(refs["pos"][:, :2] - np.array(c), axis=1).min()
        assert dist == pytest.approx(0.002, abs=2e-4)


def test_corner_speed_below_straight_speed():
    p = SamplerParams()
    refs, info = sample_path(*_square(), p)
    r = info["corner_radius_min"]
    v_corner = np.sqrt(p.a_lat * r)
    assert v_corner < p.v_max
    near = np.linalg.norm(refs["pos"][:, :2] - np.array([0.1, 0.0]), axis=1) < 0.003
    assert near.any()
    assert refs["vel"][near].max() <= v_corner + 1e-6


def test_d_zero_keeps_exact_corner():
    P, Q = _square()
    refs, info = sample_path(P, Q, SamplerParams(corner_d=0.0))
    assert info["n_rounded"] == 0
    dist = np.linalg.norm(refs["pos"][:, :2] - np.array([0.1, 0.1]), axis=1).min()
    assert dist < 1e-6


def test_closed_loop_keeps_start_corner_and_rounds_it():
    P, Q = _square()
    refs, info = sample_path(P, Q, SamplerParams())
    assert info["closed"] and not info["seam_shifted"]
    assert np.linalg.norm(refs["pos"][0] - refs["pos"][-1]) < 1e-6
    # the loop starts at the apex of the rounded start corner, d from the original vertex
    assert np.linalg.norm(refs["pos"][0][:2] - P[0][:2]) == pytest.approx(0.002, abs=1e-4)
    assert info["n_rounded"] == 4


def test_nearest_prev_starts_at_the_same_corner_every_layer():
    P, Q = _square()
    p = SamplerParams()
    prev = None
    starts = []
    for _ in range(3):
        refs, info = sample_path(P, Q, p, prev_end=prev)
        prev = refs["pos"][-1]
        starts.append(refs["pos"][0])
    assert np.allclose(starts[0], starts[1], atol=1e-6) and np.allclose(starts[1], starts[2], atol=1e-6)


def test_seam_follows_previous_end_to_another_corner():
    P, Q = _square()
    refs, info = sample_path(P, Q, SamplerParams(), prev_end=[0.1, 0.1, 0.0])
    assert info["seam_shifted"]
    assert np.linalg.norm(refs["pos"][0][:2] - np.array([0.1, 0.1])) == pytest.approx(0.002, abs=1e-4)


def test_seam_prefers_corner_near_the_nearest_vertex():
    P, Q = _square()
    # 3 mm from the corner at (0.1, 0): nearest vertex is on the side, the corner is within 5 mm of that
    refs, _ = sample_path(P, Q, SamplerParams(), prev_end=[0.097, 0.0, 0.0])
    assert np.linalg.norm(refs["pos"][0][:2] - np.array([0.1, 0.0])) == pytest.approx(0.002, abs=1e-4)


def test_guide_policy_and_keep_policy():
    P, Q = _square()
    g, _ = sample_path(P, Q, SamplerParams(seam_policy="guide", seam_guide=(0.05, 0.1, 0.0), seam_corner_pref=0.0))
    assert g["pos"][0][1] == pytest.approx(0.1, abs=1e-6) and g["pos"][0][0] == pytest.approx(0.05, abs=5e-3)
    k, info = sample_path(P, Q, SamplerParams(seam_policy="keep"), prev_end=[0.1, 0.1, 0.0])
    assert not info["seam_shifted"]


def test_sections_respect_max_length():
    p = SamplerParams(section_max_len=0.05)
    _, info = sample_path(*_line(0.2), p)
    b = np.array(info["section_bounds_m"])
    assert np.all(np.diff(b) <= 0.05 + p.ds)
    assert info["n_sections"] >= 4


def test_section_count_square_default():
    _, info = sample_path(*_square(), SamplerParams())
    assert info["n_sections"] >= 8                  # 4 straights + 4 fillets


def test_quaternions_unit_and_follow_input():
    P, Q = _line(0.1)
    Q = Q.copy()
    ang = np.linspace(0, np.pi / 4, len(P))
    Q[:, 2] = np.sin(ang / 2)
    Q[:, 3] = np.cos(ang / 2)
    refs, _ = sample_path(P, Q, SamplerParams())
    assert np.allclose(np.linalg.norm(refs["quat"], axis=1), 1.0)
    assert refs["quat"][-1][2] == pytest.approx(np.sin(np.pi / 8), abs=1e-6)


CYL = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "contracts", "cylinder_r40.json")


@pytest.mark.skipif(not os.path.exists(CYL), reason="contract not present")
def test_cylinder_length_and_no_corners():
    with open(CYL) as f:
        contract = json.load(f)
    pa = load_paths(contract)[1]
    refs, info = sample_path(pa["P"], pa["Q"], SamplerParams())
    assert info["n_corners"] == 0
    assert info["length"] == pytest.approx(2 * np.pi * 0.04, rel=0.01)
    assert info["kappa_max"] == pytest.approx(1 / 0.04, rel=0.3)


def test_exact_corner_is_slow():
    p = SamplerParams(corner_d=0.0)
    refs, _ = sample_path(*_square(), p)
    near = np.linalg.norm(refs["pos"][:, :2] - np.array([0.1, 0.0]), axis=1) < 1e-4
    assert near.any()
    assert refs["vel"][near].max() <= p.sharp_corner_speed * 1.02


def test_seam_moves_away_from_corner_so_all_corners_get_full_d():
    refs, info = sample_path(*_square(), SamplerParams(corner_d=0.002))
    assert info["corner_dev_max"] == pytest.approx(0.002, rel=1e-6)
    assert info["corner_radius_min"] == pytest.approx(0.002 / (1 / np.sin(np.pi / 4) - 1), rel=1e-6)


def test_half_fillet_at_seam_does_not_cap_the_adjacent_straight():
    p = SamplerParams(corner_d=0.004)
    refs, info = sample_path(*_square(), p)
    b = np.array(info["section_bounds_m"])
    assert b[1] < 0.02 and b[-1] - b[-2] < 0.02           # short half-fillet sections at both ends
    first_straight = refs["s"] < 0.09
    assert refs["vel"][first_straight].max() > 0.95 * p.v_max
    last_straight = refs["s"] > info["length"] - 0.09
    assert refs["vel"][last_straight].max() > 0.95 * p.v_max


def test_corner_zone_stays_short_at_small_d():
    # the curvature smoothing must not stretch the slow zone beyond the fillet itself
    refs, info = sample_path(*_square(), SamplerParams(corner_d=0.002))
    lengths = np.diff(np.array(info["section_bounds_m"]))
    assert np.sum(lengths < 0.015) >= 4                 # four fillet sections of about 10 mm
    assert info["duration"] < 20.5                      # was 22.4 s when the zone was 22 mm long
