import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "print_plan"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "print_viz"))

from print_plan.sampler import SamplerParams  # noqa: E402
from print_sim import servo_path as sp  # noqa: E402

CONTRACT = os.path.join(HERE, "..", "..", "..", "data", "contracts", "cube_100.json")


def test_timeline_is_continuous_and_marks_deposit():
    c = json.load(open(CONTRACT))
    p = SamplerParams()
    tl = sp.build_timeline(c, p, first=0, count=2, travel_speed=0.03, lift=0.01)
    steps = np.linalg.norm(np.diff(tl["pos"], axis=0), axis=1)
    assert steps.max() <= max(p.v_max, 0.03) * tl["dt"] * 1.6 + 1e-9, steps.max()
    assert tl["deposit"].any() and not tl["deposit"][0]
    assert set(np.unique(tl["layer"])) == set(sorted({q["layer"] for q in c["points"]})[:2])
    first = [q for q in c["points"]][0]["position"]
    # the sampler rounds the corner at the start, so the first point is a few mm from the contract's own
    assert np.linalg.norm(tl["pos"][0][:2] - np.array(first)[:2]) < 0.005 and abs(tl["pos"][0][2] - (first[2] + 0.01)) < 1e-6


def test_at_interpolates():
    tl = dict(pos=np.array([[0.0, 0, 0], [0.01, 0, 0], [0.02, 0, 0]]), dt=0.1, deposit=np.zeros(3, bool), layer=np.zeros(3), duration=0.2)
    p, v, i = sp.at(tl, 0.05)
    assert np.allclose(p, [0.005, 0, 0]) and np.allclose(v, [0.1, 0, 0])
    p, v, i = sp.at(tl, 5.0)
    assert np.allclose(p, [0.02, 0, 0]) and np.allclose(v, 0)


def test_layer_hop_option():
    c = json.load(open(CONTRACT))
    p = SamplerParams()
    direct = sp.build_timeline(c, p, first=0, count=2, travel_speed=0.03, lift=0.01)               # default: no hop on a layer change
    hop = sp.build_timeline(c, p, first=0, count=2, travel_speed=0.03, lift=0.01, layer_hop=True)
    layer_z = {int(l): float(direct["pos"][(direct["layer"] == l) & direct["deposit"]][:, 2].mean()) for l in np.unique(direct["layer"])}
    top = max(layer_z.values())
    free = ~hop["deposit"]
    assert hop["pos"][free][:, 2].max() > top + 0.008                  # the hop goes a lift above the upper layer
    mid = ~direct["deposit"] & (direct["layer"] == max(layer_z))
    mid[: np.argmax(direct["layer"] == max(layer_z))] = False
    assert direct["pos"][mid][1:, 2].max() < top + 0.001               # a direct layer change never rises above the new layer
    assert direct["duration"] < hop["duration"]
    # a layer that does not start right above the last one keeps the hop (forced here with a negative limit)
    far = sp.build_timeline(c, p, first=0, count=2, travel_speed=0.03, lift=0.01, direct_dist=-1.0)
    assert abs(far["duration"] - hop["duration"]) < 1e-6
