#!/usr/bin/env python
"""Sanity checks on a contract JSON. Pure numpy (no COMPAS / ROS).

Usage: python check_contract.py contract.json [--expect-bbox xmin ymin zmin xmax ymax zmax] [--tol 0.002]
Exit code 0 = all checks pass.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_math import matrix_from_quat  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("contract")
    ap.add_argument("--expect-bbox", type=float, nargs=6)
    ap.add_argument("--tol", type=float, default=0.002, help="m")
    a = ap.parse_args()
    c = json.load(open(a.contract))
    pts = c["points"]
    fails = []

    def check(name, ok, info=""):
        print("[%s] %s %s" % ("PASS" if ok else "FAIL", name, info))
        if not ok:
            fails.append(name)

    check("version 1", c["contract_version"] == 1)
    check("units metres", c["meta"]["units"] == "m")
    P = np.array([p["position"] for p in pts])
    Q = np.array([p["quaternion"] for p in pts])
    check("n_points matches", len(pts) == c["meta"]["n_points"], str(len(pts)))
    check("finite", bool(np.isfinite(P).all() and np.isfinite(Q).all()))
    check("unit quaternions", bool(np.allclose(np.linalg.norm(Q, axis=1), 1.0, atol=1e-4)))

    # orthonormal rotation with right-handed axes
    bad = 0
    for q in Q:
        R = matrix_from_quat(q)
        if not (np.allclose(R.T @ R, np.eye(3), atol=1e-4) and np.linalg.det(R) > 0.999):
            bad += 1
    check("rotations orthonormal, det=+1", bad == 0, "bad=%d" % bad)

    # z axis of the tool: print points on walls should be (near) horizontal-normal-consistent: z horizontal or vertical
    # step lengths of deposit moves
    steps = []
    for prev, cur in zip(pts[:-1], pts[1:]):
        if cur["deposit"] and cur["layer"] == prev["layer"] and cur["path"] == prev["path"]:
            steps.append(np.linalg.norm(np.array(cur["position"]) - np.array(prev["position"])))
    steps = np.array(steps)
    check("deposit step <= 6 mm", bool(len(steps) and steps.max() <= 0.006 + 1e-9),
          "max=%.4f m mean=%.4f m" % (steps.max(), steps.mean()) if len(steps) else "no steps")

    # tangent consistency: x axis should align with the direction of motion on deposit moves
    dots = []
    for prev, cur in zip(pts[:-1], pts[1:]):
        if cur["deposit"] and cur["layer"] == prev["layer"] and cur["path"] == prev["path"]:
            d = np.array(cur["position"]) - np.array(prev["position"])
            if np.linalg.norm(d) > 1e-6:
                x = matrix_from_quat(prev["quaternion"])[:, 0]
                dots.append(float(np.dot(x, d / np.linalg.norm(d))))
    if dots:
        dots = np.array(dots)
        check("tool x ~ direction of motion", float(np.median(dots)) > 0.9, "median dot=%.3f (min %.3f)" % (np.median(dots), dots.min()))

    # layer heights increase monotonically
    zs = {}
    for p in pts:
        zs.setdefault(p["layer"], []).append(p["position"][2])
    layers = sorted(zs)
    zmean = [np.mean(zs[l]) for l in layers]
    check("layer z increasing", bool(np.all(np.diff(zmean) > 0)), "layers=%d" % len(layers))
    lh = c["meta"]["layer_height_m"]
    if len(zmean) > 1:
        check("layer spacing ~ layer_height", bool(np.allclose(np.diff(zmean), lh, atol=1e-4)), "median=%.4f" % np.median(np.diff(zmean)))

    # segments: first point of each path is a travel arrival, others deposit
    check("k==0 is travel", all((not p["deposit"]) == (p["k"] == 0) for p in pts))

    if a.expect_bbox:
        lo, hi = P.min(axis=0), P.max(axis=0)
        exp = np.array(a.expect_bbox)
        # layer 0 is dropped and top plane may sit slightly below the top face -> allow one layer on z
        ok_xy = np.allclose(lo[:2], exp[:2], atol=a.tol) and np.allclose(hi[:2], exp[3:5], atol=a.tol)
        ok_z = lo[2] >= exp[2] - a.tol and hi[2] <= exp[5] + a.tol and hi[2] >= exp[5] - 2 * lh
        check("bbox matches expectation", bool(ok_xy and ok_z), "got %s..%s" % (lo.round(4).tolist(), hi.round(4).tolist()))

    print("\n%s" % ("ALL CHECKS PASSED" if not fails else "FAILED: " + ", ".join(fails)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
