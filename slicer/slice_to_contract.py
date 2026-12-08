#!/usr/bin/env python
"""STL -> COMPAS Slicer -> contract JSON v1 (metres, quaternions). Python 3.9 slicer env.

Usage:
  python slice_to_contract.py in.stl out.json [--layer-height 3] [--bead-width 6]
         [--speed 25] [--spacing 5] [--keep-layer0]

Notes
 * COMPAS works in the mesh units (STL assumed mm); the contract is SI (m).
 * PrintPoint frame: x = path tangent, y = mesh normal, z = x cross y (points down
   on vertical walls, i.e. towards the nozzle direction). Bottom face / horizontal
   surfaces get a fallback frame with z up.
 * deposit = (k > 0) within a path: the move ARRIVING at index 0 is a travel move.
 * Layer 0 lies on the bottom face (degenerate); dropped unless --keep-layer0.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_math import quat_from_axes, nlerp  # noqa: E402


def run_slicer(stl, layer_height, speed):
    from compas.datastructures import Mesh
    from compas_slicer.slicers import PlanarSlicer
    from compas_slicer.print_organization import PlanarPrintOrganizer
    from compas_slicer.print_organization import set_extruder_toggle, set_linear_velocity_constant

    mesh = Mesh.from_stl(stl)
    slicer = PlanarSlicer(mesh, slicer_type="default", layer_height=layer_height)
    slicer.slice_model()
    organizer = PlanarPrintOrganizer(slicer)
    organizer.create_printpoints(generate_mesh_normals=True)
    set_extruder_toggle(organizer, slicer)
    set_linear_velocity_constant(organizer, speed)
    return organizer


def build_contract(organizer, source, layer_height, bead_width, speed, spacing, keep_layer0):
    pts = []  # raw dicts in mm
    for li, layer_key in enumerate(organizer.printpoints_dict):
        if li == 0 and not keep_layer0:
            continue
        for pj, path_key in enumerate(organizer.printpoints_dict[layer_key]):
            ppts = organizer.printpoints_dict[layer_key][path_key]
            raw = []
            for pp in ppts:
                f = pp.frame
                raw.append(dict(
                    p=np.array([pp.pt[0], pp.pt[1], pp.pt[2]], float),
                    q=quat_from_axes(f.xaxis, f.yaxis, f.zaxis),
                    toggle=bool(pp.extruder_toggle),
                    speed=float(pp.velocity) if pp.velocity is not None else speed,
                    wait=float(pp.wait_time or 0.0),
                ))
            # resample: insert points so spacing <= `spacing` mm (deposit moves only, k>0)
            out = [raw[0]]
            for a, b in zip(raw[:-1], raw[1:]):
                d = float(np.linalg.norm(b["p"] - a["p"]))
                n = int(np.ceil(d / spacing)) if spacing > 0 else 1
                for s in range(1, n):
                    t = s / n
                    out.append(dict(p=a["p"] + t * (b["p"] - a["p"]), q=nlerp(a["q"], b["q"], t),
                                    toggle=a["toggle"], speed=a["speed"], wait=0.0, interp=True))
                out.append(b)
            for k, r in enumerate(out):
                r.update(layer=li, path=pj, k=k)
            pts.extend(out)

    # segment index: increments whenever print/travel changes
    seg, prev = -1, None
    for r in pts:
        dep = r["k"] > 0
        if dep != prev:
            seg += 1
            prev = dep
        r["deposit"] = dep
        r["segment"] = seg

    P = np.array([r["p"] for r in pts]) / 1000.0
    contract = {
        "contract_version": 1,
        "meta": {
            "source": source,
            "generator": "compas_slicer 0.7.0",
            "frame_id": "part",
            "units": "m",
            "pose_convention": "x=path tangent, y=surface normal, z=x cross y; quaternion xyzw, rotation columns = axes",
            "layer_height_m": layer_height / 1000.0,
            "bead_width_m": bead_width / 1000.0,
            "n_points": len(pts),
            "n_layers": len({r["layer"] for r in pts}),
            "layer0_dropped": not keep_layer0,
            "bbox_m": {"min": P.min(axis=0).round(6).tolist(), "max": P.max(axis=0).round(6).tolist()},
        },
        "points": [
            {
                "layer": r["layer"], "path": r["path"], "k": r["k"], "segment": r["segment"],
                "position": (r["p"] / 1000.0).round(6).tolist(),
                "quaternion": [round(float(x), 6) for x in r["q"]],
                "deposit": bool(r["deposit"]),
                "extruder_toggle": r["toggle"],
                "speed": round(r["speed"] / 1000.0, 6),  # m/s
                "wait": r["wait"],
            }
            for r in pts
        ],
    }
    return contract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stl")
    ap.add_argument("out")
    ap.add_argument("--layer-height", type=float, default=3.0, help="mm")
    ap.add_argument("--bead-width", type=float, default=6.0, help="mm (visual only)")
    ap.add_argument("--speed", type=float, default=25.0, help="mm/s")
    ap.add_argument("--spacing", type=float, default=5.0, help="max point spacing, mm (0 = off)")
    ap.add_argument("--keep-layer0", action="store_true")
    a = ap.parse_args()
    org = run_slicer(a.stl, a.layer_height, a.speed)
    c = build_contract(org, os.path.basename(a.stl), a.layer_height, a.bead_width, a.speed, a.spacing, a.keep_layer0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(c, f)
    m = c["meta"]
    print("wrote %s: %d points, %d layers, bbox %s .. %s (m)" % (a.out, m["n_points"], m["n_layers"], m["bbox_m"]["min"], m["bbox_m"]["max"]))


if __name__ == "__main__":
    main()
