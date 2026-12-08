"""Backend adapter: the only place the GUI reaches the rest of the pipeline.

First version: run the existing slicer script and read/write files. Later this module is replaced by ROS
services and a job manager without changing the views.
"""
import glob
import os
import subprocess
from dataclasses import asdict, fields

import yaml

from print_gui import paths


def list_shapes():
    return sorted(glob.glob(os.path.join(paths.SHAPES, "*.stl")))


def contract_path_for(stl_path):
    return os.path.join(paths.CONTRACTS, os.path.splitext(os.path.basename(stl_path))[0] + ".json")


def slice_command(stl, out, layer_height_mm, bead_width_mm, speed_mm_s=25.0, spacing_mm=5.0):
    return [paths.SLICER_PY, paths.SLICER_SCRIPT, stl, out,
            "--layer-height", "%g" % layer_height_mm, "--bead-width", "%g" % bead_width_mm,
            "--speed", "%g" % speed_mm_s, "--spacing", "%g" % spacing_mm]


def slicer_available():
    return os.path.isfile(paths.SLICER_PY) and os.path.isfile(paths.SLICER_SCRIPT)


def slice_stl(stl, out, layer_height_mm, bead_width_mm, speed_mm_s=25.0, timeout=300, spacing_mm=5.0):
    """Blocking slice; returns (ok, combined output)."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    r = subprocess.run(slice_command(stl, out, layer_height_mm, bead_width_mm, speed_mm_s, spacing_mm),
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def bench_yaml(bench):
    """Dict in the same layout as config/bench.yaml (top key bench -> ros__parameters)."""
    names = [f.name for f in fields(bench)]
    return {"bench": {"ros__parameters": {k: v for k, v in asdict(bench).items() if k in names}}}


def save_bench(bench, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(bench_yaml(bench), f, sort_keys=False)
    return path


def launch_hint(bench_path, contract_path):
    return ("ros2 launch print_plan ik_check.launch.py contract:=%s bench:=%s max_layers:=0" %
            (contract_path, bench_path))
