"""Workspace layout and import path for the ROS-free print_viz modules (bench, contract)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.abspath(os.environ.get("PRINT_WS", os.path.join(HERE, "..", "..")))


def ensure_print_viz_on_path():
    for pkg in ("print_viz", "print_plan"):         # print_plan.sampler is ROS-free (numpy + ruckig)
        cand = os.path.join(WORKSPACE, "src", pkg)
        if os.path.isdir(os.path.join(cand, pkg)) and cand not in sys.path:
            sys.path.insert(0, cand)


ensure_print_viz_on_path()
SHAPES = os.path.join(WORKSPACE, "data", "shapes")
CONTRACTS = os.path.join(WORKSPACE, "data", "contracts")
BENCHES = os.path.join(WORKSPACE, "data", "benches")
SLICER_SCRIPT = os.path.join(WORKSPACE, "slicer", "slice_to_contract.py")
SLICER_PY = os.environ.get("PRINT_SLICER_PY", os.path.join(WORKSPACE, "slicer", ".venv", "bin", "python"))
DEFAULT_BENCH = os.path.join(WORKSPACE, "src", "print_viz", "config", "bench.yaml")
