"""Speed defaults set in the Setup tab (kept in settings.json) and the servo parameter file the Run tab loads at Engage. No Qt, no ROS."""
import json
import os
import tempfile

from print_gui import settings

DEFAULTS = {"print_mm_s": 0.0,       # 0 = the contract's own (median) speed
            "travel_mm_s": 30.0,     # servo, between paths
            "vmax_mm_s": 100.0,      # servo, tool point speed cap
            "joint_vmax": 0.8,       # servo, rad/s
            "gain": 4.0}             # servo, 1/s on the position error
LIVE = ("vmax", "joint_vmax", "gain")  # servo reads these every tick; the others are used when the path is built (Engage)


def load():
    saved = settings.load().get("speeds") or {}
    return {k: float(saved.get(k, v)) for k, v in DEFAULTS.items()}


def save(values):
    settings.save({"speeds": {k: float(values[k]) for k in DEFAULTS}})


def servo_params(values, live_only=False, hop=None):
    """The /servo parameters for a speeds dict (mm/s and rad/s as in DEFAULTS)."""
    p = {"vmax": values["vmax_mm_s"] / 1000.0, "joint_vmax": values["joint_vmax"], "gain": values["gain"]}
    if not live_only:
        p.update({"path_speed": values["print_mm_s"] / 1000.0, "travel_speed": values["travel_mm_s"] / 1000.0})
        if hop is not None:
            p["layer_hop"] = bool(hop)
    return p


def param_file(params, path=None):
    """Write the parameters as a ros2 param file (all nodes) and return its path; `ros2 param load /servo <path>` applies it in one call."""
    path = path or os.path.join(tempfile.gettempdir(), "print_gui_servo_params.yaml")
    with open(path, "w") as f:
        f.write("/**:\n  ros__parameters:\n")
        for k, v in params.items():
            f.write("    %s: %s\n" % (k, json.dumps(v)))
    return path
