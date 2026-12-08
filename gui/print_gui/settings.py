"""Small user settings kept in gui/settings.json (not part of the project, ignored by version control)."""
import json
import os

from print_gui import paths

FILE = os.path.join(paths.WORKSPACE, "gui", "settings.json")
DEFAULTS = {"sim_command": "ros2 launch xarm_gazebo xarm6_beside_table_gazebo.launch.py"}


def load():
    try:
        with open(FILE) as f:
            return {**DEFAULTS, **json.load(f)}
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save(values):
    cur = load()
    cur.update(values)
    try:
        with open(FILE, "w") as f:
            json.dump(cur, f, indent=2)
    except OSError:
        pass
