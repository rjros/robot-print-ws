#!/usr/bin/env python3
"""Put a robot into robots/<name>/ for the GUI (run in env_xarm). Thin wrapper over gui/print_gui/robotimport.py.

    python scripts/export_robot.py --name xarm6_gripper                      # from the running simulation (as before)
    python scripts/export_robot.py --source xarm --dof 6 --gripper           # from the xacro, no simulation needed
    python scripts/export_robot.py --source file --file my_arm.urdf.xacro --arg dof=6 --name my_arm

The GUI does the same from Setup -> Add arm... (no terminal needed).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gui"))

from print_gui import robotimport  # noqa: E402

if __name__ == "__main__":
    sys.exit(robotimport.main())
