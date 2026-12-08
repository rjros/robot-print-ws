# melfa_description (RV-4FRL subset)
Copied unmodified from https://github.com/Mitsubishi-Electric-Asia/melfa_ros2_driver (branch humble, commit 72a0430e2190f4e7ef243e4bc91ca0afbd01ced6),
package `melfa_description`, licensed under the Apache License 2.0 (see LICENSE). Only the files for the RV-4FRL are included
(urdf/rv4frl, meshes/rv4frl, config/rv4frl_controllers.yaml, ros2_control/rv4frl.hardware.xacro, rviz/rv4frl.rviz,
launch/view_rv4frl.launch.py, env-hooks); the other robots and the rest of the driver are left out. Copyright belongs to Mitsubishi Electric.
Build it with the rest of the workspace (`colcon build`); it provides `package://melfa_description/...` for the GUI importer and print_sim.
If you also have melfa_ws sourced, source only one of them (same package name).
