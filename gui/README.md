# print_gui (beta 0.1)

One Qt window (PySide6) with an embedded PyVista view and four tabs: Setup (arm, tool, table, home pose), Part (STL or primitive, placement, slicing), Checks (quick and MoveIt) and Run (Gazebo, print, monitor). Beta: features are frozen for now, see docs/robot_arm_printing_plan.md ("Pending review").

    conda create -n print_gui python=3.11 -y && conda activate print_gui
    pip install -r requirements.txt
    cd ~/robot_print_ws/gui && python -m print_gui

Needs no ROS for Setup, Part and the Quick check; the MoveIt check and the Run tab need the GUI started from a ROS shell. Slicing runs `slicer/.venv/bin/python slicer/slice_to_contract.py`
(override with PRINT_SLICER_PY); the workspace is the parent of this folder (override with PRINT_WS).
Qt only appears in `print_gui/main_window.py`; state, scene building and the backend adapter are plain Python.
Tests: `PYTHONPATH=. python -m pytest -q test`.

## Run tab and the ROS environment

The Run tab starts the simulation as a managed process and, when the GUI itself runs in a ROS shell, follows
`/joint_states` so the arm in the 3D view moves with the simulation. Set up a venv that can see the system ROS packages:

    source /opt/ros/jazzy/setup.zsh
    python3 -m venv --system-site-packages ~/venvs/print_gui_ros
    source ~/venvs/print_gui_ros/bin/activate
    pip install -r ~/robot_print_ws/gui/requirements-ros.txt
    python -c "import rclpy, numpy, PySide6, pyvista; print('numpy', numpy.__version__)"     # must print numpy 1.x

Start it from the ROS shell with the xArm workspace sourced:

    env_xarm
    source ~/melfa_ws/install/setup.zsh        # melfa_description (MELFA arm meshes); skip if you only use the xArm
    source ~/venvs/print_gui_ros/bin/activate
    export QT_API=pyside6        # not needed any more: print_gui sets it itself (an explicit value still wins)
    cd ~/robot_print_ws/gui && python -m print_gui

The launch command is editable in the tab and is remembered in `gui/settings.json`. Stop simulation sends Ctrl+C to the
whole process group (then SIGTERM, then SIGKILL); closing the window stops it too.

## View controls

Free camera: drag to orbit, scroll to zoom, middle-drag to pan. The widget in the top-right corner of the 3D view shows a small generic
arm, a work table and a part inside a faint box, and turns with the camera. It is clickable: click a **face** of the box to look along
that axis, near an **edge** to look along the diagonal between two faces, near a **corner** for the corner (isometric-style) view. The
region under the cursor is highlighted before you click. Face labels (FRONT, BACK, LEFT, RIGHT, TOP) show only on faces turned towards
you. Press and drag on it still orbits as anywhere else. The **View** buttons above the 3D view jump to Front (from -y), Back, Left
(from -x), Right (from +x), Top (x up on the screen) and Iso around the work area, keeping the zoom. **Orthographic** switches off the
perspective, which helps for top and side views. World frame: origin at the arm base, x away from the base, y to the left, z up. The
widget is drawn by `print_gui/viewcube.py`; if it cannot be created the stock pyvista axes widget is used instead.

## Setup files (save and load the whole print setup)

The **Setup file** menu saves everything that defines a print into one YAML file, by default in `data/setups/`:
the arm and its current joint pose, the tool and collision model, the table and the part placement (the full bench), the part
(STL and contract) and the slicer layer height and bead width. **Save setup** (Ctrl+S) writes to the file in use, **Save setup as...**
asks for a name, **Load setup...** restores all of it: arm, pose, tool, table, placement, part and slicer fields. Paths inside the
workspace are stored relative to it, so the folder can be moved; a missing arm or part gives a warning in the log and the rest still
loads. The window title shows the setup in use. Check results are not stored; run them again after loading.

The Quick and MoveIt checks start from the home pose selected in Setup (the sliders, a suggested pose or All zero, saved or not; Saved home resets it to the saved one). Changing it clears the check results. The MoveIt check seeds its first IK from that pose (checkbox "Start the IK from the home pose selected in Setup", on by default; the launch argument is `seed_joints:=q1,q2,...` in rad), the same seed the Quick check uses. Without it the seed is the pose the simulated arm is in now, often all zeros, which can already collide with the table. The simulated arm is not moved.

The **Show the command** box lists both terminals: the simulation with MoveIt (terminal 1) and the check (terminal 2). Terminal 1 adds the
gripper arguments when the selected arm has a gripper joint (xArm6: `add_gripper:=true`, built in). For another arm put the launch in
its `robots/<arm>/profile.yaml`: `moveit_launch: "ros2 launch <pkg> <file>"` and, if it has a gripper, `moveit_gripper_args: "<args>"`.
Without a gripper only `moveit_launch` is needed. The work table is drawn orange and slightly transparent.

**Clear table** (next to Open STL in the Part tab) removes the part from the table: the part, its path and any primitive preview disappear and the checks are reset. The STL and contract files stay on disk; the table, placement and arm are kept.

## Primitive parts (Part tab)

"Primitive part" makes a box, a cylinder or a regular polygon prism without an STL file: choose the shape, its size
(box length x width, cylinder diameter, polygon sides and centre-to-corner radius, height) and the position of its
centre from the table centre. **Create part** writes an STL into `data/shapes/` (named after the shape and sizes, for
example `box_120x60x40.stl`), selects it and fills the Placement fields; **Create and slice** also starts the slicer.
The base sits on the table and the bounding box is centred on the placement point. Yaw and raise are still set in the
Placement group. While you change a size the part is previewed in the 3D view at the placement (orange, with a fit message);
the x and y fields are the Placement x and y. The solids are generated in `print_gui/primitives.py`.

## Checks tab

One tab, two methods (the box at the top):

- **Quick (in the GUI, no ROS):** reach (tool vertical, joint limits, branch jumps) along the path and, with "Also check collisions"
  on, the arm links, tool body and nozzle against the work table and the layers printed below each point (capsules, an estimate for
  comparing placements; self-collision, the extruder hardware and the simulation's gripper fingers are not modelled). It reuses the
  last reach result when only the tool or the collision switch changed.
- **Full (MoveIt):** runs `ros2 launch print_plan ik_check.launch.py` from the GUI (the real collision model: MoveIt's `/compute_ik`
  with the work table as a box and, optionally, the printed layers as boxes), then reads `/tmp/print_ik_report.json` and
  `/tmp/print_ik_joints.npz` and shows the result with the same colours, table and slider. It needs the simulation with MoveIt running
  (Run tab), the GUI started from the ROS shell with `print_plan` built, and `print_plan` on the PATH of that shell. Choose how many
  layers to check (a tall part takes a while), the IK stride and whether the printed layers are obstacles. For an arm other than the
  xArm give the `print_plan` profile yaml (copy of `config/xarm6.yaml` with the MELFA's group, tip link and joints) in the Profile field
  or as `print_plan_profile:` in the arm's `profile.yaml`; `close_gripper` is passed as false when the arm has no gripper joint.
  The report has no sample positions, so the GUI runs the same sampler again to place them (this is why the "IK every Nth tick" value
  must match the run). A sample with no collision-free IK is **purple** (blocked) when the quick kinematic IK reaches it without
  obstacles and **red** when it cannot; that is a classification, so a MoveIt failure for another reason (branch, timeout) is
  shown as blocked too. "Load last report" reads a run made earlier from a terminal; "Show the command" gives the same launch line.

In the 3D view the path points are **green** (fine), **red** (not reachable) and **purple** (reachable but colliding). The table lists
per layer the points checked, unreachable, nearest joint limit, branch jumps and collisions with the table and the printed part.
The slider puts the arm at a checked point (a purple ball marks where it touches), "Next problem" steps through the failures, and
"Arm to home" puts the arm in the view back at the saved home pose without losing the results (the box below it does that when a
check starts). "Show the collision shapes" draws the capsules (blue arm links, orange tool body, purple nozzle) at the shown pose and,
for the picked point, the printed layers below it as yellow boxes; "Hide the arm model" leaves only the shapes.

The tool and collision model (link, tool body and nozzle radii, nozzle length, required clearance) is set in Setup, under "Tool and
collision model", and saved with the arm (`tool:` in `robots/<name>/profile.yaml`). The Checks tab only reads it, so the check uses the
tool you set up before slicing; unsaved edits are marked in both tabs and in the result text. The code is `print_gui/collision.py`.

## Adding an arm (Setup tab, "Add arm...")

Needs the ROS environment (the GUI started from `env_xarm` with the venv made with `--system-site-packages`).

- **xArm model**: builds the URDF from `xarm_description` (xArm5/6/7, with or without gripper). No simulation and no rviz.
  Written to `robots/xarm6/` or `robots/xarm6_gripper/` with its meshes and a profile.
- **Running simulation**: reads `robot_description` from `/robot_state_publisher`, so the model is exactly the one Gazebo runs.
- **URDF or xacro file**: any arm; give xacro arguments as `key=value` (the way in for the MELFA later).

Meshes referenced as `package://`, `file://` or absolute paths are copied under the arm folder. The profile (base link, tip link,
arm joints, gripper joint) is worked out from the URDF; an existing profile and its saved home pose are kept unless "rewrite the
profile" is ticked. The same thing from a terminal: `python scripts/export_robot.py --source xarm --dof 6 --gripper`
(or `--source node`, `--source file --file x.xacro --arg k=v`).

## Gazebo with the prepared scene (Run tab, "Scene for the simulation")

`xarm_gazebo` fixes its world (`table_gz.world`, Fuel table, arm spawned at -0.2, -0.5, 1.021, gravity 0) and only loads the
controllers with `load_controller:=true`. The `print_sim` package (src/print_sim) launches the same xArm description and
ros2_control parameters with our own world instead:

- **Write scene and use it** writes `data/sim/current/world.sdf` (floor, the bench box with its size, position and yaw) and
  `scene.json` (arm base pose, home pose), and sets the launch command to
  `ros2 launch print_sim sim.launch.py scene:=<folder> dof:=6 add_gripper:=false`.
- The arm is spawned at the world origin (the arm base, as in the 3D view); the controllers are loaded after the spawn.
- **Move to home** sends the saved home pose to the arm's `follow_joint_trajectory` action and reports the result.
- Build once: `colcon build --symlink-install --packages-select print_sim` (in `env_xarm`, no venv), then
  `source ~/robot_print_ws/install/setup.zsh` before starting the GUI.

## Home pose

- Setup, Home pose: **Suggest poses** lists tool-down poses (above the table centre, clear of the table, all zero) with their
  gap to the table (links thickened by 60 mm; the base tower is not counted). Pick one to see it, then **Save as home**.
  A kinematic estimate for choosing, not a collision check.
- The simulation starts at all zeros and then moves to the **saved** home as soon as the arm controller is active
  (`go_home:=false` on the launch turns that off). Press "Write scene and use it" after saving a new home so `scene.json` has it.
- The launch also writes each arm joint's saved home as `initial_value` into the robot model before Gazebo loads it, so the arm
  spawns at home (`spawn_at_home:=false` to turn off). It prints `[print_sim] initial_value set for joints: ...` at start. If the
  arm still spawns at zeros, Jazzy's gz_ros2_control ignored it and the move-after-start does the work.
- With a gripper arm (`add_gripper:=true`), `scene.json` also carries the gripper joint and its closed value (the profile's
  `gripper_closed`, as the 3D view shows it). The launch starts that joint closed and sends the gripper controller to closed
  as well; Move to home does the same. Press "Write scene and use it" again after updating so `scene.json` has it.

## Print path in Gazebo (Run tab, "Print path in Gazebo (motion test)")

A stand-in for the MoveIt plan, to see the real motion and the deposit in the simulation:
- **Compute path** takes the contract (Part tab, with its placement), runs the real sampler (`print_plan.sampler`: corner rounding,
  Ruckig timing) for the tip reference, solves the quick IK along it with the tool vertical, and adds lifted, minimum-jerk moves
  between paths. It reports the points, duration, number of spheres and peak joint speed, or why it failed (unreachable start,
  IK failure, joint jump). No collision check.
- **Run in Gazebo** sends it as one `follow_joint_trajectory` goal. The arm must be where the path was computed from (Move to
  home, tick Follow, then Compute path).
- As the controller runs, a sphere is dropped at the actual tip position every N mm of the planned path (colour by layer), as a
  Gazebo marker (visual only, via `gz service /marker_array`, so the `gz` command must be in the shell). The tab shows the mean and
  maximum distance between the tip and the plan at those moments.
- Needs `ruckig` in the GUI venv (`pip install -r gui/requirements-ros.txt`).


## Print in Gazebo with MoveIt

`ros2 launch print_sim sim.launch.py` now also starts `move_group` (arg `moveit:=true`, default; `rviz:=true` adds RViz). It uses the
same MoveIt config as `xarm6_moveit_gazebo` (`fake_controllers`, `limited:=true`) on our scene world.

Run tab, "Print in Gazebo": **Run with MoveIt** writes the scene (also `bench.yaml`, the table and part placement) and starts
`ros2 launch print_plan print_plan.launch.py contract:=... bench:=... execute:=true start_layer:=N max_layers:=M use_sim_time:=true`.
Spheres are dropped in Gazebo where the executed tip (joint states, forward kinematics) is within 6 mm of a deposit point; the status
line shows the mean and max distance of the tip to the plan. The quick path (no MoveIt, no collision check) is kept below it.

Rebuild once: `colcon build --symlink-install --packages-select print_sim print_plan`.

## Monitor a run (separate terminal)

```bash
source /opt/ros/jazzy/setup.bash && source ~/xarm_ws/install/setup.bash && source ~/robot_print_ws/install/setup.bash
cd ~/robot_print_ws
python3 scripts/monitor_run.py --contract data/contracts/cylinder_r40.json --csv /tmp/run.csv
```

Prints tip position, tool tilt from vertical, tool point and lowest gripper frame over the table top, tip distance to the plan,
joint tracking error and MoveIt's collision check of the measured state; Ctrl-C prints a summary. The Run tab has a
"table in the simulation" checkbox: write the scene with it off, restart the simulation and run again to compare with and without the table.

If the MoveIt check ends with "MoveIt is not running", the launch could not find `/compute_ik`: start the simulation that brings up move_group for the selected arm first, then run the check again (a report is only written when MoveIt answers).

## MELFA RV-4FRL (no MoveIt needed)

`robots/rv4frl/` is imported from `melfa_description/urdf/rv4frl/rv4frl.urdf` (base `rv4frl_base`, tip `rv4frl_default_tcp`, home = SRDF
`home`, tool pointing down). The Quick check (own IK and capsule collision) needs only this folder. To see the arm meshes, import it once from
the shell where `melfa_description` is sourced:

    python -m print_gui.robotimport --source file --file /home/rjrosales/melfa_ros2_driver/melfa_description/urdf/rv4frl/rv4frl.urdf \
        --name rv4frl --label "Mitsubishi MELFA RV-4FRL"

(the profile is kept; add `--reset-profile` only to rewrite it). Run tab: start `ros2 launch melfa_bringup rv4frl_control.launch.py
use_fake_hardware:=true` (Jazzy needs `mock_components/GenericSystem` in `rv4frl.hardware.xacro`); the GUI finds
`/rv4frl_controller/follow_joint_trajectory` by itself and sends the timed path to it. The MoveIt check for this arm needs the Humble
parameter files ported to Jazzy and is optional.

### MELFA simulation launch (print_sim, no melfa_ros2_driver launch files)

    ros2 launch print_sim rv4frl_sim.launch.py mode:=mock                      # controllers on mock hardware (no Gazebo)
    ros2 launch print_sim rv4frl_sim.launch.py mode:=gazebo scene:=<Write scene folder>   # Gazebo Harmonic, gz_ros2_control

Needs only `melfa_description` (plain `rv4frl.urdf` and meshes). The launch adds the ros2_control block, raises the joint effort limit
(the URDF says 1 N m) and adds placeholder inertials in memory; nothing in melfa_ros2_driver is edited. Both modes provide
`/rv4frl_controller/follow_joint_trajectory` and `/joint_states`. The Run tab's "Write scene" sets this launch command for the RV-4FRL.
Not yet for the MELFA: sliding table, servo, MoveIt/plan_node.

### Spheres on a sliding table: ride or stay
Run tab, "Spheres on a sliding table": **ride on the table** keeps each sphere in the table frame (it moves with the table, as in the paper);
**stay where they were dropped** places it at the tip's world position and leaves it there. Deposits are detected in the table frame in both
modes (the deposit points move with the table), so the choice only changes where the sphere is drawn. Pick the mode before the run; the
choice is remembered between sessions. With a fixed table both modes look the same.

**Ghost spheres.** With "ride on the table", the checkbox "Also drop single-colour ghost spheres that stay in the world frame" (on by default)
leaves a second, translucent light-grey sphere at the tip's world position for every deposit, in its own marker namespace (`print_ghost`).
The coloured spheres follow the table, the ghosts stay where the tip was, so the gap between the two is how far the table moved. Ghosts
need a sliding table and are cleared together with the spheres. The colour (light grey, white, dark grey, black, cyan, magenta, yellow, green) and the opacity (0.1 to 1.0, default 0.5) are set in the row under the checkbox; both apply to the next run and are remembered.

**Scaling a part.** On the Part tab, the "Scale" box (in %) rescales the chosen STL live: the part in the 3D view updates as the value changes. Each value writes a scaled copy (all three directions, about the file origin, so a base on z = 0 stays there) into `data/shapes/` as `<name>_x<factor>.stl` and uses it as the part; the original is never changed, 100 % returns to it, and choosing another part starts again from 100 %. The previous copy is deleted when the value changes, unless you already sliced it. Press Slice once the size is right. Binary and ASCII STL files are both read; the copy is written as ASCII.
