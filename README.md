# robot_print_ws

Step 1 of the robot-arm printing pipeline: check COMPAS Slicer, and see the points in RViz (pose + scale).

```
STL (mm) --[slicer env, Python 3.9]--> contract JSON (m, quaternions) --[ROS env, Python 3.12]--> RViz markers
```

The two sides only share the JSON file (`data/contracts/*.json`). Nothing from COMPAS is imported on the ROS side.

## Layout
```
slicer/            COMPAS side (py3.9): requirements.txt, make_test_shapes.py, slice_to_contract.py,
                   check_contract.py, pose_math.py
src/print_viz/     ROS 2 package: contract.py (loader), marker_node.py, launch/, rviz/
src/print_plan/    ROS 2 package, stage 1: robot profile (config/xarm6.yaml), plan_node.py, transforms.py
data/shapes/       cube_100.stl, cylinder_r40.stl
data/contracts/    sample outputs (already generated)
scripts/           setup_slicer_env.sh, setup_ros_env.sh, aliases.zsh
```

## 1. One-time setup
```bash
cp -r robot_print_ws ~/            # or unpack there
cd ~/robot_print_ws
./scripts/setup_slicer_env.sh      # slicer/.venv (Python 3.9, compas 1.17.9, compas_slicer 0.7.0)
./scripts/setup_ros_env.sh         # .venv for the ROS side (run in a fresh terminal)
cat scripts/aliases.zsh >> ~/.zshrc && source ~/.zshrc
```
`env_print` also sources `install/setup.zsh`, which exists only after the first build (see section 3: build once by hand).

## 2. Code 1: test COMPAS Slicer
```bash
env_slicer
python slicer/make_test_shapes.py data/shapes
python slicer/slice_to_contract.py data/shapes/cube_100.stl data/contracts/cube_100.json
python slicer/check_contract.py data/contracts/cube_100.json --expect-bbox 0 0 0 0.1 0.1 0.1
python slicer/slice_to_contract.py data/shapes/cylinder_r40.stl data/contracts/cylinder_r40.json
python slicer/check_contract.py data/contracts/cylinder_r40.json --expect-bbox -0.04 -0.04 0 0.04 0.04 0.08
```
`check_contract.py` needs only numpy, so it also runs in the ROS env.

## 3. Code 2: see it in RViz
```bash
env_print                      # sources ROS, activates .venv
colcon build --symlink-install --packages-select print_viz
source install/setup.zsh
ros2 launch print_viz print_viz.launch.py contract:=$HOME/robot_print_ws/data/contracts/cube_100.json
```
What to check in RViz (Fixed Frame `world`, grid cell = 0.1 m):
- **Scale**: the white bbox wireframe for the cube spans one grid cell (100 mm); the label prints the size.
  The bbox is ~96 to 99 mm tall (top layer is below the top face, layer 0 is dropped), not 100.
- **Pose**: tool axes every 20th point, red = x (path tangent), green = y (surface normal), blue = z.
  On a vertical wall z is horizontal, pointing along x cross y (not up).
- **Print vs travel**: spheres are deposit moves (blue to red by layer); yellow lines are travel moves.
- Tweak without rebuilding: `axes_stride:=5`, or `ros2 param` for alpha / sphere_scale via a node restart.

## Conventions (the contract)
- Units SI, frame `part` (= CAD frame), `world -> part` is a static transform (offset param in the node).
- Orientation quaternion (x,y,z,w) of the frame whose axes are the COLUMNS of the rotation matrix.
- `deposit` = the move arriving at this point extrudes (k > 0 in its path). k == 0 is a travel arrival.
- `segment` increments every time deposit changes. `speed` in m/s.

## Known limits / caveats
- RViz package is syntax-checked and the marker builder was run against stubbed messages here; it has NOT been run in real ROS/RViz. Expect small fixes on the first launch.
- Layer 0 lies on the bottom face and is dropped (`--keep-layer0` to keep it).
- At cube corners the point tangent is ambiguous, so the tool x-axis can point backwards there (median alignment 0.93, cylinder 1.00).
- Slicer env pins: Python 3.9, compas 1.17.9, numpy 1.23.2, scipy<1.11.

## Stage 1: reachability check with MoveIt 2 (xArm6, fake hardware)

Needs the xArm workspace from the instructions (`~/xarm_ws`, branch `jazzy`). Names used: group `xarm6`, tip `link_eef`, base frame `world`.

Terminal 1 (simulated robot + MoveIt + RViz):
```bash
env_xarm
ros2 launch xarm_moveit_config xarm6_moveit_fake.launch.py
```
Terminal 2 (our nodes; `env_print` does not need `xarm_ws` sourced):
```bash
env_print
colcon build --symlink-install --packages-select print_viz print_plan
source install/setup.zsh
ros2 launch print_plan print_plan.launch.py contract:=$HOME/robot_print_ws/data/contracts/cube_100.json max_layers:=3
```
- In the xArm RViz: Add -> By topic -> `/print_viz/planned`, `/print_viz/travel`, `/print_viz/bbox` (MarkerArray). The MotionPlanning display shows the planned trajectories from `/display_planned_path`.
- Part placement: `part_x:=0.30 part_y:=-0.05 part_z:=0.10` (metres, in the robot base frame). The xArm6 reaches about 0.7 m.
- Start with `max_layers:=3`, then raise it. Result table is logged and saved to `/tmp/print_plan_report.json`.
- `execute:=true` also runs the plans on the fake hardware (safe). Not for the real arm yet.

What the node does: for every path, travel to the first point (straight line if closer than 5 cm, otherwise IK + OMPL), then a Cartesian path through the rest. Each segment starts where the previous one ended. Per path it reports travel mode, Cartesian fraction achieved, planned time and the largest joint step between trajectory points (a large step means an IK flip or a near-singular pass).

Orientation modes (`config/xarm6.yaml`):
- `vertical` (default): tool z straight down, constant yaw. Right for planar printing with a symmetric nozzle.
- `fixed_yaw`, `contract`: use the contract z. On the cube this is tilted at corners (90th percentile 42 deg) because the slicer takes mesh normals from a coarse mesh; on the cylinder it is always vertical.

Not covered yet: joint-limit margins and true singularity measures (only the max joint step), contract speed as path speed (used only if your MoveIt exposes `max_cartesian_speed`), extruder events.

## Sampler (option 2, step 2 so far)

`src/print_plan/print_plan/sampler.py` turns a contract path into a time-indexed reference P(s(t)):
corners rounded to within `corner_d`, distance resampling, curvature speed limit, sections
(corner / straight-curved change / `section_max_len`), Ruckig timing per section. Pure Python, no ROS.

    pip install ruckig            # also added to scripts/setup_ros_env.sh
    cd src/print_plan && python3 -m pytest -q test
    python3 -m print_plan.sampler data/contracts/cube_100.json --layers 1:3 --out /tmp/refs.npz
    # parameters: --v-max --a-max --j-max --a-lat --corner-d --corner-angle-deg --section-max-len ...

Closed paths whose start sits at (or within `seam_clear` of) a corner get the start moved to the vertex
farthest from the corners (`seam_shifted` in the report). Orientation is the contract's; the vertical /
fixed-yaw modes are applied later, as in plan_node. Not yet connected to MoveIt.

## IK check of the sampled reference (option 2, step 2)

    # terminal 1 (env_xarm): ros2 launch xarm_moveit_config xarm6_moveit_fake.launch.py
    # terminal 2 (env_print):
    colcon build --symlink-install --packages-select print_plan
    ros2 launch print_plan ik_check.launch.py contract:=$HOME/robot_print_ws/data/contracts/cube_100.json max_layers:=2

Samples each path (`sampler.py`), solves seeded IK through `/compute_ik` every `ik_stride` ticks and reports IK
failures (incl. collisions), joint-limit margin, peak joint speed vs limit, branch jumps. Output:
`/tmp/print_ik_report.json`, `/tmp/print_ik_joints.npz`, preview on `/display_planned_path`.

### Seam policy (closed paths)
`seam_policy`: `nearest_prev` (default: start nearest to where the previous path ended; a corner within
`seam_corner_pref` = 5 mm of the nearest vertex wins), `guide` (nearest to `seam_guide` x y) or `keep`
(the slicer's start). Closed loops are rounded cyclically, so a corner seam is rounded like any other.
CLI: `--seam-policy nearest_prev|guide|keep  --seam-guide X Y`.

## Sliding table and mocap stand-in (first version, untested in Gazebo)

For visual-servoing work the arm has to follow a part on a moving table. Gazebo plays the motion-capture system for now:

- Run tab, Scene group, "Sliding table": choose *slides along its width* (or length), press **Write scene and use it**, restart the
  simulation. The table becomes a body on a prismatic joint (travel +-0.20 m) with a joint position controller on
  `/table/slide/cmd_pos`. A sliding table is not put in the MoveIt scene (it would be in the wrong place).
- `sim.launch.py` then also starts `table_slide` (commands the position: `slide_profile:=sine|ramp|hold`, `slide_amplitude:=0.10`,
  `slide_period:=12`, `slide_speed:=0.02`, starts 3 s after the sim) and `mocap_sim`.
- `mocap_sim` reads Gazebo's physics poses (bridged to `/gz/dynamic_pose`) and publishes what a mocap would:
  `/mocap/tool` = pose of the tool point (body `link6` plus 0.172 m along its z), `/mocap/table` = pose of the table frame (centre of
  the top). Options on the launch line: `mocap_latency:=0.02 mocap_pos_noise:=0.0005 mocap_rot_noise_deg:=0.1`. All off by default.
  A real mocap driver later publishes the same two topics.
- `print_plan.launch.py ... table_pose_topic:=/mocap/table` makes the `table` and `part` TF frames follow the table. The monitor's
  `plan` column then measures against the moving part. `plan_node` itself still plans for the start pose (open loop).

Checks, in this order (each narrows the fault):

    gz topic -l | grep slide                          # /table/slide/cmd_pos exists
    gz topic -t /table/slide/cmd_pos -m gz.msgs.Double -p 'data: 0.1'    # the table should move 10 cm
    ros2 topic echo /gz/dynamic_pose --once | grep child_frame_id        # lists link6 and table_link
    ros2 topic echo /mocap/table --once ; ros2 topic echo /mocap/tool --once
    ros2 topic hz /mocap/tool

If `mocap_sim` warns that it sees no pose for `link6` / `table_link`, it lists the names in the stream: set `tool_body` /
`table_body` (parameters of `mocap_sim`) to them. Unit tests of the logic: `cd src/print_sim && python3 -m pytest test`.

## Servo node, stage 2a (hold a point over the sliding table; untested in Gazebo)

`servo_node` reads only `/mocap/tool` and `/mocap/table`, plus joint states and the URDF for the kinematics. Desired tool point =
filtered table pose * `point_xyz` (in the table-top frame); velocity = table velocity (feedforward, switchable) + gain * error;
differential IK (damped least squares) integrated into a commanded joint position, streamed as one-point trajectories to
`/xarm6_traj_controller/joint_trajectory` at 100 Hz.

    ros2 launch print_sim sim.launch.py ...                  # the sliding table, mocap_sim, the GUI Slide box
    ros2 launch print_sim servo.launch.py feedforward:=true
    ros2 service call /servo/enable std_srvs/srv/SetBool "{data: true}"      # engage: approaches, then tracks
    ros2 service call /servo/enable std_srvs/srv/SetBool "{data: false}"     # release

Then run the table in the GUI (sine) and compare:

    ros2 param set /servo feedforward false      # and true again: the log line every 5 s gives rms / max error for each
    ros2 topic echo /servo/error                  # error vector in the world frame
    # /tmp/servo_log.csv: t, state, ff, desired, measured, error, table (plot it afterwards)

Parameters (live): `feedforward`, `gain`, `vmax`, `predict` (s, use the mocap latency), `lookahead`, `point_xyz`. The tool offset
`tool_offset_xyz` must equal mocap_sim's. The node releases itself if the commanded joints are 0.5 rad from the measured ones
and holds when mocap is older than 0.25 s. Logic tests: `cd src/print_sim && python3 -m pytest test`.

### Servo stage 2b: follow the print path on the moving table (untested in Gazebo)

With `contract` set the servo, after the approach, follows the contract's paths (sampled by print_plan's sampler, lifted travel
between paths) in the part frame carried by the table: target = `/mocap/table` * T_table_part (from bench.yaml) * path point.
Feedforward = table velocity + the path's own velocity. Progress pauses while the tracking error is above `gate` (10 mm), so
the path never runs ahead of the arm. The part's height above the table is the bench's `part_z` (the GUI standoff).

GUI: Scene -> Servo box: tick "start the servo node", tick "follow the print path ...", set the first layer / count in the Job
section, Write scene, start the simulation, run the Slide box (sine), then Engage. By hand:

    ros2 launch print_sim sim.launch.py ... servo:=true servo_contract:=<contract.json> servo_bench:=<scene>/bench.yaml servo_first_layer:=0 servo_layer_count:=1 slide_profile:=off

`/servo/state` shows `RUN 34%` / `DONE`; the log prints rms and max error while depositing, per feedforward setting;
`/tmp/servo_log.csv` adds tau, layer and deposit columns. At the end the tool holds the last point and keeps following the table.
Not done yet: the GUI deposit spheres still sit at fixed world positions (they do not move with the table).

### Plotting a servo run (simulation figure)
Copy each run's log before the next one (the servo node overwrites `/tmp/servo_log.csv` when it starts), then:

    python3 scripts/plot_servo_run.py static.csv ff_on.csv ff_off.csv --labels "Static table" "Moving, feedforward on" "Moving, feedforward off" --out fig_sim.pdf

One column per run: end-effector path in the world with the target (table) path, top view relative to the table with the designed circle and the
target position, and tracking error against time with RMS/max in the title. Only the printing part is plotted; `--all` adds the approach,
`--depositing` keeps only the deposit rows. It prints RMS/max per run.

### Recording a run from the GUI
Run tab, servo box: **"Record the run and save the results when it finishes"** (ticked by default), an optional run name and a **Save now** button.
Engage starts the recording; it saves by itself when the path finishes (`DONE`), on Release, or on a fault. In hold-one-point mode there is no end,
so press Save now. Each run goes to `data/runs/<time>_<name>/`: `servo_log.csv` (only that run's rows), `run.json` (feedforward, table motion,
sphere mode, layers, standoff, RMS and max error) and `run.png` (the figure). Make the three figure runs by naming them (e.g. static, ff_on, ff_off),
then `python3 scripts/plot_servo_run.py data/runs/*_static/servo_log.csv data/runs/*_ff_on/servo_log.csv data/runs/*_ff_off/servo_log.csv --out fig_sim.pdf`.
The servo node now flushes its log every 5 s and on Release/DONE/fault, so the saved file is complete. Rebuild print_sim after unzipping.

## External dependencies (not in this repo)
Everything of ours is in this repo. It needs these from outside:

| What | Used for | Where it lives |
|---|---|---|
| `melfa_description` | MELFA RV-4FRL URDF and STL meshes | **Included**: `src/melfa_description` holds the RV-4FRL files copied unmodified from `melfa_ros2_driver` (Apache-2.0, see its NOTICE.md). No melfa clone needed; it builds with `colcon build` |
| `xarm_description`, `xarm_controller`, `uf_ros_lib` (`xarm_ros2`, branch `jazzy`, https://github.com/xArm-Developer/xarm_ros2) | xArm6 path: its MoveIt/sim launches and meshes | `~/xarm_ws`; not needed for the MELFA in the GUI |
| ROS 2 Jazzy apt packages: `ros_gz_sim`, `ros_gz_bridge`, `gz_ros2_control`, `joint_trajectory_controller`, `joint_state_broadcaster`, `controller_manager`, `robot_state_publisher`, `rviz2`, MoveIt 2 (only for the MoveIt check) | simulation and control | `sudo apt install` or `rosdep install --from-paths src -i -y` |
| Python: `gui/requirements.txt` / `gui/requirements-ros.txt` (PySide6, pyvista, pyvistaqt, numpy, pyyaml, ruckig) | GUI, sampler | `scripts/setup_ros_env.sh` and `pip install -r` |

The GUI's imported copy of the meshes (`robots/*/meshes/`) is git-ignored: after cloning and `colcon build`, source the workspace and re-run the importer
(see gui/README.md, "MELFA RV-4FRL"). xArm: `xarm_description` is 85 MB and the xArm path also needs `xarm_controller`/`uf_ros_lib`, so it is not copied. No path in the code points outside the workspace; the only absolute paths are examples in the docs.
`print_sim/package.xml` lists the xArm and MELFA packages together, so `rosdep` wants both; drop the one you do not use if it complains.
