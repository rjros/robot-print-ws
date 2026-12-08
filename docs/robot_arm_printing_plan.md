# Robot Arm 3D Printing: Project Plan

Status: updated 2026-12-08. GUI at **beta 0.1** (features frozen; bug fixes only until the review below).
Scope: mesh to oriented waypoints to robot control, validated in simulation first (arm on a rail), with pose-feedback and vision-based correction experiments. A GUI (print_gui) now prepares, checks and runs a print on a chosen arm, table and part.

Contents: 1 Goal, 2 Decisions, 3 Architecture, 4 Modules, 5 Simulation plan, 6 Metrics, 7 Environment, 8 Milestones, 9 Risks, **10 GUI (beta 0.1)**, **11 ISARC 2027 figures**, **12 Pending review**, 13 References.

---

## 1. Goal

Show that a robot arm on a moving base (modelled first as a linear rail) can follow a printing trajectory in the world frame even when the base moves in a way the planner does not know about.

Secondary goals:
- A modular pipeline where the waypoint generator can be swapped without touching robot control.
- A reproducible simulation of mocap-style tracking, with controllable noise and disturbances.

---

## 2. Decisions so far

| Topic | Decision |
|---|---|
| Input | CAD or mesh (STL first; STEP converted to a mesh later) |
| G-code | Not required. Go straight to oriented waypoints. G-code carries no tool orientation. |
| Waypoint generator | COMPAS Slicer (PrintPoints exported as JSON). Custom slicer is the fallback. |
| Planner | MoveIt 2, used as a planner only. Execution is routed separately. |
| Execution | MoveIt executor or a third-party controller (joints, velocities). |
| Base / rail | Real joint in the Gazebo model, **not communicated to the planner**. |
| Development order | Ubuntu 24 / ROS 2 Jazzy first, then port to Humble (Ubuntu 22) in Docker. |
| Visualization | RViz spheres first. Rhino/Grasshopper on the Windows PC is optional, for inspection only. |
| GUI toolkit | Qt (PySide6) with an embedded PyVista view for the proof of concept; a browser rewrite later, so state and backend stay Qt-free. |
| GUI order | Arm profile first (with its tool), then work surface, then part, then checks, then run. |
| Quick check | In the GUI, no ROS: IK reach plus a capsule collision estimate. Green fine, red not reachable, purple reachable but colliding. |
| Full check | MoveIt `/compute_ik` with collisions (print_plan `ik_check`), launched and read by the GUI. |
| Start pose | Every check starts from the home pose selected in Setup, not from wherever the simulated arm is. |
| Arms | Each arm is a folder `robots/<name>/` (URDF + profile.yaml); xArm6 first, MELFA RV-4FRL next, CREWBO later. |
| Setup files | One YAML holds arm, pose, tool, table, placement, part and slicer settings (`data/setups/`). |

---

## 3. Architecture

```
mesh (STL)
   |
[Waypoint generator]  COMPAS Slicer / custom / G-code parser
   |
 contract file (JSON): poses + mode + speed + segment indices
   |
[Robot control module]
   |-- segmenter (print vs travel, per layer / patch)
   |-- correction layer (compares true tip with plan, shifts upcoming waypoints)
   |-- MoveIt 2 planning (LIN for print, free-space for travel)
   |-- execution router (MoveIt executor or third-party controller)
   |-- extruder events (separate stream tied to trajectory time)
   |
[Simulation: Gazebo + ros2_control]
   |-- arm (known to MoveIt) on rail (unknown to MoveIt)
   |
[Verification]  true tip pose vs plan, logged per layer
```

---

## 4. Modules

### 4.1 Waypoint generator
- Input: mesh, layer height, slicing parameters (planar or non-planar).
- Output: layers, paths, and PrintPoints.
- Each PrintPoint holds position, orientation frame, mesh normal, up vector, layer height, velocity, extruder toggle, wait time, blend radius.
- Wrapped by one adapter that converts PrintPoints to the contract. COMPAS field names must not leak into the ROS code.

### 4.2 Contract (generator to robot control)
Per waypoint:
- Pose in a named part frame, SI units (metres, quaternion).
- Mode: print or travel.
- Speed, optional wait time.
- Layer index and segment (or patch) index.
- Metadata: units, source tool, version, frame name.

Open: file (JSON or YAML) first; topic or action later if live replanning is needed.

### 4.3 Robot control
- Split the waypoint list into segments at toggle changes.
- Print segments: Cartesian / LIN planning at print speed, extruder on.
- Travel segments: free-space planning, extruder off, optional lift.
- Convert path speed (mm/s) to the time scaling MoveIt uses.
- Keep extruder on/off events in a separate stream indexed by waypoint, mapped to trajectory times after planning.
- Planned trajectories (the setpoints) are generated at planning time and logged for comparison.

### 4.4 Correction layer (above MoveIt)
MoveIt is plan-then-execute and will not react to base motion mid-trajectory. The correction layer therefore:
- reads the measured tip pose,
- estimates the offset from the planned path,
- shifts upcoming waypoints before they are planned.

Start with segment-rate correction. Consider MoveIt Servo, or a custom controller in ros2_control, only if logged error shows it is needed.

### 4.5 Visualization
- RViz sphere-list markers, one marker per layer.
- Planned path: semi-transparent spheres. Deposited path: solid spheres placed where the tip actually is while printing.
- Optional colour by layer or by position error.

---

## 5. Simulation plan

### 5.1 Model setup
- Gazebo model: arm plus a prismatic rail joint, driven through ros2_control.
- MoveIt model: arm only, fixed nominal base. Same links, limits and tool offset as in the Gazebo model, ideally generated from one source with an include-rail flag.
- One publisher per tf frame. True (moving) frames come from Gazebo only.

### 5.2 Feedback stages
1. **FK feedback, no noise.** Baseline. FK and Gazebo truth should agree (check timestamp alignment).
2. **FK feedback with measurement noise.** Noisy joint-state relay.
3. **Direct tip tracking.** Gazebo true pose, optionally through a mocap emulator.
4. **Camera-based.** Marker detection, then position-based, then image-based visual servoing.

### 5.3 Disturbances
- Rail displacement the planner does not know about: step, ramp, small sinusoid. This is the main experiment because the error is known exactly.
- Actuation noise on the command path.
- Measurement noise on the joint-state relay.
- Optional: custom gz_ros2_control plugin for noise inside the controller loop.
- Remember that white Gaussian noise is not vibration. Add filtered or sinusoidal components.

### 5.4 Mocap emulator (measurement side)
Reads true pose, then applies: position noise, orientation noise on the marker-cluster pose before applying the flange-to-tip offset, a mocap update rate, latency, dropouts, and constant biases (frame calibration, tip offset). Publishes on a mocap-style topic that the controller uses instead of ground truth. Truth is logged separately.

### 5.5 Rail experiment levels
1. Rail locked: reference tracking error.
2. Stepped stations: move, stop, print a patch, check path continuity.
3. Continuous rail motion with known speed.
4. Continuous motion with unknown or noisy position: the main case.

### 5.6 Visual servoing (later)
- Camera mounted on the tool; AprilTag-style markers fixed on the part.
- Features: marker corner pixels. Desired features come from the waypoint pose.
- Control law drives the feature error to zero via the interaction matrix; commands go through a velocity interface (MoveIt Servo is one option).
- Combine with waypoints as feedforward for path following.
- Tests: still versus moving base, camera noise and latency, wrong hand-eye calibration, occlusion by the print head.
- Expected result: unaffected by base error, because it only sees the markers on the part.

---

## 6. Metrics
- Tip error against the planned path in the world frame, per layer, computed against Gazebo truth every time.
- Error versus rail speed and rail displacement.
- Gap between what the controller measured and the true pose (how far the measurement can be trusted).
- Correction convergence: does the estimated offset converge to the commanded displacement?
- Error behaviour at station transitions.

---

## 7. Environment

### 7.1 Slicer environment (conda)
Pinned in `environment.yml` (work in progress):
- Python 3.9
- compas 1.17.9 (compas 2.x breaks the API)
- numpy below 1.27, scipy below 1.11
- networkx, progressbar2 3.53, pyclipper 1.2.0
- compas_slicer 0.7.0 via pip
- compas_view2, matplotlib

Known issues:
- Optional dependencies: compas_cgal and igl. The examples call a path-simplification step that needs igl; comment it out if igl is not installed.
- Example scripts using compas_viewers need adapting to compas_view2.
- Use `python -m pip` inside the env if `which pip` points to the system pip.
- Run examples from the repo tag that matches the installed version.

### 7.2 Rhino (optional, Windows)
- Grasshopper is built into Rhino. The COMPAS components must be installed on the Windows side with a matching conda environment and the compas_rhino installer.
- On Windows, use a Python 3.9 conda environment; building numpy from source under Python 3.12 failed.
- Treat as a viewer for the JSON output only.

### 7.3 ROS and simulation
- Develop on Ubuntu 24 with ROS 2 Jazzy and Gazebo Harmonic.
- Port to Humble in Docker. Per the gz_ros2_control table, Humble pairs with Fortress via apt; Humble with Harmonic needs a source build.
- Keep code distro-agnostic (no hardcoded `/opt/ros/<distro>` paths).
- Only the robot control module needs to run in the Humble container.

---

## 8. Milestones

1. Slicer environment working; example runs; `printpoints.json` inspected.
2. Check what the slicer actually provides: travel points, infill, extruder toggle behaviour.
3. Write the contract spec and the adapter; test with a trivial generated path.
4. Bridge node and RViz spheres (planned path).
5. MoveIt 2 planning with segmentation; log planned trajectories.
6. Gazebo model with rail; baseline run with rail locked.
7. Rail disturbance experiments with FK feedback, then true-pose feedback.
8. Mocap emulator and degradation sweeps.
9. Visual servoing prototype.
10. Humble and Docker port.

Suggested weekend scope: milestones 1 to 4.

Status (2026-12-08): milestones 1 to 4 are covered by the slicer adapter, the contract and the viewer; the GUI (section 10) sits on top of them. Milestones 5 to 9 follow the workspace README: the sampler, IK check, sliding table and servo nodes exist, and the Gazebo parts were untested when last written. Milestone 10 not started.

---

## 9. Risks and open questions

- COMPAS Slicer is effectively frozen on compas 1.x and may need a custom replacement. Reduce the risk by keeping the contract independent.
- Does the slicer provide infill and explicit travel moves, or only shell contours with a toggle? Check `post_processing` and `print_organization` in the repo.
- Mapping the PrintPoint velocity to MoveIt time scaling.
- Extruder synchronization: where the extrusion events live and how they are timed.
- Whether segment-rate correction is smooth enough, or whether Servo or a custom controller is needed.
- Mismatch between the MoveIt and Gazebo models.
- MoveIt collision checking will be slightly wrong because it does not know the base moved.
- Whether MoveIt cleanly ignores the rail joint in the published joint states.
- Mocap rate and latency limits on how tightly any correction can track.
- Construction-scale material (cure time, bead behaviour) is not handled by the slicer; it needs its own layer logic.

---

## 10. GUI (beta 0.1)

Workspace: `robot_print_ws/gui` (PySide6 + pyvista). Start it from the workspace as described in `gui/README.md`; 90 automated tests pass (GUI logic, collision engine, report reader, setup files). The images below are real screenshots of the window, taken with the **placeholder arm** (`demo_arm`, not an xArm), so they show how the tool works, not results for a real arm.

![GUI structure](images/00_gui_architecture.png)

*Figure 10.1. Structure: four tabs write into one observer state; the 3D view and the engines read it. Slicing and ROS run as separate processes.*

### 10.1 What it does

| Tab | Function |
|---|---|
| Setup | Pick an arm (import from the xArm description, a running simulation or a URDF), set tool and collision model (link, tool body, nozzle, required clearance), set the home pose with sliders or suggested poses, define the work table. |
| Part | STL from file or a primitive (box, cylinder, regular polygon prism) with live preview, placement (x, y, yaw, raise) with fit check on the table, slicing to a contract, Clear table. |
| Checks | Quick (in the GUI) or Full (MoveIt) check with colours, per-layer table, slider through the points, Next problem, Arm to home, collision shapes. |
| Run | Scene for Gazebo, print in Gazebo (motion test, MoveIt), monitor. |
| Menu | Setup file: save and load the whole setup. |

![Setup tab with the demo arm, table and a sliced part](images/01_overview_setup.png)

*Figure 10.2. Setup tab: arm (placeholder), tool and collision model, home pose sliders; the table is orange and see-through with a dark outline, the print area is green; the part shows its layers by colour.*

![Part tab](images/02_part_tab.png)

*Figure 10.3. Part tab: shape selection, slicing settings, primitive parts and placement.*

### 10.2 Checks

The quick check solves IK along every sampled path point (damped least squares, tool vertical, joint limits, branch jumps) and, if enabled, tests capsules along the arm links, the tool body and the nozzle against the table and the layers printed below the point.

![Quick check, default placement](images/03_checks_default.png)

*Figure 10.4. Quick check: every point is reachable but the placeholder arm's links and tool collide with the table and the printed part (purple).*

![Collision shapes](images/04_checks_shapes.png)

*Figure 10.5. Collision shapes switched on: the capsules the quick check uses for the arm.*

![Check at another placement](images/05_checks_collision_placement.png)

*Figure 10.6. The same part moved toward the arm: some points become not reachable (red) and some still collide (purple). This is the comparison used for the ISARC check figure.*

The full check runs `ros2 launch print_plan ik_check.launch.py` against a running simulation with MoveIt (terminal 1: the arm's launch, with the gripper arguments if it has a gripper; terminal 2: the check, or the GUI button). The IK is seeded from the selected start pose. The GUI reads `/tmp/print_ik_report.json` and `/tmp/print_ik_joints.npz` and colours the points the same way (a point MoveIt rejects but kinematic IK reaches is shown as "blocked", purple).

### 10.3 View controls

A small generic arm, table and part model in the corner turns with the camera; clicking a face, an edge or a corner of its box sets the view, with a highlight on hover. Front, Back, Left, Right, Top, Iso buttons and an Orthographic switch sit above the view.

![View widget](images/06_view_widget.png)

*Figure 10.7. View widget at Iso, Front, Top and Right.*

### 10.4 Verification status

| Part | Status |
|---|---|
| Quick check, collision shapes, primitives, setup files, view widget | Tested in the GUI and with automated tests (placeholder arm; xArm6 and MELFA profiles are on the user's machine). |
| Report reader (Full check) | Tested with a made-up ros2 and a made-up report; **not yet run against real MoveIt**. |
| MELFA RV-4FRL | Visible in the GUI; MoveIt launch, tip link and print_plan profile still to be written. |
| Gazebo run, servo on the sliding table | Per the workspace README, untested in Gazebo at the time of writing. |
| CREWBO | Not connected yet. |

---

## 11. ISARC 2027 figures

Paper: robot-arm printing for construction, visual feedback on CREWBO; a section "Software evaluation environment" was added with two placeholder figures. Full paper deadline: 10 December 2026.

| Figure in the paper | Source | State |
|---|---|---|
| Pipeline diagram (CAD to trajectories) | `images/00b_pipeline.png` (from `fig_pipeline.pdf`) | Done (a diagram). |
| Check tab at two placements: (a) collision and fail, (b) all layers pass | Figures 10.4 and 10.6 show the method; the paper needs the **real arm** (xArm6 or MELFA) with a placement that fails and one that passes | To take: select the real arm, pick two placements, screenshot. A Save image button (white background, no corner widget) would help. |
| Simulated cylinder: static table, moving table with and without feedforward | Needs runs in Gazebo | To run, then plot from the logs. |

---

## 12. Pending review

Things decided quickly while building the beta that deserve a look before the GUI is extended. Each has the code location, what was chosen, and the doubt.

| # | Decision | Where | Doubt / alternative |
|---|---|---|---|
| 1 | Quick collision uses **capsules along the segments between joint origins**, one radius for all links, not the link meshes. | `collision.py` (`ArmShapes`) | Rough for real link shapes (offsets, wrists). Alternative: URDF collision meshes with python-fcl, or rely on MoveIt only. Decide whether the quick check is an estimate or a gate. |
| 2 | Printed part = **boxes from the deposit points of the layers below** the current layer (xy half-size bead width/2 + cell/2, z half layer height). | `collision.py` (`printed_cloud`, `box_clearance`) | Ignores the layer being printed and its neighbours at the same height; box size is a guess; cost grows with the part. |
| 3 | Required clearance 0.5 mm; link radius 60 mm, tool body 40 mm, nozzle 8 x 50 mm are **defaults**, not measured. | `profiles.py` (`TOOL_DEFAULTS`) | Each real arm and extruder needs its own numbers. Self-collision, extruder hardware and the simulation gripper fingers are **not modelled**. |
| 4 | **Tool model lives in the arm profile.** The tip link sets the IK target; nozzle and body numbers only affect collision. | `profiles.py`, `state.py` | A plan made for one tool can be checked with another (useful for revisions, but easy to misread). Should the tool be stored in the setup file or the contract too? |
| 5 | IK is **damped least squares**, incremental, with joint limits and a branch-jump threshold. "Not reachable" means this solver failed, not that no solution exists. | `reach.py` | Local solver, seed dependent. Compare with MoveIt on the same points. |
| 6 | **Start pose = the pose selected in Setup**, seeding the quick check, the MoveIt IK (`seed_joints`) and Arm to home. The Run tab scene and simulation start still use the **saved** home. | `state.py` (`start`), `ik_check_node.py` | Two notions of home. Should the simulation start from the selected pose too? |
| 7 | MoveIt check is **launched by the GUI and stopped when it sees "wrote /tmp/print_ik_report.json"** in the output; the launch never exits by itself. | `fullcheck.py`, `ChecksTab._full_poll` | Relies on a log string and a process-group kill. A cleaner exit in `ik_check_node` (or a result topic) would be sturdier. |
| 8 | The report has no point positions, so the GUI **re-runs the sampler** (ruckig, ROS-free) with the report's parameters and stride, then classifies failed points by kinematic IK ("blocked" vs "not reachable"). | `fullcheck.py` (`FullLoader`) | Depends on both sides producing identical samples; "blocked" is a heuristic. Better: write positions into the report. |
| 9 | `ik_check_node` fallback **joint limits are xArm6-specific**; other arms need a print_plan profile yaml (`print_plan_profile`) and `moveit_launch` / `moveit_gripper_args` in `profile.yaml`. | `ik_check_node.py`, `fullcheck.py` | Per-arm configuration is manual (MELFA first). |
| 10 | The gripper is a **simulation stand-in for the extruder** (closed; fingertips = nozzle); the commands add the gripper args only when the profile has a gripper joint. Focus is on the no-gripper case. | `profiles.py`, `fullcheck.py` | Decide how a real extruder is described (a tool link in the URDF?). |
| 11 | Primitive parts are **convex prisms over an outline** (box, cylinder, regular polygon); STL in mm, base on z = 0, bounding box centred on the placement point. | `primitives.py` | No irregular polygons or holes; yaw and raise are set in Placement. |
| 12 | Setup file stores **relative paths inside the workspace**, check results are not stored; the bench for the checks is written to `data/benches/bench_gui_current.yaml` on every run. | `setupfile.py`, `ChecksTab._full_options` | Overwriting one bench file hides which setup produced a result; consider writing it next to the report. |
| 13 | All state is in one observer (`AppState`); views redraw on string events (`"part"`, `"robot"`, `"start"`...). | `state.py` | String events are easy to get wrong; consider typed events before the browser rewrite. |
| 14 | `main_window.py` is one file of about 2,500 lines. | `main_window.py` | Split by tab before adding features. |
| 15 | GUI process imports ROS only in the Run tab (`RosLink`, when `rclpy` is available); everything else is ROS-free. | `roslink.py` | Keeps the browser rewrite cheap, but check that nothing else needs rclpy later. |
| 16 | Visual choices: orange see-through table with dark outline, generic arm-and-table view widget, purple for "reachable but collides". | `main_window.py`, `viewcube.py` | Purely cosmetic; colour-blind check for green / red / purple. |

Open items from earlier: overlaps between the Setup bench hint and the Prepare command; the Run tab still says "no collision check" in one label; a garbled sentence in sections 4.1 / 5.1 of the ISARC draft.

---

## 13. References found

Robot arm printing from G-code and CAD:
- Nycz et al., Control system framework for G-code-based 3D printing paths on a multi-DOF robotic arm (ORNL, SFF 2018): https://www.osti.gov/biblio/1471902
- Mitropoulou, Bernhard, Dillenburger, Nonplanar 3D printing of bifurcating forms (2022): https://pmc.ncbi.nlm.nih.gov/articles/PMC9586246
- Geuy et al., Path planning for non-planar robotic additive manufacturing (SFF 2023): https://utw10945.utweb.utexas.edu/sites/default/files/2023/066%20PathPlanningforNonPlanarRoboticAdditiveManufacturing.pdf
- Review of geometry representation and processing for robot-based AM (2022): https://iris.unimore.it/bitstream/11380/1295471/1/2022%20-%20IJAMT%20A%20review%20of%20geometry%20representation%20and%20processing%20methods%20for%20multiaxial%20robot-based%20AM.pdf
- Review of cooperative robotic AM: https://arxiv.org/html/2408.04827v1

Alternative or related tools:
- ROS-Industrial, open framework for additive manufacturing (RAM): https://rosindustrial.org/news/tag/Additive
- Pyrobopath: https://pypi.org/project/pyrobopath/
- FullControl: https://pypi.org/project/fullcontrol/
- CRM Suite (ROS 2 cooperative AM): https://github.com/CRM-Suite
- Texas Engineering ROS 2 printing report: https://jbliv.github.io/assets/KFinalReport.pdf

Construction printing formats and workflows:
- KIT, BIM to printable models: https://publikationen.bibliothek.kit.edu/1000165445/151832764
- TUM, robot control for concrete printing: https://mediatum.ub.tum.de/doc/1719838/1719838.pdf
- Witteveen+Bos Robot plugin: https://shaunwu25.github.io/2019/06/15/6-Axis-Gantry-Robot.html

Visual servoing and feedback:
- Doosan ROS 2 visual servoing example: https://manual.doosanrobotics.com/en/ros/2.00/Publish/visual-servoing
- visp_tk (ViSP for ROS 2): https://github.com/lagadic/visp_tk
- UTS, visual feedback loops for robot AM: https://opus.cloud1.lib.uts.edu.au/bitstream/10453/132032/1/TowardsVisualFeedbackLoops.pdf
- Defect mitigation with ROS 2 and a camera: https://arxiv.org/pdf/2510.24994

Simulation:
- gz_ros2_control documentation: https://control.ros.org/jazzy/doc/gz_ros2_control/doc/index.html
- Gazebo Sensors (noise models): https://gazebosim.org/libs/sensors

COMPAS:
- compas_slicer: https://github.com/compas-dev/compas_slicer
- Docs: https://compas.dev/compas_slicer/latest/
