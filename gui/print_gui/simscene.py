"""The prepared scene as a Gazebo world: ground, table box from the bench, arm base pose, home pose. No Qt, no ROS.

Frames match the GUI and the planning scene: the world origin is the arm base, the table is the bench box
(Bench.box_pose_world), the floor is the plane of the table's underside (floor_z, never above the arm base plane).
write_scene() makes <dir>/world.sdf and <dir>/scene.json; src/print_sim/launch/sim.launch.py reads both.
"""
import dataclasses
import json
import math
import os
import shlex

from print_gui import backend, paths

DEFAULT_DIR = os.path.join(paths.WORKSPACE, "data", "sim", "current")
GROUND_SIZE = 20.0
GRAVITY = -9.81


def ground_z(bench):
    return min(0.0, float(bench.floor_z))


def _f(v):
    return "%.6f" % float(v)


TABLE_MODEL = """    <model name="work_table">
      <static>true</static>
      <pose>{cx} {cy} {cz} 0 0 {yaw}</pose>
      <link name="link">
        <collision name="collision"><geometry><box><size>{size}</size></box></geometry></collision>
        <visual name="visual">
          <geometry><box><size>{size}</size></box></geometry>
          <material><ambient>0.72 0.58 0.40 1</ambient><diffuse>0.72 0.58 0.40 1</diffuse></material>
        </visual>{sensor}
      </link>
    </model>
"""

# Debug only. Gazebo publishes gz.msgs.Contacts on CONTACT_TOPIC whenever something touches the table.
CONTACT_TOPIC = "/table/contacts"
# A table that slides along one of its own axes (mocap test): a dynamic body on a prismatic joint to the world, driven by a joint
# position controller listening on SLIDE_TOPIC (std_msgs/Float64 bridged to gz.msgs.Double by sim.launch.py). Model plugins do not
# change which default systems Gazebo loads.
SLIDE_TOPIC = "/table/slide/cmd_pos"
SLIDE_MODEL = """    <model name="work_table">
      <pose>{cx} {cy} {cz} 0 0 {yaw}</pose>
      <link name="rail">
        <inertial>
          <mass>100</mass>
          <inertia><ixx>1</ixx><iyy>1</iyy><izz>1</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
        </inertial>
      </link>
      <joint name="anchor" type="fixed">
        <parent>world</parent>
        <child>rail</child>
      </joint>
      <link name="table_link">
        <inertial>
          <mass>{mass}</mass>
          <inertia><ixx>{ixx}</ixx><iyy>{iyy}</iyy><izz>{izz}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
        </inertial>
        <collision name="collision"><geometry><box><size>{size}</size></box></geometry></collision>
        <visual name="visual">
          <geometry><box><size>{size}</size></box></geometry>
          <material><ambient>0.72 0.58 0.40 1</ambient><diffuse>0.72 0.58 0.40 1</diffuse></material>
        </visual>{sensor}
      </link>
      <joint name="slide" type="prismatic">
        <parent>rail</parent>
        <child>table_link</child>
        <axis>
          <xyz expressed_in="__model__">{axis}</xyz>
          <limit><lower>-{travel}</lower><upper>{travel}</upper></limit>
          <dynamics><damping>20</damping></dynamics>
        </axis>
      </joint>
      <plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">
        <joint_name>slide</joint_name>
        <topic>{topic}</topic>
        <p_gain>20000</p_gain>
        <i_gain>0</i_gain>
        <d_gain>1500</d_gain>
        <cmd_max>5000</cmd_max>
        <cmd_min>-5000</cmd_min>
      </plugin>
    </model>
"""
SLIDE_MASS = 50.0
SLIDE_TRAVEL = 0.20          # m, joint limit each way (the commanded amplitude has to stay inside)


def slide_dict(bench, along="width"):
    """What scene.json and the world file need to know about a sliding table."""
    if along not in ("length", "width"):
        raise ValueError("slide along 'length' or 'width'")
    return dict(along=along, axis=[1.0, 0.0, 0.0] if along == "length" else [0.0, 1.0, 0.0],
                topic=SLIDE_TOPIC, joint="slide", travel=SLIDE_TRAVEL)


CONTACT_SENSOR = """
        <sensor name="table_contact" type="contact">
          <always_on>true</always_on>
          <update_rate>50</update_rate>
          <contact><collision>collision</collision></contact>
          <topic>/table/contacts</topic>
        </sensor>"""
# With a plugin listed in the world, Gazebo no longer loads its default systems, so the needed ones are listed too.
CONTACT_PLUGINS = """    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
"""


def world_sdf(bench, gravity=False, step=0.001, table=True, contacts=False, slide=None):
    cc, _ = bench.box_pose_world()
    yaw = math.radians(bench.table_yaw_deg)
    size = "%s %s %s" % (_f(bench.table_length), _f(bench.table_width), _f(bench.table_height))
    gz = _f(ground_z(bench))
    if table and slide:
        m, (a, b2, c2) = SLIDE_MASS, (bench.table_length, bench.table_width, bench.table_height)
        table_xml = SLIDE_MODEL.format(
            cx=_f(cc[0]), cy=_f(cc[1]), cz=_f(cc[2]), yaw=_f(yaw), size=size, mass=_f(m),
            ixx=_f(m / 12.0 * (b2 ** 2 + c2 ** 2)), iyy=_f(m / 12.0 * (a ** 2 + c2 ** 2)), izz=_f(m / 12.0 * (a ** 2 + b2 ** 2)),
            sensor=CONTACT_SENSOR if contacts else "", axis=" ".join(_f(v) for v in slide["axis"]), travel=_f(slide["travel"]),
            topic=slide["topic"])
    elif table:
        table_xml = TABLE_MODEL.format(cx=_f(cc[0]), cy=_f(cc[1]), cz=_f(cc[2]), yaw=_f(yaw), size=size,
                                       sensor=CONTACT_SENSOR if contacts else "")
    else:
        table_xml = ""
    return """<?xml version="1.0"?>
<!-- generated by the print GUI (simscene.py); do not edit, press "Write scene" again -->
<sdf version="1.8">
  <world name="default">
{plugins}    <physics name="print_physics" type="ode">
      <max_step_size>{step}</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <gravity>0 0 {g}</gravity>
    <light name="sun" type="directional">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.2 -0.9</direction>
    </light>
    <model name="ground">
      <static>true</static>
      <pose>0 0 {gz} 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>{gs} {gs}</size></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>{gs} {gs}</size></plane></geometry>
          <material><ambient>0.55 0.58 0.62 1</ambient><diffuse>0.55 0.58 0.62 1</diffuse></material>
        </visual>
      </link>
    </model>
{table_model}  </world>
</sdf>
""".format(table_model=table_xml,
           plugins=CONTACT_PLUGINS if (contacts and table) else "", step=_f(step), g=_f(GRAVITY if gravity else 0.0), gz=gz, gs=_f(GROUND_SIZE), cx=_f(cc[0]), cy=_f(cc[1]),
           cz=_f(cc[2]), yaw=_f(yaw), size=size)


def scene_dict(bench, profile, q, gravity=False, slide=None):
    c, _ = bench.box_pose_world()
    names = list(profile["joint_names"])
    extra = {"slide": slide} if slide else {}
    return dict(
        version=1, frame="world = arm base", **extra,
        base=dict(xyz=[0.0, 0.0, 0.0], yaw=0.0),
        table=dict(center=[float(v) for v in c], yaw_deg=float(bench.table_yaw_deg), top_z=float(bench.top_z),
                   size=[float(bench.table_length), float(bench.table_width), float(bench.table_height)]),
        floor_z=float(bench.floor_z), ground_z=ground_z(bench), gravity=bool(gravity),
        robot=dict(name=profile["name"], joint_names=names, home=[float(q.get(n, 0.0)) for n in names],
                   dof=len(names), add_gripper=bool(profile.get("gripper_joint")),
                   gripper=({"joint": profile["gripper_joint"], "closed": float(profile.get("gripper_closed", 0.0))}
                            if profile.get("gripper_joint") else None)))


def write_scene(bench, profile, q, directory=None, gravity=False, table=True, contacts=False, slide=None):
    """slide: None, or "length" / "width" = the table slides along that table axis (mocap test). A sliding table is not put in the
    MoveIt scene as a fixed box: it would be in the wrong place as soon as the table moves."""
    slide = slide_dict(bench, slide) if (slide and table) else None
    d = os.path.abspath(directory or DEFAULT_DIR)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "world.sdf"), "w") as f:
        f.write(world_sdf(bench, gravity, table=table, contacts=contacts, slide=slide))
    with open(os.path.join(d, "scene.json"), "w") as f:
        json.dump(scene_dict(bench, profile, q, gravity, slide=slide), f, indent=2)
    # the same table and part placement for plan_node; without the table in Gazebo it is not in the MoveIt scene either
    backend.save_bench(bench if (table and not slide) else dataclasses.replace(bench, table_collision=False), os.path.join(d, "bench.yaml"))
    return d


def launch_command(directory, profile, slide=False, servo=False, servo_ff=True, servo_z=0.03, servo_path=None):
    """The Run tab command that starts Gazebo with this scene: print_sim sim.launch.py for the xArm, rv4frl_sim.launch.py for the MELFA
    RV-4FRL; both take the same sliding-table and servo arguments."""
    if "rv4frl" in str(profile.get("name", "")).lower():
        cmd = "ros2 launch print_sim rv4frl_sim.launch.py mode:=gazebo scene:=%s" % shlex.quote(directory)
    else:
        cmd = "ros2 launch print_sim sim.launch.py scene:=%s dof:=%d add_gripper:=%s" % (
            shlex.quote(directory), len(profile["joint_names"]), "true" if profile.get("gripper_joint") else "false")
    if slide:
        cmd += " slide_profile:=off"
        if servo:
            cmd += " servo:=true servo_feedforward:=%s servo_point_z:=%g" % ("true" if servo_ff else "false", servo_z)
            if servo_path:   # (contract json, first layer, layer count): follow the print path instead of holding one point
                cmd += " servo_contract:=%s servo_bench:=%s servo_first_layer:=%d servo_layer_count:=%d" % (
                    shlex.quote(servo_path[0]), shlex.quote(os.path.join(directory, "bench.yaml")), servo_path[1], servo_path[2])
    return cmd   # a sliding table is driven from the GUI, not by the table_slide node


def trajectory_duration(current, target, speed=0.4, minimum=3.0):
    """Seconds for a joint move at the given rad/s limit on the slowest joint (never below the minimum)."""
    worst = max([abs(target[k] - current.get(k, 0.0)) for k in target] or [0.0])
    return max(minimum, worst / speed)


def plan_command(scene_dir, contract_path, first_layer=0, n_layers=0, execute=True):
    """MoveIt run of the print: plan_node (+ the print_viz scene markers) against the move_group that print_sim started."""
    return ("ros2 launch print_plan print_plan.launch.py contract:=%s bench:=%s execute:=%s start_layer:=%d max_layers:=%d "
            "close_gripper:=true use_sim_time:=true" % (shlex.quote(contract_path), shlex.quote(os.path.join(scene_dir, "bench.yaml")),
                                                       "true" if execute else "false", first_layer, n_layers))
