import json
import xml.etree.ElementTree as ET

from print_gui import profiles, simscene
from print_viz.bench import Bench


def prof():
    return dict(name="xarm6", joint_names=["joint%d" % i for i in range(1, 7)], gripper_joint=None)


def test_world_matches_bench_box():
    b = Bench(table_length=0.5, table_width=0.4, table_height=0.1, table_x=0.5, table_y=0.1, table_yaw_deg=90.0)
    root = ET.fromstring(simscene.world_sdf(b))
    tbl = [m for m in root.iter("model") if m.get("name") == "work_table"][0]
    x, y, z, _, _, yaw = [float(v) for v in tbl.find("pose").text.split()]
    c, _q = b.box_pose_world()
    assert (x, y, z) == (round(c[0], 6), round(c[1], 6), round(c[2], 6)) and abs(yaw - 1.570796) < 1e-5
    assert z == 0.05 and [float(v) for v in tbl.find(".//box/size").text.split()] == [0.5, 0.4, 0.1]
    assert tbl.find("static").text == "true"


def test_gravity_and_ground():
    b = Bench(floor_z=-0.05)
    assert ET.fromstring(simscene.world_sdf(b)).find("world/gravity").text == "0 0 0.000000"
    assert ET.fromstring(simscene.world_sdf(b, gravity=True)).find("world/gravity").text == "0 0 -9.810000"
    assert simscene.ground_z(b) == -0.05 and simscene.ground_z(Bench(floor_z=0.2)) == 0.0


def test_write_scene_and_command(tmp_path):
    b = Bench()
    q = {"joint1": 0.1, "joint2": -0.5}
    d = simscene.write_scene(b, prof(), q, str(tmp_path / "s"))
    sc = json.load(open(d + "/scene.json"))
    assert sc["base"]["xyz"] == [0.0, 0.0, 0.0] and sc["robot"]["dof"] == 6 and sc["robot"]["home"][:2] == [0.1, -0.5]
    assert sc["table"]["top_z"] == b.top_z and sc["gravity"] is False
    ET.parse(d + "/world.sdf")
    cmd = simscene.launch_command(d, prof())
    assert "scene:=" + d in cmd
    assert "dof:=6" in cmd and "add_gripper:=false" in cmd
    p = prof()
    p["gripper_joint"] = "drive_joint"
    assert "add_gripper:=true" in simscene.launch_command(d, p)


def test_trajectory_duration():
    assert simscene.trajectory_duration({}, {"a": 0.1}) == 3.0
    assert abs(simscene.trajectory_duration({"a": 0.0}, {"a": 2.0}) - 5.0) < 1e-9


def test_gripper_in_scene(tmp_path):
    p = prof()
    p.update(gripper_joint="drive_joint", gripper_closed=0.85)
    sc = simscene.scene_dict(Bench(), p, {})
    assert sc["robot"]["gripper"] == {"joint": "drive_joint", "closed": 0.85} and sc["robot"]["add_gripper"] is True
    assert simscene.scene_dict(Bench(), prof(), {})["robot"]["gripper"] is None


def test_launch_and_plan_commands_quote_paths_with_spaces():
    import shlex
    prof = {"name": "rv4frl", "joint_names": list("abcdef")}
    cmd = simscene.launch_command("/data/sim/current", prof, slide=True, servo=True, servo_path=("/data/contracts/vase (1)_x1.9.json", 0, 22))
    assert "servo_contract:='/data/contracts/vase (1)_x1.9.json'" in cmd
    assert "servo_contract:=/data/contracts/vase (1)_x1.9.json" in shlex.split(cmd)
    assert "scene:=/data/sim/current " in cmd                      # plain paths stay unquoted
    plan = simscene.plan_command("/data/sim/my scene", "/data/c/a (1).json")
    assert "contract:=/data/c/a (1).json" in shlex.split(plan) and "bench:=/data/sim/my scene/bench.yaml" in shlex.split(plan)
