import os

import numpy as np

from print_gui import deposit, paths
from print_viz.bench import Bench
from print_viz.contract import load_contract

C = load_contract(os.path.join(paths.CONTRACTS, "cube_100.json"))
T = Bench().T_world_part(*C.bbox())


def test_spheres_follow_the_deposit_points_only():
    tr = deposit.DepositTracker(C, T, first_layer=0, n_layers=1, spacing=0.004)
    idx = np.where((C.layer == C.layers()[0]) & C.deposit)[0]
    world = (T[:3, :3] @ C.position[idx].T).T + T[:3, 3]
    drops = [tr.update(p) for p in world]
    n = sum(d is not None for d in drops)
    assert 10 < n < len(idx) and n == tr.n
    pts = np.array([d[0] for d in drops if d is not None])
    assert np.all(np.linalg.norm(np.diff(pts, axis=0), axis=1) >= 0.004 - 1e-9)
    # far above the part (travel): nothing
    tr2 = deposit.DepositTracker(C, T, n_layers=1)
    assert tr2.update(world[0] + [0, 0, 0.05]) is None and tr2.n == 0
    # a point 3 mm off the path still counts, 25 mm off does not but is counted as error
    tr3 = deposit.DepositTracker(C, T, n_layers=1)
    assert tr3.update(world[5] + [0.003, 0, 0]) is not None
    assert tr3.update(world[5] + [0.0, 0.025, 0]) is None and tr3.stats()[2] >= 1


def test_layer_selection_and_colour():
    tr = deposit.DepositTracker(C, T, first_layer=1, n_layers=1)
    assert set(np.unique(tr.layer)) == {C.layers()[1]}
    assert len(tr.colour(C.layers()[1])) == 3


def test_markers_use_native_transport_when_given():
    from print_gui import gzmarkers

    class Fake:
        def __init__(self):
            self.calls = []

        def call(self, service, reqtype, text, reptype, timeout_ms=3000):
            self.calls.append((service, reqtype, reptype, text.count("marker {")))
            return True, ""

    f = Fake()
    m = gzmarkers.GzMarkers(native=f)
    assert m.available and m.backend == "python transport"
    ok = m._call("/marker_array", "gz.msgs.Marker_V", gzmarkers.marker_text([(1, (0, 0, 0), (1, 0, 0)), (2, (0, 0, 0), (1, 0, 0))]),
                 "gz.msgs.Boolean")
    assert ok and f.calls == [("/marker_array", "gz.msgs.Marker_V", "gz.msgs.Boolean", 2)]


def test_markers_report_native_failure():
    from print_gui import gzmarkers

    class Bad:
        def call(self, *a, **k):
            return False, "no answer within 3000 ms"

    m = gzmarkers.GzMarkers(native=Bad())
    assert not m._call("/marker", "gz.msgs.Marker", "action: DELETE_ALL", "gz.msgs.Empty")
    assert m.errors == 1 and "no answer" in m.last_error


def test_world_contact_sensor_is_opt_in():
    from print_gui import simscene
    from print_gui.state import AppState
    b = AppState().bench
    off, on = simscene.world_sdf(b), simscene.world_sdf(b, contacts=True)
    assert "contact" not in off and "gz-sim-contact-system" not in off
    assert "gz-sim-contact-system" in on and "/table/contacts" in on and "gz-sim-physics-system" in on
    assert "gz-sim-contact-system" not in simscene.world_sdf(b, table=False, contacts=True)


def test_world_with_sliding_table():
    import json
    import tempfile
    import xml.etree.ElementTree as ET
    from print_gui import simscene
    from print_gui.state import AppState
    b = AppState().bench
    sdf = simscene.world_sdf(b, slide=simscene.slide_dict(b, "width"))
    root = ET.fromstring(sdf)                                  # well-formed
    model = [m for m in root.iter("model") if m.get("name") == "work_table"][0]
    assert model.find("static") is None and {l.get("name") for l in model.findall("link")} == {"rail", "table_link"}
    j = [j for j in model.findall("joint") if j.get("name") == "slide"][0]
    assert j.get("type") == "prismatic" and j.find("parent").text == "rail"
    assert [float(v) for v in j.find("axis/xyz").text.split()] == [0.0, 1.0, 0.0]  # width = the table's y axis
    assert "JointPositionController" in sdf and simscene.SLIDE_TOPIC in sdf
    assert "gz-sim-contact-system" not in sdf                  # no world-level plugins: defaults stay
    assert simscene.slide_dict(b, "length")["axis"] == [1.0, 0.0, 0.0]
    d = tempfile.mkdtemp()
    prof = dict(name="x", joint_names=["j"], home=[0.0])
    simscene.write_scene(b, prof, {}, directory=d, slide="width")
    scene = json.load(open(d + "/scene.json"))
    assert scene["slide"]["topic"] == simscene.SLIDE_TOPIC
    assert "table_collision: false" in open(d + "/bench.yaml").read().lower()
    simscene.write_scene(b, prof, {}, directory=d)
    assert "slide" not in json.load(open(d + "/scene.json"))


def test_slide_driver():
    import math
    from print_gui import slidectl

    class Msg:
        data = 0.0

    class Pub:
        def __init__(self):
            self.sent = []

        def publish(self, m):
            self.sent.append(m.data)

    class Tr:
        msg_type = Msg

        def __init__(self):
            self.p = Pub()

        def advertise(self, topic, t):
            return self.p

    tr = Tr()
    d = slidectl.SlideDriver(transport=tr)
    assert d.ok and slidectl.profile_value(0, "sine", 0.1, 12, 0.02) == 0.0
    assert abs(slidectl.profile_value(3, "sine", 0.1, 12, 0.02) - 0.1) < 1e-9
    d.start(100.0, "sine", 0.5, 12, 0.02)                    # amplitude clipped to the joint travel
    assert abs(d.tick(103.0) - 0.20) < 1e-9
    d.stop()
    assert abs(d.tick(105.0) - 0.20) < 1e-9                  # stopping holds the last position
    d.set_jog(-0.05)
    assert d.tick(106.0) == -0.05 and tr.p.sent[-1] == -0.05
    d2 = slidectl.SlideDriver(transport=object())             # no advertise: reported, no crash
    assert not d2.ok and d2.error and d2.tick(0.0) is None
    assert "slide_profile:=off" in simscene_cmd()


def simscene_cmd():
    from print_gui import simscene
    return simscene.launch_command("/x", {"joint_names": list("abcdef")}, slide=True)


def test_launch_command_servo():
    from print_gui import simscene
    p = {"joint_names": list("abcdef")}
    c = simscene.launch_command("/x", p, slide=True, servo=True, servo_ff=False, servo_z=0.02)
    assert "slide_profile:=off" in c and "servo:=true" in c and "servo_feedforward:=false" in c and "servo_point_z:=0.02" in c
    assert "servo" not in simscene.launch_command("/x", p, slide=False, servo=True)


def test_launch_command_servo_path():
    from print_gui import simscene
    c = simscene.launch_command("/s", {"joint_names": list("abcdef")}, slide=True, servo=True, servo_path=("/c.json", 2, 3))
    assert "servo_contract:=/c.json" in c and "servo_bench:=/s/bench.yaml" in c and "servo_first_layer:=2" in c \
        and "servo_layer_count:=3" in c


def test_markers_follow_the_table():
    from print_gui import gzmarkers

    class Fake:
        def __init__(self):
            self.calls = []

        def call(self, service, reqtype, text, reptype, timeout_ms=3000):
            self.calls.append(text)
            return True, ""

    f = Fake()
    m = gzmarkers.GzMarkers(native=f, period=0.01)
    m.refresh_period = 0.0
    m.add((0.10, 0.0, 0.2))
    m.add((0.12, 0.0, 0.2))
    assert not m.shift((0.0, 0.0, 0.0))                    # below the threshold: nothing to re-send
    assert m.shift((0.0, 0.05, 0.0))
    import time
    for _ in range(100):
        if m.refreshes:
            break
        time.sleep(0.02)
    m.stop()
    assert m.refreshes >= 1
    last = f.calls[-1]
    assert "y: 0.05000" in last and "x: 0.10000" in last and "x: 0.12000" in last
    assert m.items[1][0] == (0.10, 0.0, 0.2)               # kept in the table frame
    m.clear()
    assert not m.items


def test_inactive_drops_nothing_and_resets():
    tr = deposit.DepositTracker(C, T, first_layer=0, n_layers=1, spacing=0.004)
    p = tr.P[0]
    assert tr.update(p, active=False) is None and tr.last is None
    assert tr.update(p) is not None


def test_placement_ride_or_stay():
    tip, d = np.array([0.30, 0.10, 0.05]), np.array([0.04, 0.0, 0.0])
    det, mark, sh = deposit.placement(tip, d, True)
    assert np.allclose(det, [0.26, 0.10, 0.05]) and np.allclose(mark, det) and np.allclose(sh, d)      # stored in the table frame
    det, mark, sh = deposit.placement(tip, d, False)
    assert np.allclose(det, [0.26, 0.10, 0.05]) and np.allclose(mark, tip) and np.allclose(sh, 0)      # world position, never shifted
    det, mark, sh = deposit.placement(tip, None, False)                                                # fixed table: both modes agree
    assert np.allclose(det, tip) and np.allclose(mark, tip) and np.allclose(sh, 0)


def test_printed_section_grows_and_resets():
    tr = deposit.DepositTracker(C, T, first_layer=0, n_layers=1, spacing=0.004)
    idx = np.where((C.layer == C.layers()[0]) & C.deposit)[0]
    world = (T[:3, :3] @ C.position[idx].T).T + T[:3, 3]
    assert tr.printed_lines() is None
    half = len(world) // 2
    for p in world[:half]:
        tr.update(p)
    pts, cells = tr.printed_lines()
    assert tr.done[:half - 3].all() and not tr.done[half + 5:len(world) - 5].any()                          # the first half (the closed loop's last points sit by the start)
    assert tr.head is not None and np.linalg.norm(tr.P[tr.head] - world[half - 1]) < 1e-9
    seen = tr.changed
    tr.update(world[half - 1])                                                                              # same place again: nothing new
    assert tr.changed == seen
    for p in world[half:]:
        tr.update(p)
    assert tr.done.all()
    tr.update(world[0] + [0, 0, 0.05], active=False)                                                        # travelling: no change
    assert tr.done.all()
    tr.reset()
    assert not tr.done.any() and tr.printed_lines() is None and tr.head is None
