import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from print_gui import main_window, settings, speeds  # noqa: E402


@pytest.fixture
def tab(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "FILE", str(tmp_path / "settings.json"))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    state = SimpleNamespace(profile=None, bench=None, contract_path=None, contract=None, robot=None, q={})
    t = main_window.RunTab(state, None, lambda *_: None)
    t._tmp = tmp_path
    t.show()
    app.processEvents()
    return t


def _vis(t, *names):
    return [getattr(t, n).isVisible() for n in names]


def test_each_run_type_shows_only_its_controls(tab):
    def pick(key):
        tab.run_type.setCurrentIndex(tab.run_type.findData(key))
    pick("quick")
    assert _vis(tab, "b_jcompute", "b_jrun", "j_speed") == [True] * 3
    assert _vis(tab, "slide_box", "servo_box", "slide_on", "sphere_mode", "b_mrun") == [False] * 5
    assert tab.slide_on.currentIndex() == 0 and not tab.servo_on.isChecked()                      # fixed table, no servo
    assert tab.spheres.isVisible() and tab.j_first.isVisible() and tab.j_dia.isVisible()            # spheres and layers in every type
    assert tab.rec_box.isVisible() and tab.rec_on.isVisible()                                        # the quick path is recorded too

    pick("servo")
    assert _vis(tab, "slide_box", "servo_box", "slide_on", "sphere_mode") == [True] * 4
    assert _vis(tab, "b_jcompute", "b_jrun", "b_mrun") == [False] * 3
    assert tab.slide_on.currentIndex() > 0 and tab.servo_on.isChecked()                            # sliding table + servo, by construction
    assert tab.spheres.isVisible() and tab.j_first.isVisible() and tab.rec_on.isVisible()

    pick("moveit")
    assert _vis(tab, "b_mrun", "b_mstop") == [True, True] and not tab.rec_box.isVisible()
    assert _vis(tab, "b_jcompute", "slide_box", "servo_box") == [False] * 3
    assert tab.slide_on.currentIndex() == 0 and not tab.servo_on.isChecked() and tab.spheres.isVisible()

    pick("manual")
    assert not tab.print_group.isVisible() and tab.b_home.isVisible() and not tab.rec_box.isVisible()


def test_axis_is_remembered_across_run_types_and_sessions(tab, monkeypatch):
    tab.run_type.setCurrentIndex(tab.run_type.findData("servo"))
    tab.slide_on.setCurrentIndex(2)                                                               # slides along its length
    tab.run_type.setCurrentIndex(tab.run_type.findData("quick"))
    assert tab.slide_on.currentIndex() == 0
    tab.run_type.setCurrentIndex(tab.run_type.findData("servo"))
    assert tab.slide_on.currentIndex() == 2
    assert settings.load()["run_type"] == "servo" and settings.load()["scene_slide"] == 2


def test_engage_sends_latency_hop_and_speeds_before_the_enable_call(tab, monkeypatch):
    sent = []
    monkeypatch.setattr(tab, "_ros_run", lambda c: sent.append(c))
    monkeypatch.setattr(speeds.tempfile, "gettempdir", lambda: str(tab._tmp))
    tab.run_type.setCurrentIndex(tab.run_type.findData("servo"))
    tab.rec_on.setChecked(False)
    assert tab.servo_lat.isVisible() and tab.servo_hop.isVisible() and tab.j_speed.isVisible() and tab.sv_gain.isVisible()
    tab.servo_lat.setValue(25)
    tab.servo_hop.setChecked(True)
    tab.j_speed.setValue(15)
    tab.sv_travel.setValue(50)
    tab.sv_vmax.setValue(150)
    tab.sv_gain.setValue(6)
    tab._servo_call(True)
    cmd = sent[-1]
    assert cmd.index("mocap_sim latency 0.025") < cmd.index("param load /servo") < cmd.index("/servo/enable")
    body = open(speeds.param_file({}, str(tab._tmp / "print_gui_servo_params.yaml"))).read()          # same path, rewritten empty by this call
    assert body.startswith("/**:")
    tab._servo_call(False)
    assert "latency" not in sent[-1] and "load" not in sent[-1] and "false" in sent[-1]                # release does not touch the settings
    tab._lat_timer.stop()
    tab._apply_latency()
    assert sent[-1].startswith("ros2 param set /mocap_sim latency 0.025 && ros2 param load /servo")
    tab.run_type.setCurrentIndex(tab.run_type.findData("quick"))
    assert not tab.servo_lat.isVisible() and not tab.servo_hop.isVisible() and not tab.sv_gain.isVisible()
    assert tab.j_speed.isVisible()
    assert settings.load()["servo_lat_ms"] == 25.0 and settings.load()["servo_hop"] is True


def test_speed_params_file_content(tmp_path):
    v = {"print_mm_s": 15.0, "travel_mm_s": 50.0, "vmax_mm_s": 150.0, "joint_vmax": 0.9, "gain": 6.0}
    p = speeds.servo_params(v, hop=True)
    assert p == {"vmax": 0.15, "joint_vmax": 0.9, "gain": 6.0, "path_speed": 0.015, "travel_speed": 0.05, "layer_hop": True}
    assert set(speeds.servo_params(v, live_only=True)) == set(speeds.LIVE)
    text = open(speeds.param_file(p, str(tmp_path / "p.yaml"))).read()
    assert "    layer_hop: true" in text and "    path_speed: 0.015" in text


def test_setup_speeds_reach_the_run_tab(tab, tmp_path):
    values = {"print_mm_s": 12.0, "travel_mm_s": 40.0, "vmax_mm_s": 120.0, "joint_vmax": 1.0, "gain": 5.0}
    speeds.save(values)
    assert speeds.load() == values
    tab.set_speed_defaults(values)
    assert tab.speed_values() == values
    tab.sv_gain.setValue(9)
    assert tab.speed_values()["gain"] == 9
    tab.sv_reset.click()
    assert tab.speed_values() == values                                                                  # back to the Setup values


def test_jog_can_be_typed_or_slid(tab, monkeypatch):
    moved = []
    monkeypatch.setattr(tab, "_slide_jog", lambda mm: moved.append(mm))
    tab.sl_jog_mm.setValue(12.5)
    assert tab.sl_jog.value() == 125 and moved[-1] == 12.5
    tab.sl_jog.setValue(-300)
    assert tab.sl_jog_mm.value() == -30.0 and moved[-1] == -30.0
    tab.sl_zero.click()
    assert tab.sl_jog.value() == 0 and tab.sl_jog_mm.value() == 0 and moved[-1] == 0


def test_servo_spheres_only_while_the_servo_deposits(tab):
    tab.run_type.setCurrentIndex(tab.run_type.findData("servo"))
    tab.servo_follow.setChecked(True)
    tab.link.servo_deposit, tab.link.servo_state = True, "RUN 12%"
    assert tab._printing_now() is True
    tab.link.servo_deposit = False                                           # approaching, lowering to the first layer, hopping
    assert tab._printing_now() is False
    tab.link.servo_deposit, tab.link.servo_state = True, "DONE"              # stale flag after the run
    assert tab._printing_now() is False
    tab.link.servo_deposit = None                                            # an older servo node that does not publish it
    assert tab._printing_now() is True


def test_jog_program_moves_the_table_when_the_layer_changes(tab, monkeypatch):
    from print_gui import slidectl
    drv = slidectl.SlideDriver(transport=type("T", (), {"msg_type": type("M", (), {"data": 0.0}),
                                                        "advertise": lambda self, t, m: type("P", (), {"publish": lambda s, m: None})()})())
    monkeypatch.setattr(tab, "_slide_driver", lambda: drv)
    tab.run_type.setCurrentIndex(tab.run_type.findData("servo"))
    tab.jp_on.setChecked(True)
    tab.jp_text.setText("3:10, 6:0, 10:-10")
    assert "layer 3: +10 mm" in tab.jp_label.text()
    tab.jp_text.setText("3:10@2s, 6:0@5, 10:-10")
    assert "layer 3: +10 mm in 2 s" in tab.jp_label.text() and "layer 6: +0 mm at 5 mm/s" in tab.jp_label.text()
    tab.jp_text.setText("3:10, 6:0, 10:-10")
    tab.sl_speed.setValue(40)
    tab.link.servo_state = "RUN 5%"
    for layer, expect in ((1, None), (3, 0.010), (5, None), (6, 0.0), (10, -0.010), (12, None)):      # a move starts only when the asked jog changes
        tab.link.servo_layer = layer
        tab._jog_program_tick()
        assert drv.goal == expect, (layer, drv.goal)
        drv.goal = None                                                   # as if the ramp had finished
    tab.jp_text.setText("3:10@2s")                                        # 10 mm in 2 s = 5 mm/s
    drv.jog, drv.goal = 0.0, None
    tab._jp_last = None
    tab.link.servo_layer, tab.link.servo_state = 3, "RUN 5%"
    tab._jog_program_tick()
    assert drv.goal == 0.010 and abs(drv.goal_speed - 0.005) < 1e-9
    drv.goal = None
    tab.link.servo_state = "APPROACH"                                     # not running: nothing
    tab.link.servo_layer = 3
    tab._jp_last = None
    tab._jog_program_tick()
    assert drv.goal is None
    tab.jp_text.setText("3;x")
    assert "not layer:mm" in tab.jp_label.text()
    tab.jp_on.setChecked(False)
    assert settings.load()["jp_on"] is False


def test_jog_preset_fills_the_program(tab):
    from types import SimpleNamespace
    tab.state.contract = SimpleNamespace(layers=lambda: list(range(1, 11)))
    tab.run_type.setCurrentIndex(tab.run_type.findData("servo"))
    tab.j_first.setValue(0)
    tab.j_count.setValue(0)
    tab.jp_preset.setCurrentIndex(1)
    tab._jp_use_preset()
    assert tab.jp_text.text() == "6:50@1.8s" and tab.jp_on.isChecked() and tab.jp_preset.currentIndex() == 0
    tab.j_first.setValue(2)
    tab.j_count.setValue(4)                                                                  # layers 3..6
    tab.jp_preset.setCurrentIndex(2)
    tab._jp_use_preset()
    assert tab.jp_text.text() == "3:100@7.5, 5:-100@7.5"
    tab.state.contract = None
    tab.jp_preset.setCurrentIndex(1)
    tab._jp_use_preset()
    assert "load a contract" in tab.jp_label.text()
