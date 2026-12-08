import pytest

from print_gui import slidectl


class FakeTransport:
    class msg_type:
        data = 0.0

    def __init__(self):
        self.sent = []

    def advertise(self, topic, t):
        outer = self

        class Pub:
            def publish(self, m):
                outer.sent.append(m.data)
        return Pub()


def test_program_parse_and_target():
    S = slidectl.Step
    prog = slidectl.parse_program("3:10, 6:0; 10:-10")
    assert prog == [S(3, 10.0, None, None), S(6, 0.0, None, None), S(10, -10.0, None, None)]
    assert slidectl.parse_program("") == [] and slidectl.parse_program(" , ") == []
    assert slidectl.parse_program("6:1, 6:2") == [S(6, 2.0, None, None)]                    # a repeated layer: the last one
    assert [getattr(slidectl.program_target(prog, l), "mm", None) for l in (1, 2, 3, 5, 6, 9, 10, 40)] == [None, None, 10.0, 10.0, 0.0, 0.0, -10.0, -10.0]
    p2 = slidectl.parse_program("3:10@5, 6:0 @ 2 mm/s, 10:-10@2s, 12:0@0.5S")
    assert [(s.speed, s.time) for s in p2] == [(5.0, None), (2.0, None), (None, 2.0), (None, 0.5)]
    for bad in ("3", "a:1", "3:x", "3:10@", "3:10@fast", "3:10@0", "3:10@-2s"):
        if bad == "3:10@":
            assert slidectl.parse_program(bad)[0].speed is None                              # nothing after @ = the default
            continue
        with pytest.raises(ValueError):
            slidectl.parse_program(bad)


def test_step_speed():
    S = slidectl.Step
    assert slidectl.step_speed(S(3, 10, None, None), 0, 20) == 20
    assert slidectl.step_speed(S(3, 10, 5.0, None), 0, 20) == 5.0
    assert slidectl.step_speed(S(3, 10, None, 2.0), 0, 20) == 5.0                           # 10 mm in 2 s
    assert slidectl.step_speed(S(3, -10, None, 4.0), 10, 20) == 5.0                         # from +10 to -10 in 4 s
    assert slidectl.step_speed(S(3, 10, None, 2.0), 10, 20) > 0                              # already there: still a valid speed


def test_goto_ramps_at_the_given_speed_and_stops():
    d = slidectl.SlideDriver(transport=FakeTransport())
    d.goto(0.010, 0.020)                                    # 10 mm at 20 mm/s
    v = [d.tick(t) for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)]
    assert v[0] == 0.0 and abs(v[1] - 0.002) < 1e-9 and abs(v[4] - 0.008) < 1e-9
    assert v[5] == 0.010 and v[6] == 0.010 and d.goal is None and d.jog == 0.010
    d.goto(-0.010, 0.020)
    assert d.tick(1.0) == 0.010 and abs(d.tick(1.1) - 0.008) < 1e-9
    d.set_jog(0.0)                                          # a jog or Centre cancels the ramp
    assert d.goal is None and d.tick(1.2) == 0.0
    d.goto(1.0, 0.5)                                        # beyond the travel: clamped
    assert d.goal == d.limit


def test_paper_presets():
    layers = list(range(1, 11))
    assert slidectl.preset_text("step", layers) == "6:50@1.8s"                             # mid-height of 10 layers
    assert slidectl.preset_text("continuous", layers) == "1:100@7.5, 3:-100@7.5"
    assert slidectl.preset_text("continuous", [4]) == "4:100@7.5"
    assert slidectl.preset_text("step", [7, 8, 9]) == "8:50@1.8s"
    for kind in ("step", "continuous"):
        slidectl.parse_program(slidectl.preset_text(kind, layers))                         # always valid
    with pytest.raises(ValueError):
        slidectl.preset_text("step", [])
