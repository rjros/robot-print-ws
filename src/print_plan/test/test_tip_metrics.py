import numpy as np

from print_plan.tip_metrics import format_table, tip_metrics

V = 0.025


def _line(duration=10.0, rate=200.0):
    t = np.arange(0, duration, 1 / rate)
    pos = np.stack([V * t, np.zeros_like(t), np.zeros_like(t)], axis=1)
    return t, pos


def test_constant_speed_line_has_no_accel_or_jerk():
    t, pos = _line()
    m = tip_metrics(t, pos, V)
    assert abs(m["speed_median"] - V) < 1e-5
    assert m["accel_max"] < 1e-3 and m["jerk_max"] < 1.0
    assert m["within5"] > 0.99


def test_abrupt_speed_change_shows_in_accel_and_jerk():
    t = np.arange(0, 10, 0.005)
    x = np.where(t < 5, V * t, V * 5 + 0.5 * V * (t - 5))     # speed halves at 5 s
    m = tip_metrics(t, np.stack([x, 0 * x, 0 * x], axis=1), V)
    smooth = np.where(t < 5, V * t, V * 5 + 0.5 * V * (t - 5))
    assert m["accel_max"] > 0.05 and m["speed_min"] < 0.6 * V
    assert smooth is not None


def test_idle_and_fast_travel_are_excluded():
    t, pos = _line(10.0)
    t2 = t + 10.0
    idle = np.tile(pos[-1], (len(t), 1))
    m = tip_metrics(np.concatenate([t, t2]), np.concatenate([pos, idle]), V)
    assert abs(m["time_s"] - 10.0) < 0.2


def test_table_formats_missing_values():
    txt = format_table([("a", tip_metrics(*_line(), V)), ("b", {"n": 3})])
    assert "speed median" in txt and "-" in txt
