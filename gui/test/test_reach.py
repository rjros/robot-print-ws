import numpy as np

from print_gui import profiles
from print_gui.reach import Chain, ReachRun, solve_ik
from print_gui.robot import RobotModel


def _chain():
    prof = profiles.load_profile("demo_arm")
    model = RobotModel(prof["urdf_path"])
    return model, Chain(model, prof["tip_link"], prof["joint_names"]), prof


def test_fk_matches_model():
    model, ch, prof = _chain()
    q = np.array([0.3, -0.6, -1.1, 0.4, 1.2, -0.5])
    T = ch.fk(q)
    ref = model.fk(dict(zip(prof["joint_names"], q)))[prof["tip_link"]]
    assert np.allclose(T, ref, atol=1e-9)


def test_jacobian_matches_finite_difference():
    _, ch, _ = _chain()
    q = np.array([0.3, -0.6, -1.1, 0.4, 1.2, -0.5])
    T0, J = ch.fk_jac(q)
    for i in range(6):
        d = np.zeros(6)
        d[i] = 1e-6
        T1 = ch.fk(q + d)
        assert np.allclose((T1[:3, 3] - T0[:3, 3]) / 1e-6, J[:3, i], atol=1e-4)


def test_ik_recovers_reachable_pose():
    _, ch, _ = _chain()
    rng = np.random.default_rng(3)
    ok = 0
    for _ in range(10):
        qt = rng.uniform(ch.lo * 0.5, ch.hi * 0.5)
        Tt = ch.fk(qt)
        q = solve_ik(ch, Tt, qt + rng.normal(0, 0.15, 6), iters=200)
        if q is not None:
            ok += 1
            assert np.linalg.norm(ch.fk(q)[:3, 3] - Tt[:3, 3]) < 1e-3
    assert ok >= 8


class _C:
    def __init__(self, pos, layer):
        self.position = np.asarray(pos, float)
        self.layer = np.asarray(layer, int)

    def __len__(self):
        return len(self.position)


def test_reach_run_far_point_fails_and_summary():
    _, ch, prof = _chain()
    near = ch.fk(np.array(prof["home"]))[:3, 3]
    c = _C([[0, 0, 0], [5.0, 0, 0]], [0, 1])
    T = np.eye(4)
    T[:3, 3] = near
    run = ReachRun(ch, c, T, prof["home"], stride=1)
    while not run.step(1.0):
        pass
    s = run.summary()
    assert s["points"] == 2 and s["failed"] >= 1 and s["first_fail_layer"] == 1
    assert [r[0] for r in s["rows"]] == [0, 1]
