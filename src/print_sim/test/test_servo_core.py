import math

import numpy as np

from print_sim import servo_core as sc

URDF = """<robot name="r">
<link name="world"/><link name="l0"/><link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/><link name="l5"/><link name="l6"/>
<joint name="fixed0" type="fixed"><parent link="world"/><child link="l0"/><origin xyz="0 0 0.2" rpy="0 0 0"/></joint>
<joint name="j1" type="revolute"><parent link="l0"/><child link="l1"/><origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
<joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0 0 0.1" rpy="-1.5708 0 0"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>
<joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/><origin xyz="0.3 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5"/></joint>
<joint name="j4" type="revolute"><parent link="l3"/><child link="l4"/><origin xyz="0.25 0 0" rpy="1.5708 0 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
<joint name="j5" type="revolute"><parent link="l4"/><child link="l5"/><origin xyz="0 0 0.1" rpy="-1.5708 0 0"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>
<joint name="j6" type="revolute"><parent link="l5"/><child link="l6"/><origin xyz="0 0 0.1" rpy="1.5708 0 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
</robot>"""
OFF = (0.0, 0.0, 0.172)


def test_chain_and_jacobian_match_finite_differences():
    ch = sc.Chain(URDF, "l6")
    assert ch.n == 6 and ch.names[0] == "j1" and ch.root_link == "world"
    q = np.array([0.3, -0.5, 0.8, 0.2, 0.6, -0.4])
    J = ch.jacobian(q, OFF)
    p0 = ch.fk(q, OFF)[:3, 3]
    for i in range(6):
        d = np.zeros(6)
        d[i] = 1e-6
        T1 = ch.fk(q + d, OFF)
        assert np.allclose((T1[:3, 3] - p0) / 1e-6, J[:3, i], atol=1e-4)
        dR = T1[:3, :3] @ ch.fk(q, OFF)[:3, :3].T
        assert np.allclose(sc.rotvec(dR) / 1e-6, J[3:, i], atol=1e-4)


def test_dls_reaches_a_pose():
    ch = sc.Chain(URDF, "l6")
    q = np.array([0.3, -0.5, 0.8, 0.2, 0.6, -0.4])
    target = ch.fk(q + np.array([0.1, 0.1, -0.1, 0.05, 0.1, 0.0]), OFF)
    for _ in range(400):
        T = ch.fk(q, OFF)
        v = np.concatenate([2.0 * (target[:3, 3] - T[:3, 3]), 2.0 * sc.rotvec(target[:3, :3] @ T[:3, :3].T)])
        q = q + sc.dls(ch.jacobian(q, OFF), v) * 0.02
    T = ch.fk(q, OFF)
    assert np.linalg.norm(target[:3, 3] - T[:3, 3]) < 1e-4 and np.linalg.norm(sc.rotvec(target[:3, :3] @ T[:3, :3].T)) < 1e-3


def test_joint_limits_stop_motion():
    q, dq = sc.limit_joints(np.array([2.99]), np.array([1.0]), np.array([-3.0]), np.array([3.0]), 0.01)
    assert dq[0] == 0.0 and q[0] == 2.99


def test_alpha_beta_estimates_velocity():
    f = sc.AlphaBeta()
    for k in range(400):
        t = k * 0.01
        x, v = f.update(t, [0.0, 0.1 * math.sin(t), 0.0])
    assert abs(v[1] - 0.1 * math.cos(399 * 0.01)) < 0.03


def test_feedforward_removes_tracking_lag():
    def run(ff):
        p, errs, dt = np.zeros(3), [], 0.01
        for k in range(3000):
            t = k * dt
            target = np.array([0.0, 0.1 * math.sin(2 * math.pi * t / 12.0), 0.0])
            v_tab = np.array([0.0, 0.1 * 2 * math.pi / 12.0 * math.cos(2 * math.pi * t / 12.0), 0.0])
            p = p + sc.task_velocity(target, p, v_tab, 5.0, 0.2, ff) * dt
            if t > 6:
                errs.append(np.linalg.norm(target - p))
        return math.sqrt(np.mean(np.square(errs)))
    assert run(True) < 0.2 * run(False)


def test_vertical_orientation_points_down():
    R = sc.vertical_orientation(np.eye(3))
    assert np.allclose(R[:, 2], [0, 0, -1]) and np.allclose(R.T @ R, np.eye(3)) and abs(np.linalg.det(R) - 1) < 1e-9
