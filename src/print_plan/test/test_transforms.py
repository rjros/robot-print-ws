import numpy as np

from print_plan.transforms import (fixed_yaw_rotation, make_T, matrix_to_quat, quat_to_matrix,
                                   rpy_to_matrix, target_matrices)


def test_quat_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_matrix(q)
        q2 = matrix_to_quat(R)
        assert np.allclose(R, quat_to_matrix(q2), atol=1e-9)


def test_fixed_yaw_keeps_z_and_is_rotation():
    R = rpy_to_matrix([0.3, -0.2, 1.1])
    R2 = fixed_yaw_rotation(R, [1, 0, 0])
    assert np.allclose(R2[:, 2], R[:, 2])
    assert np.allclose(R2.T @ R2, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R2) - 1) < 1e-9


def test_part_offset_applied():
    T = make_T(np.eye(3), [0.3, -0.05, 0.1])
    out = target_matrices([[0.01, 0.02, 0.03]], [[0, 0, 0, 1]], T, mode="contract")
    assert np.allclose(out[0][:3, 3], [0.31, -0.03, 0.13])


def test_vertical_mode_is_straight_down():
    out = target_matrices([[0, 0, 0]], [[0.3, 0.2, 0.1, 0.9]], np.eye(4), mode="vertical")
    R = out[0][:3, :3]
    assert np.allclose(R[:, 2], [0, 0, -1])
    assert np.allclose(R[:, 0], [1, 0, 0])
    assert abs(np.linalg.det(R) - 1) < 1e-9
