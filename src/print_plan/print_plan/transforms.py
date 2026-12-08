"""Pose math for the planner. Pure numpy, no ROS: testable anywhere."""
import numpy as np


def rpy_to_matrix(rpy):
    r, p, y = [float(v) for v in rpy]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def quat_to_matrix(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def make_T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def fixed_yaw_rotation(R, ref):
    """Keep the z axis of R (nozzle direction), choose x as the projection of `ref` (constant yaw)."""
    z = R[:, 2]
    ref = np.asarray(ref, float)
    x = ref - z * np.dot(ref, z)
    if np.linalg.norm(x) < 1e-6:           # ref parallel to z: fall back to the original x
        x = R[:, 0]
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def target_matrices(position, quaternion, T_base_part, tool_to_tip_rpy=(0, 0, 0), mode="vertical", ref=(1, 0, 0)):
    """4x4 pose of the robot tip link in the base frame for every contract point."""
    R_tt = rpy_to_matrix(tool_to_tip_rpy)
    out = []
    for p, q in zip(position, quaternion):
        R = quat_to_matrix(q)
        if mode == "vertical":
            R = fixed_yaw_rotation(np.diag([1.0, -1.0, -1.0]), ref)   # z straight down, constant yaw
        elif mode == "fixed_yaw":
            R = fixed_yaw_rotation(R, ref)
        elif mode != "contract":
            raise ValueError("orientation_mode must be 'contract', 'fixed_yaw' or 'vertical'")
        out.append(T_base_part @ make_T(R @ R_tt, p))
    return out
