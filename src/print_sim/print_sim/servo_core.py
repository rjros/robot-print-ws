"""Pure-numpy parts of the table-tracking servo: arm kinematics from a URDF chain, differential IK, table velocity filter and the
control law. No ROS here, so it is unit-tested on its own."""
import math
import xml.etree.ElementTree as ET

import numpy as np

from print_sim.mocap_core import R_to_quat


def _rpy_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_R(a, q):
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * (K @ K)


class Chain:
    """Serial chain from the URDF root to `tip_link`. `fk(q)` is the tip pose in the URDF root frame."""

    def __init__(self, urdf_xml, tip_link):
        root = ET.fromstring(urdf_xml)
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        seq, link = [], tip_link
        while link in by_child:
            seq.append(by_child[link])
            link = by_child[link].find("parent").get("link")
        if not seq:
            raise ValueError("link %r is not in the URDF" % tip_link)
        self.root_link, self.joints, self.names, self.lower, self.upper = link, [], [], [], []
        for j in reversed(seq):
            T = np.eye(4)
            o = j.find("origin")
            if o is not None:
                T[:3, :3] = _rpy_R(*[float(v) for v in o.get("rpy", "0 0 0").split()])
                T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
            kind = j.get("type")
            ax = j.find("axis")
            a = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.array([1.0, 0.0, 0.0])
            a = a / (np.linalg.norm(a) or 1.0)
            self.joints.append((T, a, kind))
            if kind in ("revolute", "continuous", "prismatic"):
                self.names.append(j.get("name"))
                lim = j.find("limit")
                lo, hi = -math.inf, math.inf
                if kind != "continuous" and lim is not None and lim.get("lower") is not None:
                    lo, hi = float(lim.get("lower")), float(lim.get("upper"))
                self.lower.append(lo)
                self.upper.append(hi)
        self.n = len(self.names)
        self.lower, self.upper = np.array(self.lower), np.array(self.upper)

    def _walk(self, q):
        T, frames, k = np.eye(4), [], 0
        for Tj, a, kind in self.joints:
            T = T @ Tj
            if kind in ("revolute", "continuous", "prismatic"):
                frames.append((T[:3, :3] @ a, T[:3, 3].copy(), kind))
                M = np.eye(4)
                if kind == "prismatic":
                    M[:3, 3] = a * q[k]
                else:
                    M[:3, :3] = _axis_R(a, q[k])
                T = T @ M
                k += 1
        return T, frames

    def fk(self, q, offset=(0.0, 0.0, 0.0)):
        """4x4 pose of the tip, moved by `offset` along the tip's own axes (the tool point)."""
        T, _ = self._walk(np.asarray(q, float))
        T = T.copy()
        T[:3, 3] = T[:3, :3] @ np.asarray(offset, float) + T[:3, 3]
        return T

    def jacobian(self, q, offset=(0.0, 0.0, 0.0)):
        """6 x n geometric Jacobian of the tool point (linear rows first), in the root frame."""
        T, frames = self._walk(np.asarray(q, float))
        p = T[:3, :3] @ np.asarray(offset, float) + T[:3, 3]
        J = np.zeros((6, self.n))
        for i, (a, o, kind) in enumerate(frames):
            if kind == "prismatic":
                J[:3, i] = a
            else:
                J[:3, i] = np.cross(a, p - o)
                J[3:, i] = a
        return J


def rotvec(R):
    """Rotation vector (axis * angle) of a rotation matrix."""
    x, y, z, w = R_to_quat(R)
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    s = math.sqrt(x * x + y * y + z * z)
    if s < 1e-12:
        return np.zeros(3)
    return np.array([x, y, z]) / s * 2.0 * math.atan2(s, w)


def dls(J, v, lam=0.05):
    """Damped least squares: joint velocities that give the task velocity v."""
    return J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(J.shape[0]), v)


def limit_joints(q, dq, lower, upper, dt, margin=0.02, vmax=1.0):
    """Scale the step to the joint speed limit and stop joints that would leave their range. Returns (q_new, dq_used)."""
    peak = float(np.max(np.abs(dq))) if len(dq) else 0.0
    if peak > vmax:
        dq = dq * (vmax / peak)
    qn = q + dq * dt
    lo, hi = lower + margin, upper - margin
    for i in range(len(q)):
        if (qn[i] > hi[i] and dq[i] > 0) or (qn[i] < lo[i] and dq[i] < 0):
            dq[i], qn[i] = 0.0, q[i]
    return qn, dq


class AlphaBeta:
    """Position and velocity of a moving 3-vector from noisy, delayed samples."""

    def __init__(self, alpha=0.5, beta=0.15):
        self.alpha, self.beta = alpha, beta
        self.x = self.v = self.t = None

    def update(self, t, z):
        z = np.asarray(z, float)
        if self.x is None:
            self.x, self.v, self.t = z.copy(), np.zeros(3), t
            return self.x, self.v
        dt = max(t - self.t, 1e-6)
        pred = self.x + self.v * dt
        r = z - pred
        self.x = pred + self.alpha * r
        self.v = self.v + self.beta * r / dt
        self.t = t
        return self.x, self.v


def clip_norm(v, vmax):
    n = float(np.linalg.norm(v))
    return v if n <= vmax or n == 0.0 else v * (vmax / n)


def task_velocity(p_des, p_meas, v_table, gain, vmax, feedforward=True):
    """Commanded tool-point velocity: table velocity (feedforward) plus a proportional term on the position error."""
    v = (v_table if feedforward else 0.0) + gain * (np.asarray(p_des, float) - np.asarray(p_meas, float))
    return clip_norm(np.asarray(v, float), vmax)


def vertical_orientation(R_ref):
    """Tool z straight down; x is the reference x projected onto the horizontal plane."""
    z = np.array([0.0, 0.0, -1.0])
    x = np.asarray(R_ref, float)[:, 0].copy()
    x -= z * (x @ z)
    n = np.linalg.norm(x)
    x = x / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
    return np.column_stack([x, np.cross(z, x), z])
