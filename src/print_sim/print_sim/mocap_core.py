"""Logic of the mocap stand-in and the table slide profile. Pure numpy, no ROS (the nodes are in mocap_sim.py / table_slide.py).

A motion-capture system reports the pose of a rigid body at its pivot point. Here the bodies are the tool (pivot = the tool
point, as if set in the mocap software) and the work table (pivot = the centre of the table top, frame `table`).
"""
import math
from collections import deque

import numpy as np


def quat_to_R(q):
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    R = np.asarray(R, float)
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    q = q / np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def rpy_to_R(roll=0.0, pitch=0.0, yaw=0.0):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rotvec_to_R(v):
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def make_T(pos, quat):
    T = np.eye(4)
    T[:3, :3] = quat_to_R(quat)
    T[:3, 3] = [float(v) for v in pos]
    return T


def offset_T(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    T[:3, :3] = rpy_to_R(*[float(v) for v in rpy])
    T[:3, 3] = [float(v) for v in xyz]
    return T


def find_body(poses, name):
    """poses: iterable of (name, pos, quat). Exact match first, then a scoped name ending in `/name` or `::name`.
    Returns a 4x4 matrix or None."""
    hit = None
    for n, p, q in poses:
        if n == name:
            return make_T(p, q)
        if hit is None and (n.endswith("/" + name) or n.endswith("::" + name)):
            hit = make_T(p, q)
    return hit


def jitter(T, rng, pos_sigma=0.0, rot_sigma=0.0):
    """T with Gaussian noise: pos_sigma in m per axis, rot_sigma in rad per axis (a small rotation about the body)."""
    out = np.array(T, float)
    if pos_sigma > 0:
        out[:3, 3] += rng.normal(0.0, pos_sigma, 3)
    if rot_sigma > 0:
        out[:3, :3] = out[:3, :3] @ rotvec_to_R(rng.normal(0.0, rot_sigma, 3))
    return out


class DelayLine:
    """Hold (time, value) samples; `get(now, latency)` returns the newest sample at least `latency` old (None if none yet)."""

    def __init__(self, maxlen=2000):
        self.buf = deque(maxlen=maxlen)

    def push(self, t, value):
        self.buf.append((float(t), value))

    def get(self, now, latency=0.0):
        best = None
        for t, v in self.buf:
            if t <= now - latency:
                best = v
            else:
                break
        return best


def slide_profile(t, kind="sine", amplitude=0.1, period=12.0, speed=0.02, start_delay=3.0):
    """Commanded table position (m) along its slide axis at time t. Starts at 0.
    sine: amplitude * sin(2 pi (t - delay) / period) · ramp: triangle wave between -amplitude and +amplitude at `speed` m/s ·
    hold: stays at 0."""
    s = t - start_delay
    if s <= 0 or kind == "hold" or amplitude <= 0:
        return 0.0
    if kind == "sine":
        return amplitude * math.sin(2.0 * math.pi * s / max(period, 1e-6))
    if kind == "ramp":
        u = (speed * s) % (4.0 * amplitude)
        if u < amplitude:
            return u
        if u < 3.0 * amplitude:
            return 2.0 * amplitude - u
        return u - 4.0 * amplitude
    raise ValueError("unknown profile %r (sine, ramp, hold)" % kind)
