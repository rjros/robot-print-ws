"""Minimal URDF reader with forward kinematics. No ROS, no Qt. Meshes are loaded by scene.py."""
import math
import os
import xml.etree.ElementTree as ET

import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el):
    T = np.eye(4)
    if el is not None:
        xyz = [float(v) for v in el.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in el.get("rpy", "0 0 0").split()]
        T[:3, :3] = _rpy(*rpy)
        T[:3, 3] = xyz
    return T


def _axis_rot(axis, q):
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    a = a / n if n > 0 else np.array([1.0, 0.0, 0.0])
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * (K @ K)


class Joint:
    def __init__(self, el):
        self.name = el.get("name")
        self.type = el.get("type")
        self.parent = el.find("parent").get("link")
        self.child = el.find("child").get("link")
        self.T = _origin(el.find("origin"))
        ax = el.find("axis")
        self.axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else [1.0, 0.0, 0.0]
        lim = el.find("limit")
        self.lower = float(lim.get("lower", "-inf")) if lim is not None and lim.get("lower") else -math.inf
        self.upper = float(lim.get("upper", "inf")) if lim is not None and lim.get("upper") else math.inf
        if self.type == "continuous":
            self.lower, self.upper = -math.pi, math.pi
        m = el.find("mimic")
        self.mimic = None if m is None else (m.get("joint"), float(m.get("multiplier", "1")), float(m.get("offset", "0")))

    def motion(self, q):
        T = np.eye(4)
        if self.type in ("revolute", "continuous"):
            T[:3, :3] = _axis_rot(self.axis, q)
        elif self.type == "prismatic":
            a = np.asarray(self.axis, float)
            T[:3, 3] = a / (np.linalg.norm(a) or 1.0) * q
        return T


class Visual:
    def __init__(self, link, el, materials):
        self.link = link
        self.T = _origin(el.find("origin"))
        g = el.find("geometry")[0]
        self.kind = g.tag
        self.mesh = g.get("filename")
        self.scale = [float(v) for v in g.get("scale", "1 1 1").split()]
        self.size = [float(v) for v in g.get("size", "0 0 0").split()]
        self.radius = float(g.get("radius", "0"))
        self.length = float(g.get("length", "0"))
        rgba = None
        m = el.find("material")
        if m is not None:
            c = m.find("color")
            if c is None and m.get("name") in materials:
                c = materials[m.get("name")]
            if c is not None:
                rgba = [float(v) for v in c.get("rgba").split()]
        self.rgba = rgba


class RobotModel:
    def __init__(self, urdf_path):
        self.base_dir = os.path.dirname(os.path.abspath(urdf_path))
        root = ET.parse(urdf_path).getroot()
        materials = {m.get("name"): m.find("color") for m in root.findall("material") if m.find("color") is not None}
        self.joints = {j.get("name"): Joint(j) for j in root.findall("joint")}
        self.visuals = []
        links = []
        for l in root.findall("link"):
            links.append(l.get("name"))
            for v in l.findall("visual"):
                if v.find("geometry") is not None and len(v.find("geometry")):
                    self.visuals.append(Visual(l.get("name"), v, materials))
        children = {j.child for j in self.joints.values()}
        roots = [l for l in links if l not in children]
        self.root = roots[0] if roots else links[0]
        self.by_parent = {}
        for j in self.joints.values():
            self.by_parent.setdefault(j.parent, []).append(j)
        self.actuated = [j.name for j in self.joints.values()
                         if j.type in ("revolute", "continuous", "prismatic") and j.mimic is None]

    def limits(self, name):
        j = self.joints[name]
        return j.lower, j.upper

    def _q(self, q, j):
        if j.mimic is not None:
            master, mult, off = j.mimic
            return mult * self._q(q, self.joints[master]) + off
        return q.get(j.name, 0.0)

    def fk(self, q):
        """Dict link name -> 4x4 pose in the root link frame, for joint values q (dict, missing = 0)."""
        out = {self.root: np.eye(4)}
        stack = [self.root]
        while stack:
            p = stack.pop()
            for j in self.by_parent.get(p, []):
                out[j.child] = out[p] @ j.T @ j.motion(self._q(q, j))
                stack.append(j.child)
        return out

    def mesh_path(self, v):
        """File for a visual mesh. Accepts a path next to the URDF, an absolute path, or a package:// URI that the
        export did not rewrite (looked up in meshes/<package>/..., then by file name anywhere under the robot folder)."""
        f = v.mesh or ""
        if f.startswith("file://"):
            f = f[len("file://"):]
        if f.startswith("package:"):
            rel = f[len("package:"):].lstrip("/")
            pkg, _, sub = rel.partition("/")
            for cand in (os.path.join(self.base_dir, "meshes", pkg, sub), os.path.join(self.base_dir, sub),
                         os.path.join(self.base_dir, "meshes", sub)):
                if os.path.isfile(cand):
                    return cand
            name = os.path.basename(sub)
            for root, _d, files in os.walk(self.base_dir):
                if name in files:
                    return os.path.join(root, name)
            return os.path.join(self.base_dir, "meshes", pkg, sub)
        return f if os.path.isabs(f) else os.path.join(self.base_dir, f)
