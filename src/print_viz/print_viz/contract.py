"""Contract v1 loader. No ROS imports: testable anywhere."""
import json

import numpy as np

SUPPORTED_VERSION = 1


class Contract:
    def __init__(self, data):
        if data.get("contract_version") != SUPPORTED_VERSION:
            raise ValueError("unsupported contract_version %r" % data.get("contract_version"))
        if data["meta"]["units"] != "m":
            raise ValueError("contract units must be metres")
        self.meta = data["meta"]
        pts = data["points"]
        self.layer = np.array([p["layer"] for p in pts], int)
        self.path = np.array([p["path"] for p in pts], int)
        self.k = np.array([p["k"] for p in pts], int)
        self.segment = np.array([p["segment"] for p in pts], int)
        self.position = np.array([p["position"] for p in pts], float)
        self.quaternion = np.array([p["quaternion"] for p in pts], float)
        self.deposit = np.array([p["deposit"] for p in pts], bool)
        self.speed = np.array([p["speed"] for p in pts], float)

    def __len__(self):
        return len(self.layer)

    @property
    def frame_id(self):
        return self.meta.get("frame_id", "part")

    def layers(self):
        return sorted(set(self.layer.tolist()))

    def rotation_matrices(self, idx):
        out = []
        for q in self.quaternion[idx]:
            x, y, z, w = q / np.linalg.norm(q)
            out.append(np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]))
        return np.array(out)

    def bbox(self):
        return self.position.min(axis=0), self.position.max(axis=0)


def load_contract(path):
    with open(path) as f:
        return Contract(json.load(f))


def layer_colour(i, n):
    """Blue -> red ramp over layers; returns (r, g, b)."""
    t = 0.0 if n <= 1 else i / (n - 1)
    return (t, 0.2 + 0.4 * (1 - abs(2 * t - 1)), 1.0 - t)
