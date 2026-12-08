"""Where the tip deposits: drop a sphere every N mm while the tip is on a depositing path point. No ROS, no Qt.

Works from the executed tip (joint states -> FK), so it is the same for the MoveIt run and the quick path, and it shows
the real tracking: a sphere appears only where the tip actually passed within `tol` of the planned deposit points.
"""
import numpy as np


class DepositTracker:
    def __init__(self, contract, T_world_part, first_layer=0, n_layers=0, spacing=0.004, tol=0.015, near=0.03):
        c = contract
        layers = c.layers()
        if n_layers:
            keep = set(layers[first_layer:first_layer + n_layers])
        else:
            keep = set(layers[first_layer:])
        m = c.deposit & np.isin(c.layer, list(keep))
        T = np.asarray(T_world_part, float)
        self.P = (T[:3, :3] @ c.position[m].T).T + T[:3, 3]
        self.layer = c.layer[m]
        self.path = c.path[m]
        self.done = np.zeros(int(m.sum()), bool)   # deposit points the tip has passed (the printed section)
        self.head = None                           # index of the deposit point nearest the tip at the last hit
        self.changed = 0                           # grows whenever `done` changes (cheap redraw test)
        self.layers = layers[first_layer:first_layer + n_layers] if n_layers else layers[first_layer:]
        self.spacing, self.tol, self.near = spacing, tol, near
        self.last = None
        self.n = 0
        self.closest = None              # smallest distance of the tip to any deposit point so far (diagnostics)
        self.errors = []                 # distance to the nearest deposit point while within `near`

    def reset(self):
        self.last, self.n, self.errors, self.closest = None, 0, [], None
        self.done[:] = False
        self.head = None
        self.changed += 1

    def update(self, tip, active=True):
        """New tip position (world, m). Returns (position, layer) when a sphere should be dropped, else None.
        active=False (the job is travelling, not printing): nothing is dropped, so the approach and the hops leave no spheres."""
        if len(self.P) == 0:
            return None
        if not active:
            self.last = None
            return None
        tip = np.asarray(tip, float)
        d = np.linalg.norm(self.P - tip, axis=1)
        i = int(np.argmin(d))
        self.closest = float(d[i]) if self.closest is None else min(self.closest, float(d[i]))
        if d[i] > self.tol:
            if d[i] <= self.near:
                self.errors.append(float(d[i]))
            self.last = None
            return None
        self.errors.append(float(d[i]))
        new = (d <= max(self.spacing, 0.006)) & ~self.done
        new[i] = True
        if new[~self.done].any():
            self.done |= new
            self.changed += 1
        self.head = i
        if self.last is not None and np.linalg.norm(tip - self.last) < self.spacing:
            return None
        self.last = tip.copy()
        self.n += 1
        return tip.copy(), int(self.layer[i])

    def printed_lines(self):
        """(points, lines) of the printed section as one polyline per run of consecutive done points on one path; None when nothing is
        printed yet. `lines` is the flat VTK cell array (n, i0, i1, ...)."""
        idx = np.where(self.done)[0]
        if len(idx) < 2:
            return None
        breaks = np.where((np.diff(idx) != 1) | (self.path[idx[1:]] != self.path[idx[:-1]]) | (self.layer[idx[1:]] != self.layer[idx[:-1]]))[0] + 1
        cells = []
        for run in np.split(np.arange(len(idx)), breaks):
            if len(run) >= 2:
                cells.append(np.r_[len(run), run])
        if not cells:
            return None
        return self.P[idx], np.concatenate(cells)

    def colour(self, layer):
        n = max(1, len(self.layers) - 1)
        i = self.layers.index(layer) if layer in self.layers else 0
        t = i / n
        return (t, 0.2 + 0.4 * (1 - abs(2 * t - 1)), 1.0 - t)

    def stats(self):
        e = np.array(self.errors) if self.errors else None
        return None if e is None else (float(e.mean()), float(e.max()), len(e))


def placement(tip, shift, ride):
    """Where a deposit is detected and where its sphere goes, for a sliding table displaced by `shift` (None = fixed table).
    Detection is always in the table frame (tip - shift), since the deposit points move with the table. ride=True: the sphere is
    stored in the table frame and shifted with the table afterwards (it rides on the part). ride=False: the sphere is placed at the
    tip's world position and stays there (where the material would have landed if the table then moved away).
    Returns (detect position, marker position, shift to apply to all markers)."""
    tip = np.asarray(tip, float)
    d = np.zeros(3) if shift is None else np.asarray(shift, float)
    detect = tip - d
    return (detect, detect, d) if ride else (detect, tip.copy(), np.zeros(3))
