"""Contract -> timed joint trajectory for the Gazebo motion test. No ROS, no Qt.

Uses the real sampler (print_plan.sampler: arc length, corner rounding, Ruckig timing) for the tip reference, solves the arm's
IK along it with the quick DLS solver (kinematics only, tool vertical, NO collision check), and adds lifted, minimum-jerk
travel moves between paths. Output: joint positions and velocities with times, and "events" (when the tip should have
passed each spot where a sphere is dropped). It is a stand-in for the MoveIt plan, to see the motion in Gazebo.
"""
import numpy as np

from print_gui import paths  # noqa: F401  (puts print_plan on the path)
from print_gui.reach import fixed_yaw_rotation, solve_ik


class JobParams:
    def __init__(self, first_layer=0, n_layers=1, dt=0.05, lift=0.02, travel_speed=0.4, sphere_spacing=0.004,
                 v_max=None, jump_rad=0.35, yaw_ref=(1.0, 0.0, 0.0), layer_hop=False, layer_direct_dist=0.03):
        self.first_layer, self.n_layers, self.dt, self.lift = first_layer, n_layers, dt, lift
        self.travel_speed, self.sphere_spacing, self.v_max = travel_speed, sphere_spacing, v_max
        self.jump_rad, self.yaw_ref = jump_rad, yaw_ref
        # layer_hop False: a layer change within layer_direct_dist (m) of the previous end goes straight up to the next
        # layer's start (no lift over and back down); other path changes keep the lift
        self.layer_hop, self.layer_direct_dist = layer_hop, layer_direct_dist


def contract_paths(contract):
    """[(layer, path, idx array)] in file order."""
    out, key, cur = [], None, None
    for i in range(len(contract)):
        k = (int(contract.layer[i]), int(contract.path[i]))
        if k != key:
            cur = (k[0], k[1], [])
            out.append(cur)
            key = k
        cur[2].append(i)
    return [(l, p, np.array(ix)) for l, p, ix in out]


def _smooth(n):
    tau = np.linspace(0.0, 1.0, n)
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


class JobBuilder:
    """Call step() until it returns True (one path per call); then .result() or .error."""

    def __init__(self, chain, contract, T_world_part, q_start, params=None):
        from print_plan.sampler import SamplerParams
        self.chain, self.contract = chain, contract
        self.T = np.asarray(T_world_part, float)
        self.p = params or JobParams()
        self.q_start = np.asarray(q_start, float)
        self.R = self.T[:3, :3] @ fixed_yaw_rotation(np.diag([1.0, -1.0, -1.0]), self.p.yaw_ref)
        layers = contract.layers()[self.p.first_layer:self.p.first_layer + self.p.n_layers]
        self.todo = [x for x in contract_paths(contract) if x[0] in set(layers)]
        self.sp = SamplerParams()
        speeds = contract.speed[contract.speed > 0]
        self.sp.v_max = float(self.p.v_max) if self.p.v_max else (float(np.median(speeds)) if len(speeds) else self.sp.v_max)
        self.rng = np.random.default_rng(2)
        self.cur_q, self.cur_world, self.prev_end_part = self.q_start.copy(), None, None
        self.t_end = 0.0
        self.segs = []              # (times, q) pieces in order
        self.events = []            # (t, nominal world xyz, layer, path)
        self.windows = []           # (t start, t end) of every depositing print move, in the trajectory's time
        self.prev_layer = None
        self.done_paths = 0
        self.error = None
        self.n_paths = len(self.todo)

    # ---- helpers
    def _world(self, P):
        return (self.T[:3, :3] @ np.asarray(P, float).T).T + self.T[:3, 3]

    def _ik(self, pos, seed):
        Tt = np.eye(4)
        Tt[:3, :3], Tt[:3, 3] = self.R, pos
        for s in [seed, self.q_start] + [self.rng.uniform(self.chain.lo, self.chain.hi) for _ in range(4)]:
            q = solve_ik(self.chain, Tt, s)
            if q is not None:
                return q
        return None

    def _leg(self, q0, q1):
        """Minimum-jerk joint move; returns (times relative to the leg start excluding t=0, q)."""
        d = float(np.max(np.abs(q1 - q0)))
        dur = max(1.0, d / self.p.travel_speed)
        n = max(2, int(round(dur / self.p.dt)))
        s = _smooth(n + 1)[1:]
        return np.linspace(0.0, dur, n + 1)[1:], q0 + s[:, None] * (q1 - q0)

    def _add(self, t_rel, q):
        t = self.t_end + t_rel
        self.segs.append((t, q))
        self.t_end = float(t[-1])
        self.cur_q = q[-1].copy()

    # ---- one path
    def step(self, budget_s=0.0):
        if self.error or not self.todo:
            return True
        from print_plan.sampler import sample_path
        layer, path, idx = self.todo.pop(0)
        c = self.contract
        where = "layer %d path %d" % (layer, path)
        try:
            refs, info = sample_path(c.position[idx], c.quaternion[idx], self.sp, prev_end=self.prev_end_part)
        except Exception as e:  # noqa: BLE001
            self.error = "%s: sampler failed: %s" % (where, e)
            return True
        pos = self._world(refs["pos"])
        stride = max(1, int(round(self.p.dt / 0.01)))
        keep = np.unique(np.append(np.arange(0, len(pos), stride), len(pos) - 1))
        # travel: lift above where we are, over the start, down onto it
        q_start_pt = self._ik(pos[0], self.cur_q)
        q_over = self._ik(pos[0] + [0, 0, self.p.lift], self.cur_q if q_start_pt is None else q_start_pt)
        if q_start_pt is None or q_over is None:
            self.error = "%s: the start point is not reachable with the tool vertical" % where
            return True
        direct = (self.cur_world is not None and not self.p.layer_hop and self.prev_layer is not None and layer != self.prev_layer
                  and float(np.linalg.norm((pos[0] - self.cur_world)[:2])) <= self.p.layer_direct_dist)
        if direct:
            self._add(*self._leg(self.cur_q, q_start_pt))              # up one layer, no hop
        else:
            if self.cur_world is not None:
                q_up = self._ik(self.cur_world + [0, 0, self.p.lift], self.cur_q)
                if q_up is None:
                    self.error = "%s: the lift above the previous end is not reachable" % where
                    return True
                self._add(*self._leg(self.cur_q, q_up))
            self._add(*self._leg(self.cur_q, q_over))
            self._add(*self._leg(self.cur_q, q_start_pt))
        # print move: IK along the reference, continuity seeded
        Q = np.zeros((len(keep), len(self.cur_q)))
        prev = q_start_pt
        for j, i in enumerate(keep):
            q = self._ik(pos[i], prev)
            if q is None:
                self.error = "%s: IK failed at tick %d of %d (tip %.3f %.3f %.3f)" % (where, i, len(pos), *pos[i])
                return True
            if np.max(np.abs(q - prev)) > self.p.jump_rad:
                self.error = "%s: joint jump of %.2f rad at tick %d (another IK branch)" % (where, np.max(np.abs(q - prev)), i)
                return True
            Q[j], prev = q, q
        t_rel = refs["t"][keep]
        t_rel = t_rel - t_rel[0]
        if len(keep) > 1:
            self._add(t_rel[1:], Q[1:])
        # sphere events: every `spacing` of arc length along a depositing path
        if float(np.mean(c.deposit[idx])) > 0.5:
            last = pos[0]
            t0 = self.t_end - (t_rel[-1] if len(keep) > 1 else 0.0)
            self.windows.append((float(t0), float(self.t_end)))
            for i in range(1, len(pos)):
                if np.linalg.norm(pos[i] - last) >= self.p.sphere_spacing:
                    self.events.append((t0 + float(refs["t"][i] - refs["t"][0]), pos[i].copy(), layer, path))
                    last = pos[i]
        self.cur_world = pos[-1].copy()
        self.prev_layer = layer
        self.prev_end_part = refs["pos"][-1]
        self.done_paths += 1
        return not self.todo

    @property
    def progress(self):
        return self.done_paths, self.n_paths

    def result(self):
        """JobTraj or None when the build failed."""
        if self.error or not self.segs:
            return None
        t = np.concatenate([s[0] for s in self.segs])
        q = np.vstack([s[1] for s in self.segs])
        v = np.zeros_like(q)
        a = 0
        for ts, qs in self.segs:                      # velocities per piece: central differences, zero at both ends
            b = a + len(ts)
            if len(ts) > 2:
                v[a + 1:b - 1] = (q[a + 2:b] - q[a:b - 2]) / (t[a + 2:b] - t[a:b - 2])[:, None]
            a = b
        return JobTraj(self.chain.names, t, q, v, self.events, self.sp.v_max, self.windows)


class JobTraj:
    def __init__(self, names, t, q, v, events, v_max, windows=None):
        self.names, self.t, self.q, self.v, self.events, self.v_max = list(names), t, q, v, events, v_max
        self.windows = list(windows) if windows is not None else None   # printing time spans; None = unknown (spheres anywhere)

    @property
    def duration(self):
        return float(self.t[-1])

    def summary(self):
        return "%d points, %.0f s, %d spheres, process speed %.0f mm/s, peak joint speed %.2f rad/s" % (
            len(self.t), self.duration, len(self.events), self.v_max * 1000, float(np.max(np.abs(self.v))))
