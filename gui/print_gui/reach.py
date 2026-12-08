"""Quick reach check: kinematics only (no ROS, no Qt). Damped least squares IK along the contract points.

It answers: can the arm tip be at every point with the tool vertical, inside the joint limits, without jumping between
IK branches. It does NOT check collisions (table, printed layers, links, gripper): that is the MoveIt check.
"""
import time

import numpy as np


def fixed_yaw_rotation(R, ref):
    """Same rule as print_plan.transforms: keep z of R, take x as the projection of ref."""
    z = R[:, 2]
    ref = np.asarray(ref, float)
    x = ref - z * np.dot(ref, z)
    if np.linalg.norm(x) < 1e-6:
        x = R[:, 0]
    x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def rot_error(R, Rt):
    """Rotation vector (rad) that takes R to Rt, in the world frame."""
    E = Rt @ R.T
    c = np.clip((np.trace(E) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(c)
    v = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    if ang < 1e-6:
        return 0.5 * v
    if np.pi - ang < 1e-3:                      # near 180 degrees: axis from the symmetric part
        d = np.sqrt(np.maximum((np.diag(E) + 1.0) / 2.0, 0.0))
        d[1:] *= np.sign(v[1:] + 1e-12) * np.sign(v[0] + 1e-12) if v[0] != 0 else 1.0
        return ang * d / (np.linalg.norm(d) or 1.0)
    return ang / (2.0 * np.sin(ang)) * v


class Chain:
    """Serial chain root -> tip with the actuated joints given in `joint_names` (others fixed or mimic)."""

    def __init__(self, model, tip_link, joint_names):
        parent_joint = {j.child: j for j in model.joints.values()}
        seq, link = [], tip_link
        while link in parent_joint:
            j = parent_joint[link]
            seq.append(j)
            link = j.parent
        self.seq = list(reversed(seq))
        self.names = list(joint_names)
        missing = [n for n in self.names if n not in {j.name for j in self.seq}]
        if missing:
            raise ValueError("joints not on the chain to %s: %s" % (tip_link, missing))
        self.model = model
        self.index = {n: i for i, n in enumerate(self.names)}
        self.lo = np.array([max(model.limits(n)[0], -2 * np.pi) for n in self.names])
        self.hi = np.array([min(model.limits(n)[1], 2 * np.pi) for n in self.names])
        self.reach = sum(np.linalg.norm(j.T[:3, 3]) for j in self.seq)      # loose upper bound on tip distance

    def fk_jac(self, q):
        T = np.eye(4)
        axes, origins, cols = [], [], []
        for j in self.seq:
            T = T @ j.T
            if j.name in self.index:
                a = np.asarray(j.axis, float)
                a = a / (np.linalg.norm(a) or 1.0)
                axes.append((self.index[j.name], T[:3, :3] @ a))
                origins.append(T[:3, 3].copy())
                T = T @ j.motion(q[self.index[j.name]])
            else:
                T = T @ j.motion(0.0 if j.mimic is None else 0.0)
        p = T[:3, 3]
        J = np.zeros((6, len(self.names)))
        for (i, a), o in zip(axes, origins):
            if self.model.joints[self.names[i]].type == "prismatic":
                J[:3, i] = a
            else:
                J[:3, i] = np.cross(a, p - o)
                J[3:, i] = a
        return T, J

    def fk(self, q):
        return self.fk_jac(q)[0]

    def margin(self, q):
        return float(np.min(np.minimum(q - self.lo, self.hi - q)))


def solve_ik(chain, Tt, q0, tol_p=5e-4, tol_r=0.01, iters=60, damping=0.05, max_step=0.35):
    q = np.clip(np.asarray(q0, float).copy(), chain.lo, chain.hi)
    for _ in range(iters):
        T, J = chain.fk_jac(q)
        e = np.r_[Tt[:3, 3] - T[:3, 3], rot_error(T[:3, :3], Tt[:3, :3])]
        if np.linalg.norm(e[:3]) < tol_p and np.linalg.norm(e[3:]) < tol_r:
            return q
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
        m = np.max(np.abs(dq))
        if m > max_step:
            dq *= max_step / m
        q = np.clip(q + dq, chain.lo, chain.hi)
    return None


class ReachRun:
    """Incremental run: call step(budget_s) until it returns True. Result arrays are filled as it goes."""

    def __init__(self, chain, contract, T_world_part, seed, stride=3, yaw_ref=(1.0, 0.0, 0.0), jump_rad=0.5, seed_tries=3):
        n = len(contract)
        self.stride = max(1, int(stride))
        self.idx = np.unique(np.append(np.arange(0, n, max(1, int(stride))), n - 1))
        self.chain, self.contract = chain, contract
        R = fixed_yaw_rotation(np.diag([1.0, -1.0, -1.0]), yaw_ref)
        self.T = np.asarray(T_world_part, float)
        self.R_world = self.T[:3, :3] @ R
        self.pos_world = (self.T @ np.c_[contract.position[self.idx], np.ones(len(self.idx))].T).T[:, :3]
        m = len(self.idx)
        self.ok = np.zeros(m, bool)
        self.q = np.full((m, len(chain.names)), np.nan)
        self.margin = np.full(m, np.nan)
        self.jump = np.zeros(m, bool)
        self.seed = np.asarray(seed, float)
        self.jump_rad, self.seed_tries = jump_rad, seed_tries
        self.rng = np.random.default_rng(1)
        self.k = 0
        self.last = None
        self.last_key = None
        self.key = list(zip(contract.layer[self.idx].tolist(), contract.path[self.idx].tolist())) \
            if hasattr(contract, "path") else [(l, 0) for l in contract.layer[self.idx].tolist()]

    @property
    def total(self):
        return len(self.idx)

    def _solve_point(self, Tt):
        starts = []
        if self.last is not None:
            starts.append(self.last)
        starts.append(self.seed)
        for _ in range(self.seed_tries):
            starts.append(self.rng.uniform(self.chain.lo, self.chain.hi))
        for s in starts:
            q = solve_ik(self.chain, Tt, s)
            if q is not None:
                return q
        return None

    def step(self, budget_s=0.03):
        t0 = time.perf_counter()
        while self.k < self.total and time.perf_counter() - t0 < budget_s:
            i = self.k
            Tt = np.eye(4)
            Tt[:3, :3], Tt[:3, 3] = self.R_world, self.pos_world[i]
            if np.linalg.norm(self.pos_world[i] - self.chain.fk(self.seed)[:3, 3]) > 2 * self.chain.reach:
                q = None
            else:
                q = self._solve_point(Tt)
            if q is not None:
                self.ok[i], self.q[i], self.margin[i] = True, q, self.chain.margin(q)
                if self.last is not None and self.key[i] == self.last_key and np.max(np.abs(q - self.last)) > self.jump_rad:
                    self.jump[i] = True
                self.last, self.last_key = q, self.key[i]
            self.k += 1
        return self.k >= self.total

    def summary(self):
        """Overall numbers and one row per layer: (layer, points, failed, min margin rad, jumps)."""
        c = self.contract
        layers = c.layer[self.idx]
        rows = []
        for l in sorted(set(layers.tolist())):
            s = layers == l
            mm = self.margin[s & self.ok]
            rows.append((int(l), int(s.sum()), int((~self.ok[s]).sum()), float(mm.min()) if len(mm) else float("nan"),
                         int(self.jump[s].sum())))
        failed = np.where(~self.ok[:self.k])[0]
        return dict(points=int(self.k), failed=int((~self.ok[:self.k]).sum()), jumps=int(self.jump.sum()),
                    first_fail=None if len(failed) == 0 else int(self.idx[failed[0]]),
                    first_fail_layer=None if len(failed) == 0 else int(layers[failed[0]]),
                    min_margin=float(np.nanmin(self.margin)) if np.isfinite(self.margin).any() else float("nan"),
                    rows=rows)
