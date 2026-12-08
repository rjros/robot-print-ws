"""Log a quick-path run in the servo log format, so scripts/plot_servo_run.py and the recorder treat it like a servo run.

Open loop: nothing in the loop measures the tool, so the log compares the commanded joint trajectory with what /joint_states reports, both through
the arm's forward kinematics to the tool point. "des" = FK(commanded q(t)), "meas" = FK(measured q), err = des - meas (the servo convention).
This is the controller/plant tracking error of the open-loop execution; the IK residual of the planned path is not in it. The table is fixed,
so the table columns hold its rest position."""
import numpy as np

HEADER = ("t,state,ff,des_x,des_y,des_z,meas_x,meas_y,meas_z,err_x,err_y,err_z,table_x,table_y,table_z,tau,layer,deposit")


class QuickLogger:
    def __init__(self, job, min_dt=0.01):
        self.job, self.min_dt = job, min_dt
        self.samples = []                     # (joint-state stamp s, q in job.names order)
        self.active = False
        self._last = None

    def begin(self):
        self.samples, self.active, self._last = [], True, None

    def add(self, stamp, names, positions):
        """Called for every /joint_states message (any thread). Thinned to min_dt."""
        if not self.active or stamp is None:
            return
        if self._last is not None and stamp - self._last < self.min_dt:
            return
        d = dict(zip(names, positions))
        if any(n not in d for n in self.job.names):
            return
        self._last = stamp
        self.samples.append((float(stamp), [float(d[n]) for n in self.job.names]))

    def lines(self, path_t0, fk_tip, table_xyz, tail=1.0):
        """Header + CSV rows. path_t0: joint-state stamp when the controller accepted the path. fk_tip(dict joint->q) -> xyz (m)."""
        job = self.job
        t_job, q_job = np.asarray(job.t, float), np.asarray(job.q, float)
        events = sorted(getattr(job, "events", []) or [], key=lambda e: e[0])
        ev_t = np.array([e[0] for e in events]) if events else np.zeros(0)
        windows = getattr(job, "windows", None) or []
        out = [HEADER]
        for stamp, q in self.samples:
            el = stamp - path_t0
            if el < 0 or el > job.duration + tail:
                continue
            qp = [float(np.interp(el, t_job, q_job[:, k])) for k in range(q_job.shape[1])]
            des = np.asarray(fk_tip(dict(zip(job.names, qp))), float)
            meas = np.asarray(fk_tip(dict(zip(job.names, q))), float)
            err = des - meas
            if len(ev_t):
                k = int(np.searchsorted(ev_t, el, side="right")) - 1
                layer = int(events[max(k, 0)][2])
            else:
                layer = -1
            dep = int(any(a <= el <= b for a, b in windows))
            state = "RUN" if el <= job.duration else "DONE"
            f = lambda v: repr(float(v))  # noqa: E731
            out.append(",".join([f(stamp), state, "0", *[f(x) for x in des], *[f(x) for x in meas], *[f(x) for x in err],
                                 *[f(x) for x in table_xyz], f(el), str(layer), str(dep)]))
        return out
