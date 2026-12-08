"""Record a servo run and save the results: the servo log rows of the run, a small meta file and the figure.

The servo node writes /tmp/servo_log.csv (one row per control tick while engaged). The recorder remembers how many rows were
there when the run began, and on finish copies the rows after that into data/runs/<time>_<name>/ together with run.json (settings,
RMS and max tracking error) and run.png (scripts/plot_servo_run.py, skipped if matplotlib is missing)."""
import csv
import json
import os
import re
import sys
import time

from print_gui import paths

SERVO_LOG = "/tmp/servo_log.csv"


def count_rows(path):
    """Data rows in a servo log (header excluded); 0 when the file is missing."""
    try:
        with open(path) as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def slug(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("_")


def _plot(folder, label):
    """Make run.png. Returns ((rms, max) or None, error text or None)."""
    sys.path.insert(0, os.path.join(paths.WORKSPACE, "scripts"))
    try:
        import plot_servo_run as P
        log = os.path.join(folder, "servo_log.csv")
        P.plot([log], [label or "run"], os.path.join(folder, "run.png"))
        d = P.select(P.load(log))
        return P.stats(d) + tuple(P.axis_stats(d)), None
    except Exception as e:  # noqa: BLE001
        return None, "%s: %s" % (type(e).__name__, e)
    finally:
        sys.path.pop(0)


class RunRecorder:
    def __init__(self, src=SERVO_LOG):
        self.src = src
        self.active = False
        self.offset = 0
        self.meta = {}
        self.t0 = None
        self.last_plot_error = None

    def begin(self, meta=None):
        self.offset, self.meta, self.t0, self.active = count_rows(self.src), dict(meta or {}), time.time(), True

    def cancel(self):
        self.active = False

    def finish(self, out_root, name="", reason=""):
        """Save the run. Returns the folder, or None when nothing was recorded (not active, or no rows)."""
        if not self.active:
            return None
        self.active = False
        try:
            with open(self.src) as f:
                lines = f.read().splitlines()
        except OSError:
            return None
        if not lines or len(lines[1 + self.offset:]) < 2:
            return None
        folder = save_run(out_root, [lines[0]] + lines[1 + self.offset:], name, reason, dict(self.meta, started=time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(self.t0))))
        self.last_plot_error = LAST_PLOT_ERROR[0]
        return folder


LAST_PLOT_ERROR = [None]


def save_run(out_root, lines, name="", reason="", meta=None):
    """Write data/runs/<time>_<name>/ with servo_log.csv (header + rows as lines), run.json and run.png. Returns the folder."""
    folder = os.path.join(out_root, time.strftime("%Y%m%d_%H%M%S") + ("_" + slug(name) if slug(name) else ""))
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "servo_log.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    stats, plot_error = _plot(folder, name)
    LAST_PLOT_ERROR[0] = plot_error
    info = dict(meta or {}, name=name, reason=reason, rows=len(lines) - 1, plot_error=plot_error,
                rms_mm=None if stats is None else round(stats[0], 3), max_mm=None if stats is None else round(stats[1], 3),
                rms_xyz_mm=None if stats is None else [round(v, 3) for v in stats[2]],
                max_abs_xyz_mm=None if stats is None else [round(v, 3) for v in stats[3]])
    with open(os.path.join(folder, "run.json"), "w") as f:
        json.dump(info, f, indent=2)
    return folder
