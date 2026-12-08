"""Drive the sliding work table from the GUI: publishes the commanded position (gz.msgs.Double) on the table's joint-controller topic
with the Python Gazebo bindings. The motion profiles match print_sim's table_slide node (which the GUI launch command switches off)."""
import math
from collections import namedtuple


def profile_value(t, kind, amplitude, period, speed):
    """Commanded offset (m) t seconds after start. sine: amplitude*sin(2 pi t/period) · ramp: triangle wave between -amplitude and
    +amplitude at `speed` m/s · anything else: 0."""
    if t <= 0 or amplitude <= 0:
        return 0.0
    if kind == "sine":
        return amplitude * math.sin(2.0 * math.pi * t / max(period, 1e-6))
    if kind == "ramp":
        u = (max(speed, 1e-6) * t) % (4.0 * amplitude)
        return u if u < amplitude else (2.0 * amplitude - u if u < 3.0 * amplitude else u - 4.0 * amplitude)
    return 0.0


Step = namedtuple("Step", "layer mm speed time")     # speed in mm/s or time in s for the move, None = the default speed


def parse_program(text):
    """'3:10, 6:0@5, 10:-10@2s' -> Steps sorted by layer: from that layer on the table is jogged to that many mm. An optional @ part says how:
    '@5' or '@5mm/s' = at 5 mm/s, '@2s' = in 2 s; without it the default ramp speed is used. Empty text gives [].
    Raises ValueError with a readable message."""
    prog = {}
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        head, _, how = part.partition("@")
        if ":" not in head:
            raise ValueError("'%s' is not layer:mm" % part)
        a, b = head.split(":", 1)
        try:
            layer, mm = int(a.strip()), float(b.strip())
        except ValueError:
            raise ValueError("'%s' is not layer:mm" % part) from None
        speed = time = None
        how = how.strip().lower().replace(" ", "")
        if how:
            try:
                if how.endswith("mm/s"):
                    speed = float(how[:-4])
                elif how.endswith("s"):
                    time = float(how[:-1])
                else:
                    speed = float(how)
            except ValueError:
                raise ValueError("'%s': after @ give mm/s (@5) or seconds (@2s)" % part) from None
            if (speed if speed is not None else time) <= 0:
                raise ValueError("'%s': the speed or time must be above 0" % part)
        prog[layer] = Step(layer, mm, speed, time)
    return sorted(prog.values())


def program_target(prog, layer):
    """The Step asked while printing `layer`: the entry of the highest listed layer <= layer; None before the first entry."""
    step = None
    for st in prog:
        if st.layer <= layer:
            step = st
    return step


PRESETS = (("step", "Paper: 50 mm step at mid-height (1.8 s)"),
           ("continuous", "Paper: +100 mm then -200 mm at 7.5 mm/s"))


def preset_text(kind, layers):
    """Jog program text for a preset of the ISARC experiments, placed on the printed `layers` (contract layer numbers, ascending).
    step: the table moves 50 mm in 1.8 s at about half of the part's height. continuous: +100 mm from the first layer, then to -100 mm
    (that is -200 mm of travel) from the third layer on, both at 7.5 mm/s (the paper does not say where the turn-around happens)."""
    layers = list(layers)
    if not layers:
        raise ValueError("no layers")
    if kind == "step":
        return "%d:50@1.8s" % layers[len(layers) // 2]
    if kind == "continuous":
        turn = layers[min(2, len(layers) - 1)]
        return "%d:100@7.5" % layers[0] if turn == layers[0] else "%d:100@7.5, %d:-100@7.5" % (layers[0], turn)
    raise ValueError("unknown preset %s" % kind)


def step_speed(step, current_mm, default_mm_s):
    """Speed (mm/s) for a move from current_mm to the step's jog: its own speed, or distance / time, or the default."""
    if step.time:
        return max(abs(step.mm - current_mm) / step.time, 1e-3)
    return step.speed if step.speed else default_mm_s


class SlideDriver:
    """`transport` is None to try the Python bindings, or an object with advertise(topic, type) -> publisher (tests)."""

    def __init__(self, topic="/table/slide/cmd_pos", limit=0.20, transport=None):
        self.topic, self.limit = topic, limit
        self.pub, self.msg_type, self.error = None, None, None
        try:
            if transport is None:
                import gz.transport13 as gt
                from gz.msgs10.double_pb2 import Double
                transport = gt.Node()
                self.msg_type = Double
            else:
                self.msg_type = transport.msg_type
            self.pub = transport.advertise(topic, self.msg_type)
            if not self.pub:
                raise RuntimeError("advertise failed")
        except Exception as e:  # noqa: BLE001
            self.pub, self.error = None, "Python Gazebo bindings not usable (%s)" % e
        self.running, self.t0, self.kind = False, 0.0, "sine"
        self.amplitude, self.period, self.speed, self.jog, self.last = 0.05, 12.0, 0.02, 0.0, 0.0
        self.goal, self.goal_speed, self.t_prev = None, 0.02, None

    @property
    def ok(self):
        return self.pub is not None

    def start(self, now, kind, amplitude, period, speed):
        self.kind, self.amplitude, self.period, self.speed = kind, min(amplitude, self.limit), period, speed
        self.t0, self.running = now, kind in ("sine", "ramp")

    def stop(self):
        self.running = False

    def set_jog(self, x):
        self.jog = max(-self.limit, min(self.limit, x))
        self.running = False
        self.goal = None

    def goto(self, x, speed):
        """Move the jog to x (m) at `speed` (m/s), a ramp instead of a step."""
        self.goal, self.goal_speed, self.running = max(-self.limit, min(self.limit, x)), max(speed, 1e-4), False

    def target(self, now):
        if self.goal is not None:
            dt = 0.0 if self.t_prev is None else max(0.0, now - self.t_prev)
            step = self.goal_speed * dt
            self.jog = self.goal if abs(self.goal - self.jog) <= step else self.jog + math.copysign(step, self.goal - self.jog)
            if self.jog == self.goal:
                self.goal = None
            self.t_prev = now
            return max(-self.limit, min(self.limit, self.jog))
        self.t_prev = None
        v = profile_value(now - self.t0, self.kind, self.amplitude, self.period, self.speed) if self.running else self.jog
        return max(-self.limit, min(self.limit, v))

    def tick(self, now):
        """Send the current target (call at ~50 Hz). Returns the value sent, or None without bindings."""
        if not self.ok:
            return None
        v = self.target(now)
        if self.running:
            self.jog = v           # stopping holds the table where it is
        m = self.msg_type()
        m.data = float(v)
        self.pub.publish(m)
        self.last = v
        return v
