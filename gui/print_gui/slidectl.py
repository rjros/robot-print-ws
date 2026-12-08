"""Drive the sliding work table from the GUI: publishes the commanded position (gz.msgs.Double) on the table's joint-controller topic
with the Python Gazebo bindings. The motion profiles match print_sim's table_slide node (which the GUI launch command switches off)."""
import math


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

    def target(self, now):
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
