"""Numbers about a running node, for PlotJuggler, rqt_plot and rqt_runtime_monitor."""
import time

import numpy as np
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from std_msgs.msg import Float64


class Monitor:
    """monitor.add(delay_ms=..., objects=...) after every result. Once per second the medians and the
    output rate go to /diagnostics; a node without results reports a warning.

    monitor.plot(speed=...) publishes each value at once on debug/<name>, for curves.
    """

    def __init__(self, node, hint='no input yet'):
        self.node, self.hint, self.rows, self.plots = node, hint, [], {}
        self.pub = node.create_publisher(DiagnosticArray, '/diagnostics', 10)
        self.start = time.monotonic()
        node.create_timer(1.0, self.publish)

    def add(self, **values):
        self.rows.append(values)

    def plot(self, **values):
        for name, value in values.items():
            if name not in self.plots:
                self.plots[name] = self.node.create_publisher(Float64, f'debug/{name}', 10)
            self.plots[name].publish(Float64(data=float(value)))

    def publish(self):
        rows, self.rows = self.rows, []
        now = time.monotonic()
        rate, self.start = len(rows) / (now - self.start), now
        status = DiagnosticStatus(name=self.node.get_fully_qualified_name().lstrip('/'),
                                  level=DiagnosticStatus.OK if rows else DiagnosticStatus.WARN,
                                  message='running' if rows else self.hint)
        values = {'rate_hz': rate}
        for key in rows[-1] if rows else ():
            values[key] = float(np.median([r[key] for r in rows if key in r]))
        status.values = [KeyValue(key=k, value=f'{v:.2f}') for k, v in values.items()]
        msg = DiagnosticArray(status=[status])
        msg.header.stamp = self.node.get_clock().now().to_msg()
        self.pub.publish(msg)
