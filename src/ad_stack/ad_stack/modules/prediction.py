"""Prediction: predict(objects, ref) -> objects, with `future` set where constant velocity is not
enough. future holds the positions after 0, 0.5, 1.0 ... seconds (see Box.motion).

A predictor with an attribute road_map gets the map, if there is one, and in `signals` the lights.
"""
from dataclasses import replace

import numpy as np

from ..geometry import FUTURE_STEP, Path, wrap
from ..registry import register


@register('prediction', 'constant_velocity')
class ConstantVelocity:
    """Everything keeps its speed and direction. Good for a second or two."""

    def predict(self, objects, ref):
        return [replace(o, future=None) for o in objects]


@register('prediction', 'network')
class FromNetwork:
    """Keeps the motion that a network predicted together with the detection (see sim_driver.py)."""

    def predict(self, objects, ref):
        return objects


@register('prediction', 'lane_follow')
class LaneFollowing:
    """Objects that move along the road follow its curves; sideways motion fades out after about
    `settle` seconds. Others, such as crossing pedestrians, keep their velocity.
    """

    def __init__(self, horizon=6.0, max_offset=6.0, max_angle=0.5, settle=1.5):
        self.t = np.arange(0, horizon + 1e-6, FUTURE_STEP)
        self.max_offset, self.max_angle, self.settle = max_offset, max_angle, settle

    def predict(self, objects, ref):
        return [replace(o, future=self._follow(o, ref)) for o in objects]

    def _follow(self, o, ref):
        speed = np.hypot(o.vx, o.vy)
        s, d = ref.project(o.x, o.y)
        if speed < 1.0 or abs(d) > self.max_offset or not 0 <= s <= ref.length:
            return None
        _, _, yaw, kappa = ref.at(s)
        angle = wrap(np.arctan2(o.vy, o.vx) - yaw)
        if min(abs(angle), np.pi - abs(angle)) > self.max_angle:
            return None
        along = s + speed * np.cos(angle) / max(1 - kappa * d, 0.2) * self.t
        if along.min() < 0 or along.max() > ref.length:    # the road is not known that far
            return None
        aside = d + speed * np.sin(angle) * self.settle * (1 - np.exp(-self.t / self.settle))
        return ref.to_xy(along, aside)


@register('prediction', 'lane_map')
class MapFollowing:
    """Objects follow the lane of the map they are in, and go straight on where it forks. They are
    expected to stop at a red light or a stop sign, unless they are too fast to do so.
    """

    road_map, signals = None, {}

    def __init__(self, horizon=6.0, max_decel=3.5):
        self.t, self.max_decel = np.arange(0, horizon + 1e-6, FUTURE_STEP), max_decel
        self.without_map, self.paths = LaneFollowing(horizon), {}

    def predict(self, objects, ref):
        if self.road_map is None:
            return self.without_map.predict(objects, ref)
        return [replace(o, future=self._follow(o)) for o in objects]

    def _follow(self, o):
        speed = np.hypot(o.vx, o.vy)
        found = self.road_map.lanes_of(o) if speed > 1.0 else ()
        if not found:
            return None
        # Inside a junction lanes overlap: take the one whose direction fits best.
        heading = np.arctan2(o.vy, o.vx)
        name, s, d = min(found, key=lambda f: abs(f[2]) + 3 * abs(wrap(
            heading - self.road_map.lanes[f[0]].path.at(f[1])[2])))
        lane, along = self.road_map.lanes[name], s + speed * self.t
        front = lane.path.length - s - o.length / 2
        stops = lane.stop_sign or self.signals.get(lane.light, 'green') != 'green'
        if stops and front > 0 and speed ** 2 / (2 * front) < self.max_decel:
            # Constant braking to the line, but not before it is needed.
            decel = max(speed ** 2 / (2 * front), 1.5)
            brake = max(0.0, (front - speed ** 2 / (2 * decel)) / speed)
            u = np.clip(self.t - brake, 0, speed / decel)
            along = s + speed * np.minimum(self.t, brake) + speed * u - decel * u ** 2 / 2
        path = self._path(name)
        if along[-1] > path.length:
            return None
        return path.to_xy(along, d * np.exp(-self.t / 1.5))

    def _path(self, name):
        """The lane and about 80 m of what follows, always the straightest way."""
        if name not in self.paths:
            lanes, xy, length, here = self.road_map.lanes, [], 0.0, name
            while here and length < lanes[name].path.length + 80:
                xy.append(lanes[here].path.xy[bool(xy):])
                length += lanes[here].path.length
                here = min(self.road_map.next[here], key=lambda n: abs(lanes[n].turn), default=None)
            self.paths[name] = Path(np.concatenate(xy))
        return self.paths[name]
