"""Prediction: predict(objects, ref) -> objects, with `future` set where constant velocity is not
enough. future holds the positions after 0, 0.5, 1.0 ... seconds (see Box.motion).
"""
from dataclasses import replace

import numpy as np

from ..geometry import FUTURE_STEP, wrap
from ..registry import register


@register('prediction', 'constant_velocity')
class ConstantVelocity:
    """Everything keeps its speed and direction. Good for a second or two."""

    def predict(self, objects, ref):
        return [replace(o, future=None) for o in objects]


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
