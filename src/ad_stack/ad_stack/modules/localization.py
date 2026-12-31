"""Localization: reset(state), then step(dt, meas) -> State.

meas = {'v': speed, 'yaw_rate': rate, 'gnss': (x, y) or None, 'truth': State}
"""
import copy

import numpy as np

from ..geometry import State, wrap
from ..registry import register


@register('localization', 'ground_truth')
class GroundTruth:
    """Perfect pose. Use it to study the other modules in isolation."""

    def reset(self, state):
        pass

    def step(self, dt, meas):
        return copy.copy(meas['truth'])


@register('localization', 'dead_reckoning')
class DeadReckoning:
    """Integrates wheel speed and gyro only, so the error grows without bound."""

    def reset(self, state):
        self.x = np.array([state.x, state.y, state.yaw])

    def _predict(self, dt, v, w):
        yaw = self.x[2] + w * dt / 2
        self.x = self.x + dt * np.array([v * np.cos(yaw), v * np.sin(yaw), w])

    def step(self, dt, meas):
        self._predict(dt, meas['v'], meas['yaw_rate'])
        return State(self.x[0], self.x[1], wrap(self.x[2]), meas['v'])


@register('localization', 'ekf')
class Ekf(DeadReckoning):
    """Extended Kalman filter: dead reckoning corrected by GNSS positions."""

    def __init__(self, sigma_v=0.1, sigma_yaw_rate=0.01, sigma_gnss=0.4):
        self.q = np.diag([sigma_v ** 2, sigma_yaw_rate ** 2])
        self.r = np.eye(2) * sigma_gnss ** 2

    def reset(self, state):
        super().reset(state)
        self.P = np.diag([0.04, 0.04, 1e-4])

    def step(self, dt, meas):
        v, yaw = meas['v'], self.x[2]
        self._predict(dt, v, meas['yaw_rate'])
        F = np.array([[1, 0, -v * dt * np.sin(yaw)], [0, 1, v * dt * np.cos(yaw)], [0, 0, 1]])
        G = dt * np.array([[np.cos(yaw), 0], [np.sin(yaw), 0], [0, 1]])
        self.P = F @ self.P @ F.T + G @ self.q @ G.T
        if meas['gnss'] is not None:
            H = np.eye(2, 3)
            K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + self.r)
            self.x = self.x + K @ (np.asarray(meas['gnss']) - self.x[:2])
            self.P = (np.eye(3) - K @ H) @ self.P
        return State(self.x[0], self.x[1], wrap(self.x[2]), v)
