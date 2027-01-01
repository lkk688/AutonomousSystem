"""Control.

lateral:      steer(ego, path, dt) -> front wheel angle
longitudinal: accel(ego, accel_ref, speed_ref, dt) -> acceleration command
"""
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import lsq_linear

from ..geometry import MAX_STEER, WHEELBASE, wrap
from ..registry import register


def tracking_error(ego, path):
    """Return s, lateral error (left positive), heading error and path curvature."""
    s, e = path.project(ego.x, ego.y)
    _, _, yaw, kappa = path.at(s)
    return s, e, wrap(ego.yaw - yaw), kappa


def _limit(steer):
    return float(np.clip(steer, -MAX_STEER, MAX_STEER))


@register('lateral', 'pid')
class LateralPid:
    """PID on lateral error plus heading damping. No model and no preview."""

    def __init__(self, kp=0.12, ki=0.01, k_heading=0.8):
        self.kp, self.ki, self.kh, self.i = kp, ki, k_heading, 0.0

    def steer(self, ego, path, dt):
        _, e, he, _ = tracking_error(ego, path)
        self.i = float(np.clip(self.i + e * dt, -5, 5))
        return _limit(-(self.kp * e + self.ki * self.i + self.kh * he))


@register('lateral', 'pure_pursuit')
class PurePursuit:
    """Steers along the arc through a point ahead on the path (Coulter, 1992)."""

    def __init__(self, lookahead_time=0.8, min_lookahead=4.0):
        self.t, self.min = lookahead_time, min_lookahead

    def steer(self, ego, path, dt):
        s, _ = path.project(ego.x, ego.y)
        x, y, _, _ = path.at(s + max(self.min, self.t * ego.v))
        alpha = np.arctan2(y - ego.y, x - ego.x) - ego.yaw
        dist = max(np.hypot(x - ego.x, y - ego.y), 1.0)
        return _limit(np.arctan(2 * WHEELBASE * np.sin(alpha) / dist))


@register('lateral', 'stanley')
class Stanley:
    """Heading error plus a front-axle cross-track term (Hoffmann et al., 2007)."""

    def __init__(self, k=1.2, softening=1.0):
        self.k, self.soft = k, softening

    def steer(self, ego, path, dt):
        fx = ego.x + WHEELBASE * np.cos(ego.yaw)
        fy = ego.y + WHEELBASE * np.sin(ego.yaw)
        s, e = path.project(fx, fy)
        return _limit(-wrap(ego.yaw - path.at(s)[2]) - np.arctan(self.k * e / (self.soft + ego.v)))


@register('lateral', 'lqr')
class Lqr:
    """Discrete LQR on [lateral error, heading error] with curvature feedforward."""

    def __init__(self, q_lateral=1.0, q_heading=2.0, r=8.0):
        self.Q, self.R = np.diag([q_lateral, q_heading]), np.array([[r]])

    def steer(self, ego, path, dt):
        _, e, he, kappa = tracking_error(ego, path)
        v = max(ego.v, 1.0)
        A = np.array([[1, v * dt], [0, 1]])
        B = np.array([[0], [v * dt / WHEELBASE]])
        P = solve_discrete_are(A, B, self.Q, self.R)
        K = np.linalg.solve(self.R + B.T @ P @ B, B.T @ P @ A)
        return _limit(np.arctan(WHEELBASE * kappa) - (K @ [e, he])[0])


@register('lateral', 'mpc')
class Mpc:
    """Linear MPC: previews curvature and respects the steering limit inside the solver."""

    def __init__(self, horizon=15, step=0.1, q_lateral=1.0, q_heading=2.0, r=0.5, r_rate=20.0):
        self.n, self.h = horizon, step
        self.wq = np.sqrt([q_lateral, q_heading])
        self.wr, self.wd, self.last = np.sqrt(r), np.sqrt(r_rate), 0.0

    def steer(self, ego, path, dt):
        s, e, he, _ = tracking_error(ego, path)
        v, n, h = max(ego.v, 1.0), self.n, self.h
        kappa = path.at(s + v * h * np.arange(n))[3]
        A = np.array([[1, v * h], [0, 1]])
        B = np.array([0, v * h / WHEELBASE])
        # Roll out x[k+1] = A x[k] + B u[k] - [0, v h kappa[k]] as x = M u + c.
        M, c = np.zeros((2, n)), np.array([e, he])
        rows, rhs = [], []
        for k in range(n):
            M, c = A @ M, A @ c - np.array([0, v * h * kappa[k]])
            M[:, k] += B
            rows.append(self.wq[:, None] * M)
            rhs.append(-self.wq * c)
        # Penalise deviation from the feedforward angle, and the steering rate.
        rows.append(self.wr * np.eye(n))
        rhs.append(self.wr * WHEELBASE * kappa)
        rows.append(self.wd * (np.eye(n) - np.eye(n, k=-1)))
        rhs.append(self.wd * np.r_[self.last, np.zeros(n - 1)])
        sol = lsq_linear(np.vstack(rows), np.concatenate(rhs), (-MAX_STEER, MAX_STEER))
        self.last = _limit(sol.x[0])
        return self.last


@register('longitudinal', 'feedforward')
class Feedforward:
    """Sends the planned acceleration straight to the vehicle."""

    def accel(self, ego, accel_ref, speed_ref, dt):
        return accel_ref


@register('longitudinal', 'pid')
class LongitudinalPid:
    """Planned acceleration plus PI feedback on the speed error."""

    def __init__(self, kp=0.3, ki=0.05):
        self.kp, self.ki, self.i, self.prev = kp, ki, 0.0, None

    def accel(self, ego, accel_ref, speed_ref, dt):
        # Compare with where the previous command should have taken us.
        err = 0.0 if self.prev is None else self.prev - ego.v
        self.i = float(np.clip(self.i + err * dt, -2, 2))
        self.prev = max(0.0, ego.v + accel_ref * dt)
        return accel_ref + self.kp * err + self.ki * self.i
