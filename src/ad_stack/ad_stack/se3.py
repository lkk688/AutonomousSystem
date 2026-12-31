"""Rigid-body math on 4x4 matrices. Tangent vectors are [translation, rotation]."""
import numpy as np
from scipy.spatial.transform import Rotation


def skew(v):
    v = np.asarray(v)
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    return out - np.swapaxes(out, -1, -2)


def make(rotation, translation):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, translation
    return T


def from_rpy(x, y, z, roll, pitch, yaw):
    """Pose from metres and degrees."""
    return make(Rotation.from_euler('xyz', [roll, pitch, yaw], degrees=True).as_matrix(),
                [x, y, z])


def inv(T):
    R = T[:3, :3].T
    return make(R, -R @ T[:3, 3])


def normalize(T):
    """Remove round-off from the rotation.

    inv() uses R^T, which is only the inverse of an exactly orthogonal R. Predicting
    T1 @ inv(T0) @ T1 multiplies any violation by about 2.4 per step, so an error of 1e-16
    ruins the pose after some 40 frames unless it is removed.
    """
    return make(Rotation.from_matrix(T[:3, :3]).as_matrix(), T[:3, 3])


def apply(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def _left_jacobian(w):
    a, K = np.linalg.norm(w), skew(w)
    if a < 1e-6:
        return np.eye(3) + K / 2
    return np.eye(3) + (1 - np.cos(a)) / a ** 2 * K + (a - np.sin(a)) / a ** 3 * K @ K


def exp(xi):
    xi = np.asarray(xi, float)
    return make(Rotation.from_rotvec(xi[3:]).as_matrix(), _left_jacobian(xi[3:]) @ xi[:3])


def log(T):
    w = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    return np.r_[np.linalg.solve(_left_jacobian(w), T[:3, 3]), w]


def adjoint(T):
    R = T[:3, :3]
    return np.block([[R, skew(T[:3, 3]) @ R], [np.zeros((3, 3)), R]])


def angle(T):
    return float(np.linalg.norm(Rotation.from_matrix(T[:3, :3]).as_rotvec()))
