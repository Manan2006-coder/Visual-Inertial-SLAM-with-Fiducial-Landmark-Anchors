"""SE(3) and SO(3) rigid-body transformation utilities."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def se3_inv(T: np.ndarray) -> np.ndarray:
    """Fast inverse of a 4x4 SE(3) homogeneous transformation matrix."""
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=float)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def se3_to_vec6(T: np.ndarray) -> np.ndarray:
    """Convert 4x4 SE(3) matrix to 6-vector [tx, ty, tz, rx, ry, rz] (axis-angle)."""
    t = T[:3, 3]
    rvec = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    return np.concatenate([t, rvec])


def vec6_to_se3(vec6: np.ndarray) -> np.ndarray:
    """Convert 6-vector [tx, ty, tz, rx, ry, rz] to 4x4 SE(3) matrix."""
    T = np.eye(4, dtype=float)
    T[:3, :3] = Rotation.from_rotvec(vec6[3:6]).as_matrix()
    T[:3, 3] = vec6[0:3]
    return T


def se3_relative_residual(T_expected: np.ndarray, T_measured: np.ndarray) -> np.ndarray:
    """6-DoF tangent-space error vector between T_expected and T_measured."""
    T_err = se3_inv(T_measured) @ T_expected
    return se3_to_vec6(T_err)


def average_se3(transforms: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    """Weighted average of a small list of SE(3) poses (translation + Markley quaternion avg)."""
    if len(transforms) == 1:
        return transforms[0].copy()
    w = np.ones(len(transforms), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w = w / (np.sum(w) + 1e-12)

    t_avg = np.sum([wi * T[:3, 3] for wi, T in zip(w, transforms)], axis=0)
    M = np.zeros((4, 4), dtype=float)
    for wi, T in zip(w, transforms):
        q = Rotation.from_matrix(T[:3, :3]).as_quat()  # [x, y, z, w]
        M += wi * np.outer(q, q)
    eigvals, eigvecs = np.linalg.eigh(M)
    q_avg = eigvecs[:, int(np.argmax(eigvals))]

    out = np.eye(4, dtype=float)
    out[:3, :3] = Rotation.from_quat(q_avg).as_matrix()
    out[:3, 3] = t_avg
    return out


def interpolate_se3(T0: np.ndarray, T1: np.ndarray, alpha: float) -> np.ndarray:
    """Linearly interpolate translation and SLERP rotation between T0 and T1 for alpha in [0, 1]."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    t = (1.0 - alpha) * T0[:3, 3] + alpha * T1[:3, 3]
    R0 = Rotation.from_matrix(T0[:3, :3])
    R1 = Rotation.from_matrix(T1[:3, :3])
    # Relative rotation interpolation
    dR = R0.inv() * R1
    R_interp = R0 * Rotation.from_rotvec(alpha * dR.as_rotvec())
    out = np.eye(4, dtype=float)
    out[:3, :3] = R_interp.as_matrix()
    out[:3, 3] = t
    return out
