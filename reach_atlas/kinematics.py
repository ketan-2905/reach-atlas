"""Forward kinematics and the geometric Jacobian, from Denavit-Hartenberg parameters.

Standard DH convention. One joint contributes one 4x4 homogeneous transform:

    T_i = Rz(theta_i + offset) . Tz(d_i) . Tx(a_i) . Rx(alpha_i)

Everything downstream in this package is built on `link_frames`, which returns
the pose of every link origin in the base frame. Workspace sampling needs the
last one; self-collision needs all of them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DHLink:
    """One revolute joint. Lengths in metres, angles in radians."""
    a: float = 0.0          # link length      (along x_i)
    alpha: float = 0.0      # link twist       (about x_i)
    d: float = 0.0          # link offset      (along z_{i-1})
    theta_offset: float = 0.0
    radius: float = 0.04    # capsule radius used for self-collision


def dh_transform(link: DHLink, theta: float) -> np.ndarray:
    """The 4x4 homogeneous transform contributed by one joint."""
    t = theta + link.theta_offset
    ct, st = np.cos(t), np.sin(t)
    ca, sa = np.cos(link.alpha), np.sin(link.alpha)
    return np.array([
        [ct, -st * ca,  st * sa, link.a * ct],
        [st,  ct * ca, -ct * sa, link.a * st],
        [0.0,      sa,       ca,      link.d],
        [0.0,     0.0,      0.0,         1.0],
    ])


def link_frames(links: list[DHLink], q: np.ndarray,
                base: np.ndarray | None = None) -> np.ndarray:
    """Pose of every link origin in the base frame.

    Returns an (n+1, 4, 4) stack: index 0 is the base itself, index i is the
    frame after joint i, and the last entry is the end effector.
    """
    q = np.asarray(q, dtype=float)
    if q.shape != (len(links),):
        raise ValueError(f"expected {len(links)} joint values, got {q.shape}")
    T = np.eye(4) if base is None else np.asarray(base, dtype=float).copy()
    out = [T.copy()]
    for link, theta in zip(links, q):
        T = T @ dh_transform(link, theta)
        out.append(T.copy())
    return np.stack(out)


def forward_kinematics(links: list[DHLink], q: np.ndarray,
                       base: np.ndarray | None = None) -> np.ndarray:
    """End-effector pose as a 4x4 homogeneous transform."""
    return link_frames(links, q, base)[-1]


def ee_position(links: list[DHLink], q: np.ndarray,
                base: np.ndarray | None = None) -> np.ndarray:
    return forward_kinematics(links, q, base)[:3, 3]


def jacobian(links: list[DHLink], q: np.ndarray,
             base: np.ndarray | None = None) -> np.ndarray:
    """Geometric Jacobian, 6 x n, mapping joint rates to end-effector twist.

    For a revolute joint i with axis z_i at origin o_i, and end effector at p:
        linear  column = z_i x (p - o_i)
        angular column = z_i
    """
    frames = link_frames(links, q, base)
    p_ee = frames[-1][:3, 3]
    J = np.zeros((6, len(links)))
    for i in range(len(links)):
        z = frames[i][:3, 2]
        o = frames[i][:3, 3]
        J[:3, i] = np.cross(z, p_ee - o)
        J[3:, i] = z
    return J


def manipulability(links: list[DHLink], q: np.ndarray,
                   base: np.ndarray | None = None) -> float:
    """Yoshikawa's measure, sqrt(det(J J^T)).

    Near zero means the arm is close to a singularity: it has lost the ability
    to move the end effector in some direction regardless of joint speed. A
    policy whose predicted chunk passes through such a configuration will track
    badly even when every joint value is individually legal, which is why this
    is reported alongside the hard limit checks rather than folded into them.
    """
    J = jacobian(links, q, base)
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


def translation(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T
