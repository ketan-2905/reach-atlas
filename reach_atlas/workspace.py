"""Reachable workspace by Monte Carlo sampling, voxelised.

Sample joint configurations uniformly inside the limits, run forward
kinematics, discard self-colliding ones, and bin the end-effector positions
into a voxel grid. The occupied voxels approximate the reachable set.

Monte Carlo rather than an analytic envelope because the envelope of a
6- or 7-DoF arm with asymmetric joint limits and self-collision has no
convenient closed form, and because a voxel grid is directly intersectable,
which is what the bimanual study needs.

Sampling is uniform in JOINT space, not in task space, so voxel occupancy
answers "is this point reachable", not "how likely is the arm to be here".
Occupancy counts are therefore deliberately not reported as a density.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .collision import self_collision
from .embodiment import Embodiment


@dataclass
class Workspace:
    embodiment: str
    voxel: float
    origin: np.ndarray            # (3,) world coords of voxel index (0,0,0)
    occupied: set[tuple[int, int, int]]
    n_samples: int
    n_rejected_collision: int
    seed: int

    @property
    def volume(self) -> float:
        """Occupied volume in cubic metres."""
        return len(self.occupied) * self.voxel ** 3

    def points(self) -> np.ndarray:
        """Voxel centres in world coordinates."""
        if not self.occupied:
            return np.zeros((0, 3))
        idx = np.array(sorted(self.occupied), dtype=float)
        return self.origin + (idx + 0.5) * self.voxel

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.points()
        if len(p) == 0:
            return np.zeros(3), np.zeros(3)
        return p.min(axis=0), p.max(axis=0)

    def contains(self, point: np.ndarray) -> bool:
        idx = np.floor((np.asarray(point, float) - self.origin) / self.voxel).astype(int)
        return tuple(idx) in self.occupied


def sample_workspace(emb: Embodiment, *, n_samples: int = 20000, voxel: float = 0.05,
                     seed: int = 0, origin: np.ndarray | None = None,
                     check_collision: bool = True) -> Workspace:
    rng = np.random.default_rng(seed)
    origin = np.array([-2.0, -2.0, -2.0]) if origin is None else np.asarray(origin, float)
    radii = [l.radius for l in emb.links]

    occupied: set[tuple[int, int, int]] = set()
    rejected = 0
    for q in emb.sample_joints(rng, n_samples):
        frames = emb.frames(q)
        if check_collision and self_collision(frames, radii)[0]:
            rejected += 1
            continue
        idx = np.floor((frames[-1][:3, 3] - origin) / voxel).astype(int)
        occupied.add((int(idx[0]), int(idx[1]), int(idx[2])))

    return Workspace(emb.name, voxel, origin, occupied, n_samples, rejected, seed)


def intersect(a: Workspace, b: Workspace) -> set[tuple[int, int, int]]:
    """Voxels both arms can reach. Requires a shared grid."""
    if abs(a.voxel - b.voxel) > 1e-12 or not np.allclose(a.origin, b.origin):
        raise ValueError("workspaces must share a voxel size and origin to intersect")
    return a.occupied & b.occupied
