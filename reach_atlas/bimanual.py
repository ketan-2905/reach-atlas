"""Where do you bolt the second arm?

Two arms sharing a table have to overlap enough to hand an object between
them, and not so much that they spend their time colliding or occluding each
other. This module sweeps candidate mounting geometries and reports, for each
one, the handover volume, a collision-risk estimate, and a single score.

The handover region is the intersection of the two reachable workspaces. The
collision risk is the fraction of randomly sampled joint-pair configurations
in which the two arms physically overlap. The scan is over separation distance
and yaw, because those are the two numbers a mounting plate actually fixes.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .collision import pair_collision
from .embodiment import Embodiment
from .kinematics import rotation_z, translation
from .workspace import Workspace, intersect, sample_workspace

SHARED_ORIGIN = np.array([-2.0, -2.0, -2.0])


@dataclass
class MountingCandidate:
    separation: float            # metres between the two bases
    yaw_deg: float               # inward yaw applied to each arm, degrees
    handover_volume: float       # m^3 both arms can reach
    left_volume: float
    right_volume: float
    overlap_fraction: float      # handover / smaller workspace
    collision_risk: float        # fraction of sampled joint pairs that overlap
    min_clearance: float         # metres, most negative = deepest interpenetration
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


def _mount(separation: float, yaw_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Two bases facing inward across a table, symmetric about the origin."""
    yaw = np.deg2rad(yaw_deg)
    left = translation(x=-separation / 2.0) @ rotation_z(yaw)
    right = translation(x=separation / 2.0) @ rotation_z(np.pi - yaw)
    return left, right


def collision_risk(left: Embodiment, right: Embodiment, *, n_pairs: int = 400,
                   seed: int = 0) -> tuple[float, float]:
    """Fraction of random joint-pair configurations in which the arms overlap.

    This is a geometric exposure measure over the whole joint space, not a
    prediction about a real task: a controller that keeps the arms apart will
    see far fewer collisions than this. It is comparable BETWEEN mounting
    candidates, which is all it is used for.
    """
    rng = np.random.default_rng(seed)
    radii_l = [l.radius for l in left.links]
    radii_r = [l.radius for l in right.links]
    hits = 0
    worst = np.inf
    for ql, qr in zip(left.sample_joints(rng, n_pairs), right.sample_joints(rng, n_pairs)):
        hit, clearance = pair_collision(left.frames(ql), radii_l, right.frames(qr), radii_r)
        hits += int(hit)
        worst = min(worst, clearance)
    return hits / n_pairs, (0.0 if worst is np.inf else float(worst))


def evaluate_mounting(emb: Embodiment, separation: float, yaw_deg: float, *,
                      n_samples: int = 8000, n_pairs: int = 300, voxel: float = 0.06,
                      seed: int = 0) -> MountingCandidate:
    base_l, base_r = _mount(separation, yaw_deg)
    left, right = emb.at_base(base_l), emb.at_base(base_r)

    ws_l = sample_workspace(left, n_samples=n_samples, voxel=voxel, seed=seed,
                            origin=SHARED_ORIGIN)
    ws_r = sample_workspace(right, n_samples=n_samples, voxel=voxel, seed=seed + 1,
                            origin=SHARED_ORIGIN)
    shared = intersect(ws_l, ws_r)
    handover = len(shared) * voxel ** 3
    smaller = min(ws_l.volume, ws_r.volume)
    risk, clearance = collision_risk(left, right, n_pairs=n_pairs, seed=seed + 2)

    # Reward shared volume, penalise geometric collision exposure. The weight
    # is a stated preference, not a measured constant: change it and the
    # ranking changes, which is why it lives here in the open.
    score = handover * (1.0 - risk)

    return MountingCandidate(
        separation=separation, yaw_deg=yaw_deg, handover_volume=handover,
        left_volume=ws_l.volume, right_volume=ws_r.volume,
        overlap_fraction=(handover / smaller if smaller > 0 else 0.0),
        collision_risk=risk, min_clearance=clearance, score=score,
    )


def scan_mountings(emb: Embodiment, separations: list[float], yaws: list[float],
                   **kwargs) -> list[MountingCandidate]:
    """Sweep the mounting grid, best score first."""
    out = [evaluate_mounting(emb, s, y, **kwargs) for s in separations for y in yaws]
    return sorted(out, key=lambda c: c.score, reverse=True)
