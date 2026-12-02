"""Self-collision as capsule overlap between non-adjacent links.

Each link is the segment between two consecutive frame origins, inflated by
its radius. Two links collide when the shortest distance between their
segments is below the sum of their radii. Adjacent links are skipped: they
share an origin by construction and would always report a hit.

This is a conservative geometric proxy, not a mesh collision check. It is
enough to reject an action chunk that folds an arm into itself, and it is
enough to decide whether two arms can share a workspace.
"""
from __future__ import annotations

import numpy as np


def segment_distance(p1: np.ndarray, q1: np.ndarray,
                     p2: np.ndarray, q2: np.ndarray) -> float:
    """Shortest distance between segment p1-q1 and segment p2-q2."""
    d1, d2 = q1 - p1, q2 - p2
    r = p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    eps = 1e-12

    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, np.clip(f / e, 0.0, 1.0)
    else:
        c = d1 @ r
        if e <= eps:
            t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
        else:
            b = d1 @ d2
            denom = a * e - b * b
            s = np.clip((b * f - c * e) / denom, 0.0, 1.0) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return float(np.linalg.norm((p1 + s * d1) - (p2 + t * d2)))


def _segments(frames: np.ndarray, radii: list[float]):
    """Yield (start, end, radius, link_index) for each link with real length.

    The link index is the ORIGINAL one. Zero-length links are dropped (a joint
    whose a and d are both zero adds no segment), and if adjacency were judged
    by position in the filtered list instead, the two links either side of a
    dropped one would look non-adjacent and be checked against each other.
    They share an origin, so they would always report a collision.
    """
    for i in range(len(frames) - 1):
        a, b = frames[i][:3, 3], frames[i + 1][:3, 3]
        if np.linalg.norm(b - a) > 1e-9:
            yield a, b, radii[i], i


def self_collision(frames: np.ndarray, radii: list[float],
                   skip_adjacent: int = 2) -> tuple[bool, float]:
    """Does this configuration collide with itself? Returns (hit, min clearance)."""
    segs = list(_segments(frames, radii))
    worst = np.inf
    hit = False
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a1, b1, r1, li = segs[i]
            a2, b2, r2, lj = segs[j]
            if lj - li <= skip_adjacent:
                continue
            clearance = segment_distance(a1, b1, a2, b2) - (r1 + r2)
            worst = min(worst, clearance)
            if clearance < 0.0:
                hit = True
    return hit, (0.0 if worst is np.inf else float(worst))


def pair_collision(frames_a: np.ndarray, radii_a: list[float],
                   frames_b: np.ndarray, radii_b: list[float]) -> tuple[bool, float]:
    """Collision between two different arms. Every pair is checked: nothing
    is adjacent across two separate bodies."""
    segs_a = list(_segments(frames_a, radii_a))
    segs_b = list(_segments(frames_b, radii_b))
    worst = np.inf
    hit = False
    for a1, b1, r1, _ in segs_a:
        for a2, b2, r2, _ in segs_b:
            clearance = segment_distance(a1, b1, a2, b2) - (r1 + r2)
            worst = min(worst, clearance)
            if clearance < 0.0:
                hit = True
    return hit, (0.0 if worst is np.inf else float(worst))
