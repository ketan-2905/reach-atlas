"""Is this predicted action chunk physically executable?

A manipulation policy emits a chunk: several future actions at once, each a
joint vector plus a gripper channel. Nothing in the model guarantees the chunk
is executable. It can leave joint limits, demand impossible joint speeds, fold
the arm into itself, or pass through a singularity where tracking collapses.

Checking a chunk before it reaches a controller turns a silent tracking
failure into a named, attributable rejection. The verdict carries which step
failed and why, so a run can be debugged rather than guessed at.

Checks run cheapest first and the reason reported is the first one to fail.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .collision import self_collision
from .embodiment import Embodiment
from .kinematics import manipulability

OK = "OK"
WRONG_ACTION_DIM = "WRONG_ACTION_DIM"
JOINT_LIMIT = "JOINT_LIMIT_VIOLATION"
VELOCITY_LIMIT = "VELOCITY_LIMIT_VIOLATION"
SELF_COLLISION = "SELF_COLLISION"
NEAR_SINGULAR = "NEAR_SINGULAR"

REASONS = (OK, WRONG_ACTION_DIM, JOINT_LIMIT, VELOCITY_LIMIT, SELF_COLLISION, NEAR_SINGULAR)


@dataclass
class StepVerdict:
    step: int
    reason: str
    detail: str
    manipulability: float = 0.0
    clearance: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChunkVerdict:
    embodiment: str
    n_steps: int
    feasible: bool
    first_failure: int | None
    reasons: dict[str, int] = field(default_factory=dict)
    steps: list[StepVerdict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"embodiment": self.embodiment, "n_steps": self.n_steps,
                "feasible": self.feasible, "first_failure": self.first_failure,
                "reasons": self.reasons, "steps": [s.to_dict() for s in self.steps]}


def check_chunk(emb: Embodiment, chunk: np.ndarray, *, dt: float = 0.1,
                singularity_threshold: float = 1e-3,
                check_collision: bool = True) -> ChunkVerdict:
    """Validate an (T, action_dim) chunk of absolute joint targets.

    The trailing gripper channel is carried but not kinematically checked:
    it is not a joint and has no reach, speed or collision meaning here.
    """
    chunk = np.asarray(chunk, dtype=float)
    if chunk.ndim != 2:
        raise ValueError(f"chunk must be 2-D (T, action_dim), got shape {chunk.shape}")

    if chunk.shape[1] != emb.action_dim:
        v = StepVerdict(0, WRONG_ACTION_DIM,
                        f"{emb.name} expects action_dim {emb.action_dim} "
                        f"({emb.n_joints} joints"
                        f"{' + gripper' if emb.has_gripper else ''}), got {chunk.shape[1]}")
        return ChunkVerdict(emb.name, len(chunk), False, 0, {WRONG_ACTION_DIM: 1}, [v])

    joints = chunk[:, :emb.n_joints]
    radii = [l.radius for l in emb.links]
    steps: list[StepVerdict] = []
    counts: dict[str, int] = {}
    first_failure: int | None = None

    for t, q in enumerate(joints):
        reason, detail, clearance = OK, "", 0.0

        bad = ~emb.within_limits(q)
        if bad.any():
            j = int(np.argmax(bad))
            reason = JOINT_LIMIT
            detail = (f"joint {j} at {q[j]:.3f} rad, limits "
                      f"[{emb.joint_lower[j]:.3f}, {emb.joint_upper[j]:.3f}]")
        elif t > 0:
            speed = np.abs(q - joints[t - 1]) / dt
            over = speed > emb.velocity_limit
            if over.any():
                j = int(np.argmax(over))
                reason = VELOCITY_LIMIT
                detail = (f"joint {j} needs {speed[j]:.2f} rad/s over dt={dt}, "
                          f"limit {emb.velocity_limit[j]:.2f}")

        w = manipulability(emb.links, q, emb.base)
        if reason == OK and check_collision:
            hit, clearance = self_collision(emb.frames(q), radii)
            if hit:
                reason = SELF_COLLISION
                detail = f"links interpenetrate by {abs(clearance):.4f} m"
        if reason == OK and w < singularity_threshold:
            reason = NEAR_SINGULAR
            detail = f"manipulability {w:.2e} below {singularity_threshold:.0e}"

        steps.append(StepVerdict(t, reason, detail, float(w), float(clearance)))
        counts[reason] = counts.get(reason, 0) + 1
        if reason != OK and first_failure is None:
            first_failure = t

    return ChunkVerdict(emb.name, len(joints), first_failure is None,
                        first_failure, counts, steps)


def repair_chunk(emb: Embodiment, chunk: np.ndarray, *, dt: float = 0.1) -> np.ndarray:
    """Clamp a chunk into joint and velocity limits, preserving the gripper channel.

    This fixes limit violations only. It cannot fix self-collision or a
    singularity, because both need a different path rather than a smaller
    step, so `check_chunk` should always be re-run on the result.
    """
    chunk = np.asarray(chunk, dtype=float).copy()
    if chunk.shape[1] != emb.action_dim:
        raise ValueError(f"expected action_dim {emb.action_dim}, got {chunk.shape[1]}")
    joints = emb.clamp(chunk[:, :emb.n_joints])
    for t in range(1, len(joints)):
        step = np.clip(joints[t] - joints[t - 1],
                       -emb.velocity_limit * dt, emb.velocity_limit * dt)
        joints[t] = emb.clamp(joints[t - 1] + step)
    chunk[:, :emb.n_joints] = joints
    return chunk
