"""The embodiment registry.

An embodiment is one specific robot setup: these links, these joint limits,
this base pose, this gripper. Two embodiments with different joint counts
produce action vectors of different lengths, so a policy trained on one cannot
be pointed at the other without an explicit conversion. Keeping that in a
registry rather than in scattered constants is what stops arm A's data being
silently interpreted as arm B's.

`action_dim` is the number the rest of the package cares about: joints plus
one gripper channel. It is derived, never hand-written, so it cannot drift
away from the link list.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import DHLink, ee_position, link_frames, translation


@dataclass(frozen=True)
class Embodiment:
    name: str
    links: list[DHLink]
    joint_lower: np.ndarray          # radians, per joint
    joint_upper: np.ndarray
    velocity_limit: np.ndarray       # radians per second, per joint
    base: np.ndarray = field(default_factory=lambda: np.eye(4))
    has_gripper: bool = True
    ready: np.ndarray | None = None   # a known non-singular pose

    def __post_init__(self) -> None:
        n = len(self.links)
        for name_, arr in (("joint_lower", self.joint_lower),
                           ("joint_upper", self.joint_upper),
                           ("velocity_limit", self.velocity_limit)):
            if np.asarray(arr).shape != (n,):
                raise ValueError(f"{self.name}: {name_} must have {n} entries")
        if np.any(self.joint_lower >= self.joint_upper):
            raise ValueError(f"{self.name}: joint_lower must be below joint_upper")

    @property
    def n_joints(self) -> int:
        return len(self.links)

    @property
    def action_dim(self) -> int:
        """Length of one action vector: joints plus the gripper channel."""
        return self.n_joints + (1 if self.has_gripper else 0)

    def clamp(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, float), self.joint_lower, self.joint_upper)

    def within_limits(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, float)
        return (q >= self.joint_lower) & (q <= self.joint_upper)

    def home(self) -> np.ndarray:
        """A usable starting pose.

        Deliberately NOT the midpoint of the joint limits. On an arm with a
        spherical wrist the midpoint tends to align the last three axes, which
        is a singularity: manipulability is exactly zero there and every
        feasibility check on a chunk starting from it reports NEAR_SINGULAR.
        Each embodiment therefore declares a ready pose it is actually
        sensible to start from.
        """
        if self.ready is not None:
            return self.clamp(np.asarray(self.ready, float))
        return (self.joint_lower + self.joint_upper) / 2.0

    def frames(self, q: np.ndarray) -> np.ndarray:
        return link_frames(self.links, q, self.base)

    def ee(self, q: np.ndarray) -> np.ndarray:
        return ee_position(self.links, q, self.base)

    def sample_joints(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        return rng.uniform(self.joint_lower, self.joint_upper, size=(n, self.n_joints))

    def at_base(self, base: np.ndarray) -> "Embodiment":
        """The same arm bolted somewhere else. Used by the mounting study."""
        return Embodiment(self.name, self.links, self.joint_lower, self.joint_upper,
                          self.velocity_limit, np.asarray(base, float),
                          self.has_gripper, self.ready)


def _limits(n: int, lo: float, hi: float) -> np.ndarray:
    return np.full(n, lo), np.full(n, hi)


def six_dof_arm(name: str = "arm6", base: np.ndarray | None = None) -> Embodiment:
    """A generic 6-DoF arm with a spherical wrist. action_dim = 7."""
    links = [
        DHLink(a=0.000, alpha=np.pi / 2, d=0.1625, radius=0.06),
        DHLink(a=-0.425, alpha=0.0,      d=0.0,    radius=0.05),
        DHLink(a=-0.392, alpha=0.0,      d=0.0,    radius=0.045),
        DHLink(a=0.000, alpha=np.pi / 2, d=0.1333, radius=0.035),
        DHLink(a=0.000, alpha=-np.pi / 2, d=0.0997, radius=0.035),
        DHLink(a=0.000, alpha=0.0,       d=0.0996, radius=0.03),
    ]
    lo, hi = _limits(6, -2 * np.pi, 2 * np.pi)
    lo[1], hi[1] = -np.pi, 0.0        # shoulder cannot fold into the table
    ready = np.array([0.0, -1.2, 1.3, -1.6, -1.57, 0.8])
    return Embodiment(name, links, lo, hi, np.full(6, np.pi),
                      np.eye(4) if base is None else base, True, ready)


def seven_dof_arm(name: str = "arm7", base: np.ndarray | None = None) -> Embodiment:
    """A 7-DoF redundant arm. action_dim = 8, which is why you cannot
    concatenate its episodes with a 6-DoF arm's without a conversion."""
    links = [
        DHLink(a=0.0, alpha=-np.pi / 2, d=0.333, radius=0.06),
        DHLink(a=0.0, alpha=np.pi / 2,  d=0.0,   radius=0.055),
        DHLink(a=0.0825, alpha=np.pi / 2, d=0.316, radius=0.05),
        DHLink(a=-0.0825, alpha=-np.pi / 2, d=0.0, radius=0.045),
        DHLink(a=0.0, alpha=np.pi / 2,  d=0.384, radius=0.04),
        DHLink(a=0.088, alpha=np.pi / 2, d=0.0,  radius=0.035),
        DHLink(a=0.0, alpha=0.0,        d=0.107, radius=0.03),
    ]
    lo = np.array([-2.90, -1.76, -2.90, -3.07, -2.90, -0.02, -2.90])
    hi = np.array([2.90, 1.76, 2.90, -0.07, 2.90, 3.75, 2.90])
    ready = np.array([0.0, -0.78, 0.0, -2.36, 0.0, 1.57, 0.78])
    return Embodiment(name, links, lo, hi, np.full(7, 2.0),
                      np.eye(4) if base is None else base, True, ready)


REGISTRY: dict[str, callable] = {
    "arm6": six_dof_arm,
    "arm7": seven_dof_arm,
}


def get(name: str, base: np.ndarray | None = None) -> Embodiment:
    if name not in REGISTRY:
        raise KeyError(f"unknown embodiment {name!r}; registered: {sorted(REGISTRY)}")
    return REGISTRY[name](name, base)
