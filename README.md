# reach-atlas

Forward kinematics, reachable-workspace sampling, bimanual mounting analysis,
and **feasibility checking for the action chunks a manipulation policy emits**.

Pure NumPy. No simulator, no URDF parser, no solver dependency.

---

## Why

A vision-language-action policy emits an **action chunk**: several future
timesteps at once, each a joint vector plus a gripper channel. Nothing in the
model guarantees that chunk is physically executable. It can leave the joint
limits, demand joint speeds the hardware cannot deliver, fold the arm into
itself, or pass through a singularity where the arm loses the ability to move
the end effector in some direction no matter how fast the joints turn.

When that happens the usual symptom is a policy that "tracks badly" — a vague
observation that explains nothing. `reach-atlas` turns it into a named,
attributable rejection: which step failed, which joint, and why.

It also answers the question that comes before any of that: **given this arm,
what can it actually reach, and where do you bolt the second one?**

---

## What it does

### 1. Kinematics (`kinematics.py`)

Standard Denavit-Hartenberg. One revolute joint contributes

```
T_i = Rz(theta_i + offset) . Tz(d_i) . Tx(a_i) . Rx(alpha_i)
```

`link_frames` returns the pose of *every* link origin, not just the end
effector, because self-collision needs the whole chain. On top of it:
the geometric Jacobian (`z_i x (p - o_i)` for the linear rows, `z_i` for the
angular rows) and Yoshikawa's manipulability measure `sqrt(det(J J^T))`.

Manipulability is reported alongside the hard limit checks rather than folded
into them, because a configuration can be perfectly legal joint-by-joint and
still be a place you do not want a trajectory to pass through.

### 2. Embodiment registry (`embodiment.py`)

An embodiment is one specific setup: these links, these joint limits, these
velocity limits, this base pose, this gripper. Two embodiments with different
joint counts emit action vectors of different lengths, so a policy trained on
one cannot be pointed at the other without an explicit conversion.

`action_dim` is **derived** from the link list, never hand-written, so it
cannot drift:

```
arm6  ->  6 joints + gripper  ->  action_dim 7
arm7  ->  7 joints + gripper  ->  action_dim 8
```

Each embodiment declares a `ready` pose. This is deliberately *not* the
midpoint of the joint limits: on an arm with a spherical wrist the midpoint
tends to align the last three axes, which is a singularity, and every chunk
starting from there would be rejected as near-singular before it did anything
wrong.

### 3. Self-collision (`collision.py`)

Each link is the segment between two consecutive frame origins, inflated by a
radius. Two links collide when the shortest distance between their segments
drops below the sum of their radii, computed with the standard clamped
segment-to-segment routine.

One detail that matters: links whose `a` and `d` are both zero contribute no
segment and are dropped. Adjacency is therefore judged on the **original link
index**, not on position in the filtered list. Judging it on the filtered
list makes the two links either side of a dropped one look non-adjacent; they
share an origin, so they report a collision in every configuration. On the
7-DoF arm that bug reads as a 100% self-collision rate.

This is a conservative geometric proxy, not mesh collision. It is enough to
reject a chunk that folds an arm into itself and enough to compare mounting
geometries, which is all it is used for.

### 4. Reachable workspace (`workspace.py`)

Monte Carlo: sample joint configurations uniformly inside the limits, run
forward kinematics, discard self-colliding ones, bin the end-effector
positions into a voxel grid.

Sampling is uniform in **joint** space, not task space, so voxel occupancy
answers *"is this point reachable"* and not *"how often is the arm here"*.
Occupancy counts are therefore not reported as a density.

```
$ python -m reach_atlas.cli --embodiment arm7 workspace --samples 8000
embodiment       arm7  (7 joints, action_dim 8)
samples          8000  (102 rejected self-colliding)
voxel            0.05 m
occupied voxels  6128
reachable volume 0.766 m^3
bounds  x [-0.82, +0.83]  y [-0.82, +0.83]  z [-0.27, +1.18]
```

### 5. Bimanual mounting (`bimanual.py`)

Two arms sharing a table have to overlap enough to hand an object across, and
not so much that they spend their time colliding. The scan sweeps separation
distance and inward yaw — the two numbers a mounting plate actually fixes —
and reports, per candidate, the handover volume (the intersection of the two
reachable workspaces), the geometric collision exposure, and a score.

```
$ python -m reach_atlas.cli --embodiment arm6 mounting
 sep(m)    yaw  handover(m3)  overlap  collide    score
   0.80     40        0.0397    8.4%    3.3%   0.0384
   0.80     20        0.0348    7.3%    4.2%   0.0333
   1.00     40        0.0181    3.8%    2.5%   0.0177
   1.20     20        0.0089    1.9%    0.8%   0.0088
   1.40      0        0.0017    0.4%    0.0%   0.0017
```

The trade-off is the point: pull the bases closer and the shared volume grows
faster than the collision exposure, up until they start fighting for the same
space.

Two honest limits. **Collision exposure is measured over the whole joint
space**, so it is a geometric property of the mounting, not a prediction about
a real task — a controller that keeps the arms apart will see far fewer
collisions. It is comparable *between* candidates, which is what it is for.
And the **score weight is a stated preference, not a measured constant**; it
lives in the open in `bimanual.py` because changing it changes the ranking.

### 6. Action-chunk feasibility (`feasibility.py`)

The piece that connects all of the above to a policy. Given an
`(T, action_dim)` chunk of absolute joint targets, every step is checked
cheapest-first and labelled with the first thing that fails:

| Verdict | Meaning |
| --- | --- |
| `WRONG_ACTION_DIM` | the chunk was produced for a different embodiment |
| `JOINT_LIMIT_VIOLATION` | a commanded joint value is outside its limits |
| `VELOCITY_LIMIT_VIOLATION` | the step needs more joint speed than `dt` allows |
| `SELF_COLLISION` | the arm interpenetrates itself at this configuration |
| `NEAR_SINGULAR` | manipulability has collapsed; tracking will degrade |
| `OK` | executable |

`WRONG_ACTION_DIM` is checked first and on its own, because a chunk of the
wrong width is not a bad trajectory, it is a wiring mistake, and reporting it
as a joint-limit violation would send someone debugging the wrong thing.

```
$ python -m reach_atlas.cli --embodiment arm6 feasibility
embodiment arm6  action_dim 7  steps 16
feasible   False   first failure at step 12
reasons    {'OK': 12, 'JOINT_LIMIT_VIOLATION': 4}

after repair: feasible True  reasons {'OK': 16}
wrong action_dim probe: feasible False  arm6 expects action_dim 7 (6 joints + gripper), got 8
```

`repair_chunk` clamps a chunk back into joint and velocity limits. It
deliberately **cannot** fix self-collision or a singularity: both need a
different path rather than a smaller step, so `check_chunk` must always be
re-run on the result rather than assumed clean.

---

## Install and run

```bash
pip install -e .

python -m reach_atlas.cli --embodiment arm7 workspace
python -m reach_atlas.cli --embodiment arm6 mounting
python -m reach_atlas.cli --embodiment arm6 feasibility
```

Only dependency is NumPy.

## Layout

```
reach_atlas/
  kinematics.py    DH transforms, link frames, Jacobian, manipulability
  embodiment.py    the registry: limits, base pose, derived action_dim, ready pose
  collision.py     segment-to-segment distance, self- and cross-arm collision
  workspace.py     Monte Carlo reachable workspace, voxelised, intersectable
  bimanual.py      mounting geometry scan: handover volume vs collision exposure
  feasibility.py   action-chunk verdicts and limit repair
  cli.py           the three commands above
```

## Scope

Everything described here is implemented and runs. The numbers shown above are
this tool's own output on the two registered arms, reproducible from the
commands next to them.

What it is **not**: a physics simulator, a motion planner, or an IK solver.
There is no dynamics, no contact, no trajectory optimisation, and collision is
capsule geometry rather than meshes. Arms are added by writing DH parameters
into the registry; there is no URDF importer.
