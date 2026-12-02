"""Command line entry points.

    python -m reach_atlas.cli workspace   --embodiment arm7
    python -m reach_atlas.cli mounting    --embodiment arm6
    python -m reach_atlas.cli feasibility --embodiment arm6
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import embodiment as emb_mod
from .bimanual import scan_mountings
from .feasibility import check_chunk, repair_chunk
from .workspace import sample_workspace


def cmd_workspace(args) -> int:
    emb = emb_mod.get(args.embodiment)
    ws = sample_workspace(emb, n_samples=args.samples, voxel=args.voxel, seed=args.seed)
    lo, hi = ws.bounds()
    print(f"embodiment       {emb.name}  ({emb.n_joints} joints, action_dim {emb.action_dim})")
    print(f"samples          {ws.n_samples}  ({ws.n_rejected_collision} rejected self-colliding)")
    print(f"voxel            {ws.voxel} m")
    print(f"occupied voxels  {len(ws.occupied)}")
    print(f"reachable volume {ws.volume:.3f} m^3")
    print(f"bounds  x [{lo[0]:+.2f}, {hi[0]:+.2f}]  "
          f"y [{lo[1]:+.2f}, {hi[1]:+.2f}]  z [{lo[2]:+.2f}, {hi[2]:+.2f}]")
    return 0


def cmd_mounting(args) -> int:
    emb = emb_mod.get(args.embodiment)
    cands = scan_mountings(emb, args.separations, args.yaws,
                           n_samples=args.samples, n_pairs=args.pairs,
                           voxel=args.voxel, seed=args.seed)
    print(f"{'sep(m)':>7} {'yaw':>6} {'handover(m3)':>13} {'overlap':>8} "
          f"{'collide':>8} {'score':>8}")
    for c in cands:
        print(f"{c.separation:7.2f} {c.yaw_deg:6.0f} {c.handover_volume:13.4f} "
              f"{c.overlap_fraction:7.1%} {c.collision_risk:7.1%} {c.score:8.4f}")
    best = cands[0]
    print(f"\nbest: separation {best.separation:.2f} m, yaw {best.yaw_deg:.0f} deg, "
          f"handover {best.handover_volume:.4f} m^3, collision exposure {best.collision_risk:.1%}")
    if args.json:
        print(json.dumps([c.to_dict() for c in cands], indent=2))
    return 0


def cmd_feasibility(args) -> int:
    emb = emb_mod.get(args.embodiment)
    rng = np.random.default_rng(args.seed)

    # A chunk that deliberately walks out of the joint limits, the way an
    # unconstrained regression head can.
    home = emb.home()
    chunk = np.tile(np.append(home, 0.0), (args.steps, 1))
    ramp = np.linspace(0.0, 2.5, args.steps)
    chunk[:, 0] = home[0] + ramp
    chunk[:, 1] = home[1] - ramp

    v = check_chunk(emb, chunk, dt=args.dt)
    print(f"embodiment {emb.name}  action_dim {emb.action_dim}  steps {v.n_steps}")
    print(f"feasible   {v.feasible}   first failure at step {v.first_failure}")
    print(f"reasons    {v.reasons}")
    for s in v.steps[: args.show]:
        print(f"  step {s.step:2d}  {s.reason:26s} w={s.manipulability:.3e}  {s.detail}")

    repaired = repair_chunk(emb, chunk, dt=args.dt)
    rv = check_chunk(emb, repaired, dt=args.dt)
    print(f"\nafter repair: feasible {rv.feasible}  reasons {rv.reasons}")

    wrong = np.zeros((args.steps, emb.action_dim + 1))
    wv = check_chunk(emb, wrong, dt=args.dt)
    print(f"wrong action_dim probe: feasible {wv.feasible}  {wv.steps[0].detail}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reach-atlas")
    ap.add_argument("--embodiment", default="arm6", choices=sorted(emb_mod.REGISTRY))
    ap.add_argument("--seed", type=int, default=0)
    sub = ap.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("workspace", help="sample the reachable workspace")
    w.add_argument("--samples", type=int, default=20000)
    w.add_argument("--voxel", type=float, default=0.05)
    w.set_defaults(func=cmd_workspace)

    m = sub.add_parser("mounting", help="scan bimanual mounting geometries")
    m.add_argument("--separations", type=float, nargs="+", default=[0.8, 1.0, 1.2, 1.4])
    m.add_argument("--yaws", type=float, nargs="+", default=[0.0, 20.0, 40.0])
    m.add_argument("--samples", type=int, default=6000)
    m.add_argument("--pairs", type=int, default=200)
    m.add_argument("--voxel", type=float, default=0.06)
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_mounting)

    f = sub.add_parser("feasibility", help="check a predicted action chunk")
    f.add_argument("--steps", type=int, default=16)
    f.add_argument("--dt", type=float, default=0.1)
    f.add_argument("--show", type=int, default=6)
    f.set_defaults(func=cmd_feasibility)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
