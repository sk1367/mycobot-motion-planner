"""Command line: ``cobot audit`` checks a cell, ``cobot run`` plans, checks and runs a job."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .arm import MyCobotArm, SimArm
from .config import load_cell
from .kinematics import ArmModel
from .safety import audit_cell, audit_table
from .task import (
    ask_cycles,
    ask_target,
    estimated_duration,
    execute,
    moves_of,
    parse_jobs,
    plan_job,
    validate_plan,
)

DEFAULT_CELL = Path(__file__).resolve().parents[2] / "config" / "demo_cell.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cobot", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="check every pose in a cell file")
    audit.add_argument("--cell", type=Path, default=DEFAULT_CELL)

    run = sub.add_parser("run", help="plan, check and run pick-and-place cycles")
    run.add_argument("--cell", type=Path, default=DEFAULT_CELL)
    run.add_argument("--target", help="destination for every cycle, e.g. A")
    run.add_argument("--cycles", type=int, help="number of cycles (with --target)")
    run.add_argument("--jobs", help="comma-separated destinations, one per cycle, e.g. A,B,A")
    run.add_argument("--robot", action="store_true", help="drive the real arm (default: simulate)")
    run.add_argument("--dry-run", action="store_true", help="plan and check only")
    return parser


def cmd_audit(args: argparse.Namespace) -> int:
    cell = load_cell(args.cell)
    rows = audit_cell(cell, ArmModel())
    print(f"Audit of '{cell.name}' ({cell.frame} frame, safe height {cell.safe_z:g} mm)\n")
    print(audit_table(rows))
    failed = [r.name for r in rows if not r.ok]
    print()
    if failed:
        print(f"{len(failed)} of {len(rows)} poses failed: {', '.join(failed)}")
        return 1
    print(f"All {len(rows)} poses passed.")
    return 0


def _jobs_from_args(args: argparse.Namespace, targets: Sequence[str]) -> list[str]:
    if args.jobs:
        return parse_jobs(args.jobs, targets)
    if args.target:
        target = parse_jobs(args.target, targets)[0]
        cycles = args.cycles if args.cycles is not None else 1
        if cycles < 1:
            raise ValueError("--cycles must be at least 1")
        return [target] * cycles
    target = ask_target(targets)
    return [target] * ask_cycles()


def cmd_run(args: argparse.Namespace) -> int:
    cell = load_cell(args.cell)
    try:
        jobs = _jobs_from_args(args, cell.targets)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    arm = MyCobotArm(cell) if args.robot and not args.dry_run else None
    start = arm.position() if arm is not None else None
    steps = plan_job(cell, jobs, start=start)
    report = validate_plan(cell, steps)
    n_moves = len(moves_of(steps))
    print(
        f"Plan: {len(jobs)} cycle(s) {'-'.join(jobs)}, {n_moves} waypoints, "
        f"about {estimated_duration(cell, steps):.1f} s with the fixed delays"
    )
    if not report.ok:
        lines = report.summary()
        print(f"\nRefusing to run: {len(report.issues)} problem(s) found")
        for line in lines[:12]:
            print(f"  - {line}")
        if len(lines) > 12:
            print(f"  ... and {len(lines) - 12} more groups")
        return 1
    print("Safety checks passed.")
    if args.dry_run:
        return 0

    if arm is None:
        arm = SimArm(cell)
    result = execute(cell, steps, arm)
    where = "robot" if args.robot else f"simulator, {arm.clock:.1f} s simulated"
    status = "complete" if result.completed else "stopped early"
    print(f"Run {status} ({where}): {result.moves} moves, {result.grips} gripper actions")
    return 0 if result.completed else 130


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "audit":
            return cmd_audit(args)
        return cmd_run(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
