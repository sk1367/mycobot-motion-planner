"""The analyses behind the README results. Every number comes from running the planner."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .config import Cell, Pose
from .kinematics import ArmModel
from .task import Grip, Move, Step, estimated_duration, plan_job, validate_plan
from .trajectory import (
    MotionStats,
    Trajectory,
    concatenate,
    fixed_delay_trajectory,
    motion_stats,
    safe_route,
    step_line,
    time_scaled_trajectory,
)

ORIGINAL = "fixed delay (original method)"
TRAPEZOID = "trapezoidal speed"
MIN_JERK = "minimum jerk"
PROFILE_NAMES = (ORIGINAL, TRAPEZOID, MIN_JERK)


def cycle_plan(cell: Cell, target: str) -> list[Step]:
    """One cycle from HOME to HOME: pick, place at ``target``, return."""
    return plan_job(cell, [target])[1:]  # drop the gripper-open step before the first cycle


def cycle_legs(target: str) -> list[tuple[str, str]]:
    return [("HOME", "PICK"), ("PICK", target), (target, "HOME")]


def cycle_breakdown(cell: Cell, target: str) -> dict[str, float]:
    """Seconds per cycle spent in each kind of step, using the cell's fixed delays."""
    out = {"lift": 0.0, "transit": 0.0, "descend": 0.0, "gripper waits": 0.0}
    for step in cycle_plan(cell, target):
        if isinstance(step, Move):
            out[step.segment] += cell.timing.waypoint_delay_s
        elif isinstance(step, Grip):
            out["gripper waits"] += cell.timing.grip_delay_s
    out["total"] = sum(out.values())
    return {k: round(v, 3) for k, v in out.items()}


def leg_trajectories(cell: Cell, start: str, end: str, rate_hz: float = 1000.0) -> dict:
    """The same leg timed three ways, each segment given the original's duration.

    The original sends one waypoint per ``waypoint_delay_s``, so a segment with n waypoints
    takes n x delay. The smooth profiles get exactly the same segment durations, which
    keeps the cycle time equal and isolates the shape of the motion.
    """
    corners = safe_route(cell.pose(start).xyz(), cell.pose(end).xyz(), cell.safe_z)
    segments = [
        step_line(a, b, cell.step_mm) for a, b in zip(corners[:-1], corners[1:], strict=True)
    ]
    delay = cell.timing.waypoint_delay_s
    durations = [len(seg) * delay for seg in segments]
    return {
        ORIGINAL: fixed_delay_trajectory(
            corners[0], np.vstack(segments), delay, rate_hz, label=ORIGINAL
        ),
        TRAPEZOID: time_scaled_trajectory(corners, durations, "trapezoid", rate_hz),
        MIN_JERK: time_scaled_trajectory(corners, durations, "min-jerk", rate_hz),
    }


def cycle_trajectories(cell: Cell, target: str, rate_hz: float = 1000.0) -> dict:
    """Full-cycle reference motion for each profile, holding still during gripper waits."""
    legs = [leg_trajectories(cell, a, b, rate_hz) for a, b in cycle_legs(target)]
    pauses = [cell.timing.grip_delay_s, cell.timing.grip_delay_s]
    return {name: concatenate([leg[name] for leg in legs], name, pauses) for name in PROFILE_NAMES}


def profile_stats(trajectories: dict[str, Trajectory]) -> dict[str, MotionStats]:
    return {name: motion_stats(traj) for name, traj in trajectories.items()}


@dataclass
class SweepRow:
    safe_z: float
    step_mm: float
    cycle_time_s: float
    reachable: bool
    clears_objects: bool
    first_problem: str

    @property
    def feasible(self) -> bool:
        return self.reachable and self.clears_objects


def cell_at_safe_z(cell: Cell, safe_z: float) -> Cell:
    """Copy of the cell with a new safe height. HOME is parked at the safe height."""
    home = cell.pose("HOME")
    poses = dict(cell.poses)
    poses["HOME"] = Pose(home.x, home.y, float(safe_z), home.yaw_deg)
    return cell.with_changes(safe_z=float(safe_z), poses=poses)


def safe_z_sweep(
    cell: Cell,
    safe_zs: Iterable[float],
    steps_mm: Sequence[float],
    target: str,
    model: ArmModel | None = None,
) -> list[SweepRow]:
    """Cycle time and feasibility for each combination of safe height and step size.

    Feasibility is checked once per safe height (at the cell's own step size): every
    waypoint must pass the safety checks, and the safe height must clear the tallest
    object plus the margin.
    """
    model = model or ArmModel()
    rows = []
    for safe_z in safe_zs:
        at_z = cell_at_safe_z(cell, safe_z)
        report = validate_plan(at_z, cycle_plan(at_z, target), model, stop_at_first=True)
        waypoint_issues = [i for i in report.issues if i.index is not None]
        clears = at_z.safe_z >= at_z.obstacle_height + at_z.clearance_margin
        for step in steps_mm:
            stepped = at_z.with_changes(step_mm=float(step))
            rows.append(
                SweepRow(
                    safe_z=float(safe_z),
                    step_mm=float(step),
                    cycle_time_s=round(estimated_duration(stepped, cycle_plan(stepped, target)), 3),
                    reachable=not waypoint_issues,
                    clears_objects=clears,
                    first_problem=str(waypoint_issues[0]) if waypoint_issues else "",
                )
            )
    return rows


def feasible_band(rows: Sequence[SweepRow]) -> tuple[float, float] | None:
    """Lowest and highest safe heights that passed every check (None if none did)."""
    ok = sorted({r.safe_z for r in rows if r.feasible})
    return (ok[0], ok[-1]) if ok else None


def seconds_per_10mm(rows: Sequence[SweepRow], step_mm: float) -> float:
    """Slope of cycle time against safe height for one step size, per 10 mm."""
    pts = sorted((r.safe_z, r.cycle_time_s) for r in rows if r.step_mm == step_mm)
    z = np.array([p[0] for p in pts])
    t = np.array([p[1] for p in pts])
    slope = np.polyfit(z, t, 1)[0]
    return float(slope * 10.0)
