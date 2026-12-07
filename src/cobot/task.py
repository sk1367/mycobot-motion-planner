"""Plan, check and run pick-and-place jobs.

A plan is a flat list of steps (moves and grips). Planning is pure: it does not touch an
arm, so the whole plan can be validated before the first command is sent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .arm import Arm
from .config import Cell
from .kinematics import ArmModel
from .safety import ValidationReport, validate_waypoints
from .trajectory import safe_route, step_line

SEGMENT_NAMES = ("lift", "transit", "descend")


@dataclass(frozen=True)
class Move:
    tcp: np.ndarray
    yaw_deg: float
    label: str
    segment: str  # "lift", "transit" or "descend"


@dataclass(frozen=True)
class Grip:
    closed: bool
    label: str


Step = Move | Grip


def go_safe(
    cell: Cell, start: np.ndarray, start_yaw: float, target_name: str, label: str
) -> list[Move]:
    """Lift to the safe height, move across, descend onto a named pose.

    Unlike the original, the gripper keeps its starting yaw while lifting, turns only
    during the transit, and arrives at the target yaw before descending. The original
    applied the target orientation from the very first waypoint of the lift.
    """
    target = cell.pose(target_name)
    corners = safe_route(start, target.xyz(), cell.safe_z)
    names = _segment_names(start, target.xyz(), cell.safe_z)
    moves: list[Move] = []
    for (a, b), segment in zip(zip(corners[:-1], corners[1:], strict=True), names, strict=True):
        points = step_line(a, b, cell.step_mm)
        if segment == "transit":
            yaws = np.linspace(start_yaw, target.yaw_deg, len(points) + 1)[1:]
        elif segment == "lift":
            yaws = np.full(len(points), start_yaw)
        else:
            yaws = np.full(len(points), target.yaw_deg)
        moves += [
            Move(p, float(y), f"{label}: {segment}", segment)
            for p, y in zip(points, yaws, strict=True)
        ]
    return moves


def _segment_names(start: np.ndarray, target: np.ndarray, safe_z: float) -> list[str]:
    """Names of the segments that safe_route keeps (zero-length ones are dropped)."""
    corners = [
        np.asarray(start, dtype=float),
        np.array([start[0], start[1], safe_z]),
        np.array([target[0], target[1], safe_z]),
        np.asarray(target, dtype=float),
    ]
    return [
        name
        for name, a, b in zip(SEGMENT_NAMES, corners[:-1], corners[1:], strict=True)
        if np.linalg.norm(b - a) > 1e-9
    ]


def plan_job(cell: Cell, targets: Sequence[str], start: np.ndarray | None = None) -> list[Step]:
    """Steps for a run of pick-and-place cycles, one per entry in ``targets``.

    Starts by opening the gripper. If ``start`` is given (the arm is somewhere other than
    HOME) the plan first moves home, as the original did.
    """
    home = cell.pose("HOME")
    steps: list[Step] = [Grip(False, "open before starting")]
    current, yaw = home.xyz(), home.yaw_deg
    if start is not None and np.linalg.norm(np.asarray(start) - home.xyz()) > 1e-6:
        steps += go_safe(cell, np.asarray(start, dtype=float), home.yaw_deg, "HOME", "go home")
    for i, target in enumerate(targets, start=1):
        if target not in cell.targets:
            raise ValueError(f"unknown target {target!r}; choose from {', '.join(cell.targets)}")
        pick = cell.pose("PICK")
        steps += go_safe(cell, current, yaw, "PICK", f"cycle {i} to PICK")
        steps.append(Grip(True, f"cycle {i} grip"))
        steps += go_safe(cell, pick.xyz(), pick.yaw_deg, target, f"cycle {i} to {target}")
        steps.append(Grip(False, f"cycle {i} release"))
        place = cell.pose(target)
        steps += go_safe(cell, place.xyz(), place.yaw_deg, "HOME", f"cycle {i} to HOME")
        current, yaw = home.xyz(), home.yaw_deg
    return steps


def moves_of(steps: Sequence[Step]) -> list[Move]:
    return [s for s in steps if isinstance(s, Move)]


def validate_plan(
    cell: Cell, steps: Sequence[Step], model: ArmModel | None = None, stop_at_first: bool = False
) -> ValidationReport:
    """Run every move in a plan through the safety checks, in order."""
    model = model or ArmModel()
    waypoints = [(m.tcp, m.yaw_deg, m.label) for m in moves_of(steps)]
    return validate_waypoints(cell, model, waypoints, stop_at_first=stop_at_first)


def estimated_duration(cell: Cell, steps: Sequence[Step]) -> float:
    """Seconds the run takes with the cell's fixed delays (a lower bound on hardware,
    which also spends time on serial round trips)."""
    n_moves = sum(isinstance(s, Move) for s in steps)
    n_grips = sum(isinstance(s, Grip) for s in steps)
    return n_moves * cell.timing.waypoint_delay_s + n_grips * cell.timing.grip_delay_s


@dataclass
class RunResult:
    moves: int
    grips: int
    completed: bool


def execute(
    cell: Cell,
    steps: Sequence[Step],
    arm: Arm,
    on_step: Callable[[int, Step], None] | None = None,
) -> RunResult:
    """Send a plan to an arm. Ctrl+C stops the arm and ends the run cleanly."""
    moves = grips = 0
    try:
        for index, step in enumerate(steps):
            if on_step:
                on_step(index, step)
            if isinstance(step, Move):
                arm.move_to(step.tcp, step.yaw_deg)
                arm.wait(cell.timing.waypoint_delay_s)
                moves += 1
            else:
                arm.grip(step.closed)
                arm.wait(cell.timing.grip_delay_s)
                grips += 1
    except KeyboardInterrupt:
        arm.stop()
        return RunResult(moves, grips, completed=False)
    return RunResult(moves, grips, completed=True)


# --------------------------------------------------------------------------- input


def parse_jobs(text: str, targets: Sequence[str]) -> list[str]:
    """'A, b,A' -> ['A', 'B', 'A'], checked against the cell's targets (any case)."""
    lookup = {t.upper(): t for t in targets}
    jobs = []
    for item in text.split(","):
        key = item.strip().upper()
        if not key:
            continue
        if key not in lookup:
            raise ValueError(f"unknown target {item.strip()!r}; choose from {', '.join(targets)}")
        jobs.append(lookup[key])
    if not jobs:
        raise ValueError("no targets given")
    return jobs


def ask_target(
    targets: Sequence[str],
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
) -> str:
    """Prompt until the answer names one of the targets (any case, spaces ignored)."""
    lookup = {t.upper(): t for t in targets}
    prompt = f"Send item to which position ({' or '.join(targets)})? "
    while True:
        answer = ask(prompt).strip().upper()
        if answer in lookup:
            return lookup[answer]
        say(f"Please type one of: {', '.join(targets)}")


def ask_cycles(
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    max_cycles: int = 100,
) -> int:
    """Prompt until the answer is a whole number between 1 and ``max_cycles``."""
    while True:
        answer = ask("How many cycles? ").strip()
        if answer.isdigit() and 1 <= int(answer) <= max_cycles:
            return int(answer)
        say(f"Please type a whole number from 1 to {max_cycles}")
