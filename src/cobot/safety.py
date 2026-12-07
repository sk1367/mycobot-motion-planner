"""Pre-flight checks: reject a plan before any command reaches the robot.

Each waypoint is checked for
- reach: a joint solution exists inside the joint limits (inverse kinematics);
- keep-out: the tool stays outside a cylinder around the robot's own base;
- table: neither the tool tip nor any joint goes below the table surface;
- joint jumps: consecutive waypoints a few millimetres apart should not need a large
  joint change (a sign the solver flipped to another arm configuration).
The cell itself is checked too: the safe height must clear the tallest object.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .config import Cell
from .kinematics import ArmModel, tool_down_rotation

JOINT_JUMP_LIMIT_DEG = 25.0


@dataclass
class PointCheck:
    """Result of checking one tool position."""

    label: str
    tcp: np.ndarray
    flange: np.ndarray
    reachable: bool
    inside_keepout: bool
    below_table: bool
    arm_below_table: bool
    q: np.ndarray | None
    position_error_mm: float

    @property
    def ok(self) -> bool:
        return (
            self.reachable
            and not self.inside_keepout
            and not self.below_table
            and not self.arm_below_table
        )

    def problems(self) -> list[str]:
        out = []
        if not self.reachable:
            out.append(f"unreachable (closest solution {self.position_error_mm:.0f} mm away)")
        if self.inside_keepout:
            out.append("inside the base keep-out zone")
        if self.below_table:
            out.append("tool tip below the table")
        if self.arm_below_table:
            out.append("arm passes below the table")
        return out


@dataclass
class Issue:
    index: int | None  # waypoint number in the plan, or None for cell-level issues
    label: str
    message: str

    def __str__(self) -> str:
        where = f"waypoint {self.index} ({self.label})" if self.index is not None else self.label
        return f"{where}: {self.message}"


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    checks: list[PointCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def summary(self) -> list[str]:
        """Issues grouped into runs of consecutive waypoints with the same problem."""
        groups: list[list] = []  # [first, last, label, kind]
        for issue in self.issues:
            kind = issue.message.split(" (")[0]
            if issue.index is None:
                groups.append([None, None, issue.label, issue.message])
                continue
            for group in reversed(groups):
                same = group[0] is not None and group[2] == issue.label and group[3] == kind
                if same and issue.index <= group[1] + 1:
                    group[1] = issue.index
                    break
            else:
                groups.append([issue.index, issue.index, issue.label, kind])
        lines = []
        for first, last, label, kind in groups:
            if first is None:
                lines.append(f"{label}: {kind}")
            elif first == last:
                lines.append(f"waypoint {first} ({label}): {kind}")
            else:
                lines.append(f"waypoints {first}-{last} ({label}): {kind}")
        return lines

    def joint_path(self) -> np.ndarray:
        return np.array([c.q for c in self.checks if c.q is not None])


def radial_distance(xyz: Sequence[float]) -> float:
    return float(np.hypot(xyz[0], xyz[1]))


def check_point(
    cell: Cell,
    model: ArmModel,
    tcp: Sequence[float],
    yaw_deg: float = 0.0,
    q_seed: Sequence[float] | None = None,
    label: str = "",
    restarts: int = 12,
) -> PointCheck:
    """Check one tool position against reach, keep-out and table limits.

    Cells in the ``tcp`` frame assume the gripper points straight down, so the IK solve
    includes orientation. Cells in the ``flange`` frame (raw send_coords values with an
    undocumented Euler convention) are solved for position only.
    """
    tcp = np.asarray(tcp, dtype=float)
    flange = cell.flange_of(tcp)
    rotation = tool_down_rotation(np.radians(yaw_deg)) if cell.frame == "tcp" else None

    def arm_above_table(q: np.ndarray) -> bool:
        # every link corner except the base origin, which sits on the table by definition
        return bool(np.all(model.link_points(q)[1:, 2] >= cell.table_z))

    # The solver keeps searching until it finds a configuration with the whole arm above
    # the table, so a pose only fails this test if no configuration it found passes.
    result = model.ik(flange, rotation, q_seed, restarts=restarts, accept=arm_above_table)

    lowest_tool_z = min(tcp[2], flange[2])
    inside_keepout = (
        radial_distance(tcp) < cell.keepout_radius and lowest_tool_z < cell.keepout_height
    )
    below_table = tcp[2] < cell.table_z
    arm_below_table = bool(result.ok and not result.accepted)
    return PointCheck(
        label=label,
        tcp=tcp,
        flange=flange,
        reachable=result.ok,
        inside_keepout=bool(inside_keepout),
        below_table=bool(below_table),
        arm_below_table=arm_below_table,
        q=result.q if result.ok else None,
        position_error_mm=result.position_error,
    )


def check_cell(cell: Cell) -> list[Issue]:
    """Cell-level checks that do not need kinematics."""
    issues = []
    needed = cell.obstacle_height + cell.clearance_margin
    if cell.safe_z < needed:
        issues.append(
            Issue(
                None,
                "safe height",
                f"safe_z {cell.safe_z:.0f} mm is below the tallest object plus margin "
                f"({cell.obstacle_height:.0f} + {cell.clearance_margin:.0f} mm)",
            )
        )
    return issues


def validate_waypoints(
    cell: Cell,
    model: ArmModel,
    waypoints: Sequence[tuple[np.ndarray, float, str]],
    q_start: Sequence[float] | None = None,
    stop_at_first: bool = False,
) -> ValidationReport:
    """Check a sequence of (tcp, yaw_deg, label) waypoints in order.

    Each solve starts from the previous solution, which keeps the arm on one
    configuration and makes a real branch flip show up as a joint jump.
    """
    report = ValidationReport(issues=check_cell(cell))
    q_prev = None if q_start is None else np.asarray(q_start, dtype=float)
    for index, (tcp, yaw_deg, label) in enumerate(waypoints):
        check = check_point(cell, model, tcp, yaw_deg, q_prev, label, restarts=4)
        report.checks.append(check)
        for problem in check.problems():
            report.issues.append(Issue(index, label, problem))
        if check.q is not None:
            if q_prev is not None:
                jump = np.degrees(np.max(np.abs(check.q - q_prev)))
                if jump > JOINT_JUMP_LIMIT_DEG:
                    report.issues.append(
                        Issue(index, label, f"joint jump of {jump:.0f} deg from previous waypoint")
                    )
            q_prev = check.q
        if stop_at_first and any(issue.index is not None for issue in report.issues):
            break
    return report


@dataclass
class AuditRow:
    name: str
    xyz: np.ndarray
    radial_mm: float
    pose: PointCheck
    above: PointCheck  # the same x, y at the safe height, where every move starts and ends

    @property
    def ok(self) -> bool:
        return self.pose.ok and self.above.ok

    def verdict(self) -> str:
        if self.ok:
            return "pass"
        notes: list[str] = []
        for problem in self.pose.problems() + self.above.problems():
            short = problem.split(" (")[0]
            if short not in notes:
                notes.append(short)
        return "fail: " + ", ".join(notes)


def audit_cell(cell: Cell, model: ArmModel | None = None) -> list[AuditRow]:
    """Check every named pose, and the point above it at the safe height."""
    model = model or ArmModel()
    rows = []
    for name, pose in cell.poses.items():
        xyz = pose.xyz()
        above = np.array([xyz[0], xyz[1], cell.safe_z])
        rows.append(
            AuditRow(
                name=name,
                xyz=xyz,
                radial_mm=radial_distance(xyz),
                pose=check_point(cell, model, xyz, pose.yaw_deg, label=name),
                above=check_point(cell, model, above, pose.yaw_deg, label=f"{name} (safe z)"),
            )
        )
    return rows


def audit_table(rows: Sequence[AuditRow]) -> str:
    """Markdown table of an audit, with columns padded so it also reads well in a terminal."""
    header = [
        "Pose",
        "x, y, z (mm)",
        "Distance from base axis (mm)",
        "Reachable",
        "In keep-out",
        "Verdict",
    ]
    body = []
    for row in rows:
        x, y, z = row.xyz
        reach = "yes" if row.pose.reachable and row.above.reachable else "no"
        keepout = "yes" if row.pose.inside_keepout or row.above.inside_keepout else "no"
        body.append(
            [
                row.name,
                f"{x:g}, {y:g}, {z:g}",
                f"{row.radial_mm:.0f}",
                reach,
                keepout,
                row.verdict(),
            ]
        )
    widths = [max(len(r[i]) for r in [header, *body]) for i in range(len(header))]

    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)) + " |"

    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(header), rule, *(line(r) for r in body)])
