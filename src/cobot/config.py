"""Load a work cell (poses, safe height, limits, timing) from a YAML file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

REQUIRED_POSES = ("HOME", "PICK")


@dataclass(frozen=True)
class Pose:
    """A named position in millimetres. ``yaw_deg`` turns the gripper about the vertical."""

    x: float
    y: float
    z: float
    yaw_deg: float = 0.0

    def xyz(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)


@dataclass(frozen=True)
class Timing:
    """Delays the original script used: one after every waypoint, one after every grip."""

    waypoint_delay_s: float = 0.1
    grip_delay_s: float = 2.0


@dataclass(frozen=True)
class RobotSettings:
    port: str = "/dev/ttyAMA0"
    baud: int = 1_000_000
    speed: int = 60
    # Orientation sent with every send_coords call. Read your own with get_coords()
    # after posing the gripper straight down: the Euler convention is not documented.
    tool_down_rxryrz: tuple[float, float, float] = (-180.0, 0.0, -90.0)


@dataclass(frozen=True)
class Cell:
    """Everything the planner needs to know about one robot work cell."""

    name: str
    frame: str  # "tcp": poses are gripper-tip positions; "flange": raw send_coords values
    poses: dict[str, Pose]
    targets: tuple[str, ...]
    safe_z: float
    step_mm: float
    tool_length: float
    table_z: float
    keepout_radius: float
    keepout_height: float
    obstacle_height: float = 0.0  # tallest object in the cell, mm above the table
    clearance_margin: float = 20.0  # extra gap the tool keeps above that object
    timing: Timing = field(default_factory=Timing)
    robot: RobotSettings = field(default_factory=RobotSettings)

    def pose(self, name: str) -> Pose:
        try:
            return self.poses[name]
        except KeyError:
            raise KeyError(f"cell '{self.name}' has no pose called {name!r}") from None

    def flange_of(self, tcp_xyz: np.ndarray) -> np.ndarray:
        """Flange position for a gripper-tip position, with the gripper pointing down."""
        if self.frame == "flange":
            return np.asarray(tcp_xyz, dtype=float)
        return np.asarray(tcp_xyz, dtype=float) + np.array([0.0, 0.0, self.tool_length])

    def with_changes(self, **changes) -> Cell:
        """Copy of this cell with some fields replaced (used by the parameter sweeps)."""
        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        values.update(changes)
        return Cell(**values)


def load_cell(path: str | Path) -> Cell:
    """Read and check a cell file. Raises ValueError with a readable message if it is wrong."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")

    frame = raw.get("frame", "tcp")
    if frame not in ("tcp", "flange"):
        raise ValueError(f"{path}: frame must be 'tcp' or 'flange', got {frame!r}")

    poses: dict[str, Pose] = {}
    for name, values in (raw.get("poses") or {}).items():
        try:
            poses[str(name)] = Pose(
                x=float(values["x"]),
                y=float(values["y"]),
                z=float(values["z"]),
                yaw_deg=float(values.get("yaw", 0.0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: pose {name!r} needs numeric x, y and z") from exc
    missing = [name for name in REQUIRED_POSES if name not in poses]
    if missing:
        raise ValueError(f"{path}: missing required poses {missing}")

    targets = tuple(str(t) for t in raw.get("targets", []))
    unknown = [t for t in targets if t not in poses]
    if unknown:
        raise ValueError(f"{path}: targets {unknown} have no matching pose")

    keepout = raw.get("base_keepout", {}) or {}
    timing = raw.get("timing", {}) or {}
    robot = raw.get("robot", {}) or {}
    cell = Cell(
        name=str(raw.get("name", Path(path).stem)),
        frame=frame,
        poses=poses,
        targets=targets,
        safe_z=float(raw.get("safe_z_mm", 140.0)),
        step_mm=float(raw.get("step_mm", 10.0)),
        tool_length=float(raw.get("tool_length_mm", 0.0)),
        table_z=float(raw.get("table_z_mm", 0.0)),
        keepout_radius=float(keepout.get("radius_mm", 70.0)),
        keepout_height=float(keepout.get("height_mm", 200.0)),
        obstacle_height=float(raw.get("obstacle_height_mm", 0.0)),
        clearance_margin=float(raw.get("clearance_margin_mm", 20.0)),
        timing=Timing(
            waypoint_delay_s=float(timing.get("waypoint_delay_s", 0.1)),
            grip_delay_s=float(timing.get("grip_delay_s", 2.0)),
        ),
        robot=RobotSettings(
            port=str(robot.get("port", "/dev/ttyAMA0")),
            baud=int(robot.get("baud", 1_000_000)),
            speed=int(robot.get("speed", 60)),
            tool_down_rxryrz=tuple(
                float(v) for v in robot.get("tool_down_rxryrz", (-180.0, 0.0, -90.0))
            ),
        ),
    )
    if cell.step_mm <= 0:
        raise ValueError(f"{path}: step_mm must be positive")
    return cell
