"""Arm back ends with one interface: a simulator for development and CI, and the real arm.

The planner only ever talks to an ``Arm``. ``SimArm`` solves inverse kinematics for every
move and keeps a log with a simulated clock, so a full run takes milliseconds and needs no
hardware. ``MyCobotArm`` sends the same commands the original script sent, through
pymycobot, which is imported only when the real arm is used.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .config import Cell
from .kinematics import ArmModel, tool_down_rotation


class MotionError(RuntimeError):
    """Raised when the simulator is asked for a move the arm cannot make."""


class Arm(Protocol):
    def move_to(self, tcp: np.ndarray, yaw_deg: float = 0.0) -> None: ...
    def grip(self, closed: bool) -> None: ...
    def wait(self, seconds: float) -> None: ...
    def position(self) -> np.ndarray | None: ...
    def stop(self) -> None: ...


@dataclass
class Event:
    t: float
    kind: str  # "move", "grip" or "stop"
    tcp: np.ndarray | None = None
    q: np.ndarray | None = None
    closed: bool | None = None


@dataclass
class SimArm:
    """Simulated arm: solves IK for each move, never sleeps, records what happened."""

    cell: Cell
    model: ArmModel = field(default_factory=ArmModel)
    start: np.ndarray | None = None
    clock: float = 0.0
    events: list[Event] = field(default_factory=list)
    gripper_closed: bool = False

    def __post_init__(self) -> None:
        self.tcp = (
            np.asarray(self.start, dtype=float)
            if self.start is not None
            else self.cell.pose("HOME").xyz()
        )
        result = self._solve(self.tcp, self.cell.pose("HOME").yaw_deg, None)
        self.q = result.q

    def _solve(self, tcp: np.ndarray, yaw_deg: float, seed: np.ndarray | None):
        rotation = tool_down_rotation(np.radians(yaw_deg)) if self.cell.frame == "tcp" else None
        result = self.model.ik(self.cell.flange_of(tcp), rotation, seed, restarts=4)
        if not result.ok:
            raise MotionError(f"no joint solution for tool position {np.round(tcp, 1).tolist()}")
        return result

    def move_to(self, tcp: np.ndarray, yaw_deg: float = 0.0) -> None:
        tcp = np.asarray(tcp, dtype=float)
        result = self._solve(tcp, yaw_deg, self.q)
        self.q, self.tcp = result.q, tcp
        self.events.append(Event(self.clock, "move", tcp=tcp.copy(), q=result.q.copy()))

    def grip(self, closed: bool) -> None:
        self.gripper_closed = closed
        self.events.append(Event(self.clock, "grip", tcp=self.tcp.copy(), closed=closed))

    def wait(self, seconds: float) -> None:
        self.clock += seconds

    def position(self) -> np.ndarray | None:
        return self.tcp.copy()

    def stop(self) -> None:
        self.events.append(Event(self.clock, "stop", tcp=self.tcp.copy()))

    def joint_path(self) -> np.ndarray:
        return np.array([e.q for e in self.events if e.kind == "move"])


class MyCobotArm:
    """The real myCobot 320 Pi, driven through pymycobot.

    Every move is sent with send_coords in linear mode at the configured speed, as in the
    original script. Positions are converted from gripper tip to flange first. The yaw
    argument is not used on hardware: every move uses ``robot.tool_down_rxryrz`` from the
    cell file, because the arm's Euler convention is not documented.
    """

    def __init__(self, cell: Cell) -> None:
        try:
            from pymycobot import MyCobot320 as Robot
        except ImportError:
            try:
                from pymycobot.mycobot import MyCobot as Robot
            except ImportError as exc:
                raise RuntimeError(
                    "pymycobot is not installed. On the robot run: pip install pymycobot"
                ) from exc
        self.cell = cell
        self.mc = Robot(cell.robot.port, cell.robot.baud)
        time.sleep(1.0)  # the original script waited for the serial link to settle

    def move_to(self, tcp: np.ndarray, yaw_deg: float = 0.0) -> None:
        fx, fy, fz = self.cell.flange_of(tcp)
        rx, ry, rz = self.cell.robot.tool_down_rxryrz
        self.mc.send_coords([fx, fy, fz, rx, ry, rz], self.cell.robot.speed, 1)

    def grip(self, closed: bool) -> None:
        self.mc.set_gripper_state(1 if closed else 0, 50)

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)

    def position(self) -> np.ndarray | None:
        """Current gripper-tip position, or None if the arm did not answer.

        pymycobot returns -1 or an empty list when a read fails; the original script's
        ``mc.get_coords() or HOME`` let -1 through and would then crash on indexing.
        """
        coords = self.mc.get_coords()
        if not isinstance(coords, (list, tuple)) or len(coords) < 3:
            return None
        flange = np.asarray(coords[:3], dtype=float)
        if self.cell.frame == "tcp":
            return flange - np.array([0.0, 0.0, self.cell.tool_length])
        return flange

    def stop(self) -> None:
        self.mc.stop()
