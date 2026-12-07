"""Forward and inverse kinematics for the myCobot 320 Pi.

The model uses the modified (Craig) DH table that Elephant Robotics publishes for the
myCobot 320 Pi. Lengths are in millimetres. Angles are radians inside this module;
anything that takes or returns degrees says so in its name.

Frame 0 sits at the centre of the base with z pointing up. Coordinates sent with
``send_coords`` refer to the flange (the end of joint 6) unless a tool frame is set on
the robot, so the model reports the flange as well.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DHRow:
    """One row of a modified DH table: alpha_{i-1}, a_{i-1}, d_i and the joint offset."""

    alpha: float
    a: float
    d: float
    offset: float


# Elephant Robotics, myCobot 320 Pi documentation, "Coordinate system", DH parameter list.
MYCOBOT_320_MDH: tuple[DHRow, ...] = (
    DHRow(alpha=0.0, a=0.0, d=173.9, offset=0.0),
    DHRow(alpha=np.pi / 2, a=0.0, d=0.0, offset=-np.pi / 2),
    DHRow(alpha=0.0, a=-135.0, d=0.0, offset=0.0),
    DHRow(alpha=0.0, a=-120.0, d=95.0, offset=-np.pi / 2),
    DHRow(alpha=np.pi / 2, a=0.0, d=87.78, offset=0.0),
    DHRow(alpha=-np.pi / 2, a=0.0, d=65.5, offset=0.0),
)

# Joint ranges for the myCobot 320 Pi in degrees (Elephant Robotics product parameters).
MYCOBOT_320_LIMITS_DEG = np.array([[-165.0, 165.0]] * 5 + [[-175.0, 175.0]])

# Default IK starting point: gripper pointing down in front of the base with the elbow up.
# Found by solving for the demo HOME pose from many random starts and keeping the solution
# with the highest elbow; starting here keeps the solver on that elbow-up branch.
READY_Q_DEG = np.array([34.0, 24.0, -140.0, 26.0, 90.0, -56.0])


def mdh_transform(alpha: float, a: float, theta: float, d: float) -> np.ndarray:
    """Homogeneous transform RotX(alpha) TransX(a) RotZ(theta) TransZ(d)."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -sa * d],
            [st * sa, ct * sa, ca, ca * d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def tool_down_rotation(yaw: float = 0.0) -> np.ndarray:
    """Rotation with the tool z axis pointing straight down and its x axis at ``yaw`` (rad)."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def rotation_angle_between(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Smallest rotation angle (rad) taking orientation ``r_a`` to ``r_b``."""
    cos_angle = (np.trace(r_a.T @ r_b) - 1.0) / 2.0
    return float(np.arccos(np.clip(cos_angle, -1.0, 1.0)))


@dataclass
class IKResult:
    """Outcome of an inverse kinematics solve."""

    q: np.ndarray  # joint angles, rad
    ok: bool
    position_error: float  # mm
    angle_error: float  # rad (0 when orientation was not constrained)
    iterations: int
    accepted: bool = True  # False when every solution found failed the caller's test


class ArmModel:
    """Serial-arm kinematics from a modified DH table, with joint limits."""

    def __init__(
        self,
        dh: Sequence[DHRow] = MYCOBOT_320_MDH,
        limits_deg: np.ndarray = MYCOBOT_320_LIMITS_DEG,
        ready_q_deg: Sequence[float] | None = READY_Q_DEG,
    ) -> None:
        self.dh = tuple(dh)
        self.limits = np.radians(np.asarray(limits_deg, dtype=float))
        if self.limits.shape != (len(self.dh), 2):
            raise ValueError("need one [min, max] limit pair per joint")
        self.ready_q = (
            np.zeros(len(self.dh)) if ready_q_deg is None else np.radians(np.asarray(ready_q_deg))
        )

    @property
    def n_joints(self) -> int:
        return len(self.dh)

    # ------------------------------------------------------------------ forward

    def frames(self, q: Sequence[float]) -> list[np.ndarray]:
        """Pose of every frame in the base frame: index 0 is the base, index i is joint i.

        In the modified convention, frame i's z axis is joint i's rotation axis and its
        origin lies on that axis. The last frame is the flange.
        """
        q = np.asarray(q, dtype=float)
        if q.shape != (self.n_joints,):
            raise ValueError(f"expected {self.n_joints} joint angles, got shape {q.shape}")
        transform = np.eye(4)
        out = [transform]
        for row, qi in zip(self.dh, q, strict=True):
            transform = transform @ mdh_transform(row.alpha, row.a, qi + row.offset, row.d)
            out.append(transform)
        return out

    def fk(self, q: Sequence[float]) -> np.ndarray:
        """4x4 pose of the flange in the base frame."""
        return self.frames(q)[-1]

    def joint_points(self, q: Sequence[float]) -> np.ndarray:
        """Origins of the base and each joint frame (7 x 3)."""
        return np.array([frame[:3, 3] for frame in self.frames(q)])

    def link_points(self, q: Sequence[float]) -> np.ndarray:
        """Polyline through the arm's links, for drawing.

        Each modified-DH step moves a_{i-1} along the previous x axis and then d_i along
        the new joint axis. Joining frame origins directly would cut that corner; this
        adds the corner point so offsets such as the 95 mm wrist offset show as they are.
        """
        frames = self.frames(q)
        points = [frames[0][:3, 3]]
        for row, previous, current in zip(self.dh, frames[:-1], frames[1:], strict=True):
            corner = previous[:3, 3] + row.a * previous[:3, 0]
            for point in (corner, current[:3, 3]):
                if np.linalg.norm(point - points[-1]) > 1e-9:
                    points.append(point)
        return np.array(points)

    def jacobian(self, q: Sequence[float]) -> np.ndarray:
        """Geometric Jacobian (6 x n): rows 0-2 linear velocity (mm/rad), rows 3-5 angular."""
        return self._jacobian_from_frames(self.frames(q))

    def _jacobian_from_frames(self, frames: list[np.ndarray]) -> np.ndarray:
        p_end = frames[-1][:3, 3]
        jac = np.zeros((6, self.n_joints))
        for i in range(self.n_joints):
            axis = frames[i + 1][:3, 2]
            origin = frames[i + 1][:3, 3]
            jac[:3, i] = np.cross(axis, p_end - origin)
            jac[3:, i] = axis
        return jac

    def within_limits(self, q: Sequence[float], margin_rad: float = 0.0) -> bool:
        q = np.asarray(q, dtype=float)
        lo = self.limits[:, 0] + margin_rad
        hi = self.limits[:, 1] - margin_rad
        return bool(np.all(q >= lo) and np.all(q <= hi))

    # ------------------------------------------------------------------ inverse

    def ik(
        self,
        position: Sequence[float],
        rotation: np.ndarray | None = None,
        q_seed: Sequence[float] | None = None,
        *,
        max_iter: int = 300,
        tol_mm: float = 0.5,
        tol_rad: float = np.radians(0.5),
        damping: float = 5.0,
        orient_weight: float = 100.0,
        restarts: int = 12,
        rng_seed: int = 0,
        accept: Callable[[np.ndarray], bool] | None = None,
    ) -> IKResult:
        """Damped least-squares IK for the flange.

        ``rotation`` is the desired 3x3 flange orientation. Pass ``None`` to solve for
        position only, which is the right test when the orientation is unknown. The
        solver starts from ``q_seed`` (so consecutive waypoints stay on the same branch),
        or from the elbow-up ready pose if no seed is given, and if that fails retries
        from a fixed set of random seeds inside the limits.

        ``accept`` is an optional extra test on a solution (for example "no part of the
        arm below the table"). A solution that fails it does not end the search; if no
        solution passes, the first one found is returned with ``accepted=False``.
        """
        target = np.asarray(position, dtype=float)
        seed = self.ready_q if q_seed is None else np.asarray(q_seed, dtype=float)
        rng = np.random.default_rng(rng_seed)
        seeds = [np.clip(seed, self.limits[:, 0], self.limits[:, 1])]
        for _ in range(restarts):
            seeds.append(rng.uniform(self.limits[:, 0], self.limits[:, 1]))

        best: IKResult | None = None
        rejected: IKResult | None = None
        for start in seeds:
            result = self._solve_from(
                target, rotation, start, max_iter, tol_mm, tol_rad, damping, orient_weight
            )
            if result.ok:
                if accept is None or accept(result.q):
                    return result
                if rejected is None:
                    rejected = result
                continue
            if best is None or _score(result) < _score(best):
                best = result
        if rejected is not None:
            rejected.accepted = False
            return rejected
        assert best is not None
        return best

    def _solve_from(
        self,
        target: np.ndarray,
        rotation: np.ndarray | None,
        q0: np.ndarray,
        max_iter: int,
        tol_mm: float,
        tol_rad: float,
        damping: float,
        orient_weight: float,
    ) -> IKResult:
        q = q0.copy()
        rows = 6 if rotation is not None else 3
        weights = np.array([1.0, 1.0, 1.0] + [orient_weight] * 3)[:rows]
        pos_err = ang_err = np.inf
        for iteration in range(1, max_iter + 1):
            frames = self.frames(q)
            pose = frames[-1]
            error = np.zeros(6)
            error[:3] = target - pose[:3, 3]
            pos_err = float(np.linalg.norm(error[:3]))
            ang_err = 0.0
            if rotation is not None:
                current = pose[:3, :3]
                error[3:] = 0.5 * sum(np.cross(current[:, k], rotation[:, k]) for k in range(3))
                ang_err = rotation_angle_between(current, rotation)
            if pos_err < tol_mm and ang_err < tol_rad:
                return IKResult(q, True, pos_err, ang_err, iteration)

            jac = self._jacobian_from_frames(frames)[:rows] * weights[:, None]
            err = error[:rows] * weights
            lhs = jac @ jac.T + (damping**2) * np.eye(rows)
            dq = jac.T @ np.linalg.solve(lhs, err)
            largest = np.max(np.abs(dq))
            if largest > 0.2:  # keep each step small so the solver does not jump branches
                dq *= 0.2 / largest
            q = np.clip(q + dq, self.limits[:, 0], self.limits[:, 1])
        return IKResult(q, False, pos_err, ang_err, max_iter)


def _score(result: IKResult) -> float:
    return result.position_error + 100.0 * result.angle_error
