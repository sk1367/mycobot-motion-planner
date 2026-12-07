"""Paths and timing for pick-and-place moves.

Two separate questions live here:

1. Geometry: which points does the tool pass through? The safe-height route
   (lift, move across, descend) and the evenly spaced waypoints the original script sent.
2. Timing: when is the tool at each point? The original stream of waypoints with a fixed
   delay between them, compared with time-scaled profiles that start and stop smoothly.

Positions are in millimetres and times in seconds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def safe_route(
    current: Sequence[float], target: Sequence[float], safe_z: float, drop_repeats: bool = True
) -> np.ndarray:
    """Corner points of the route current -> above current -> above target -> target.

    This is the original go_safe() idea. With ``drop_repeats`` (the default) a corner that
    coincides with the previous one is removed, so no zero-length segment is planned.
    """
    current = np.asarray(current, dtype=float)
    target = np.asarray(target, dtype=float)
    corners = [
        current,
        np.array([current[0], current[1], safe_z]),
        np.array([target[0], target[1], safe_z]),
        target,
    ]
    if not drop_repeats:
        return np.array(corners)
    kept = [corners[0]]
    for point in corners[1:]:
        if np.linalg.norm(point - kept[-1]) > 1e-9:
            kept.append(point)
    return np.array(kept)


def step_count(start: Sequence[float], end: Sequence[float], step: float) -> int:
    """Number of waypoints the original step_line() sends between two points."""
    delta = np.abs(np.asarray(end, dtype=float) - np.asarray(start, dtype=float))
    return max(1, int(np.max(delta) / step))


def step_line(start: Sequence[float], end: Sequence[float], step: float) -> np.ndarray:
    """Evenly spaced waypoints from start to end, built the way the original did it.

    The count comes from the largest single-axis change divided by ``step`` (rounded
    down, at least one). The start point is excluded and the end point is included.
    """
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    n = step_count(start, end, step)
    fractions = np.arange(1, n + 1) / n
    return start + np.outer(fractions, end - start)


def route_waypoints(corners: np.ndarray, step: float) -> list[np.ndarray]:
    """Waypoints for each segment of a route, one array per segment."""
    return [step_line(a, b, step) for a, b in zip(corners[:-1], corners[1:], strict=True)]


# --------------------------------------------------------------------------- timing


@dataclass
class Trajectory:
    """A sampled reference motion: times (N,) and positions (N, 3)."""

    t: np.ndarray
    p: np.ndarray
    label: str

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])


def min_jerk(tau: np.ndarray) -> np.ndarray:
    """Minimum-jerk progress s(tau) on [0, 1]: zero speed and acceleration at both ends."""
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def trapezoid(tau: np.ndarray, ramp: float = 0.25) -> np.ndarray:
    """Trapezoidal-speed progress s(tau) on [0, 1] with equal ramps of ``ramp`` each side."""
    if not 0 < ramp <= 0.5:
        raise ValueError("ramp must be in (0, 0.5]")
    tau = np.clip(tau, 0.0, 1.0)
    v_peak = 1.0 / (1.0 - ramp)
    accel = v_peak / ramp
    s = np.empty_like(tau)
    rising = tau < ramp
    falling = tau > 1.0 - ramp
    cruising = ~(rising | falling)
    s[rising] = 0.5 * accel * tau[rising] ** 2
    s[cruising] = 0.5 * accel * ramp**2 + v_peak * (tau[cruising] - ramp)
    left = 1.0 - tau[falling]
    s[falling] = 1.0 - 0.5 * accel * left**2
    return s


PROFILES = {"min-jerk": min_jerk, "trapezoid": trapezoid}


def fixed_delay_trajectory(
    start: Sequence[float],
    waypoints: np.ndarray,
    delay: float,
    rate_hz: float = 1000.0,
    label: str = "fixed delay (original)",
) -> Trajectory:
    """Reference motion implied by sending one waypoint every ``delay`` seconds.

    Waypoint k is sent at (k - 1) * delay and the earliest the arm can be there is
    k * delay, so the reference moves in a straight line between commands at constant
    speed. Speed changes happen instantly at the start, at corners and at the end.
    The robot's firmware decides the real motion; this is what the script asks for.
    """
    points = np.vstack([np.asarray(start, dtype=float), waypoints])
    knots = np.arange(len(points)) * delay
    t = np.arange(0.0, knots[-1] + 0.5 / rate_hz, 1.0 / rate_hz)
    p = np.column_stack([np.interp(t, knots, points[:, k]) for k in range(3)])
    return Trajectory(t, p, label)


def time_scaled_trajectory(
    corners: np.ndarray,
    durations: Sequence[float],
    profile: str = "min-jerk",
    rate_hz: float = 1000.0,
) -> Trajectory:
    """Straight segments between corners, each timed with a smooth progress profile.

    The tool comes to rest at every corner, so speed (and for minimum jerk, also
    acceleration) is continuous everywhere.
    """
    shape = PROFILES[profile]
    if len(durations) != len(corners) - 1:
        raise ValueError("need one duration per segment")
    times, points = [np.array([0.0])], [corners[:1]]
    t0 = 0.0
    for a, b, duration in zip(corners[:-1], corners[1:], durations, strict=True):
        n = max(2, int(round(duration * rate_hz)))
        t_local = np.arange(1, n + 1) / rate_hz
        tau = t_local / duration
        s = shape(tau)
        times.append(t0 + t_local)
        points.append(a + np.outer(s, b - a))
        t0 += duration
    return Trajectory(np.concatenate(times), np.vstack(points), profile)


def concatenate(
    parts: Sequence[Trajectory], label: str, pause_s: Sequence[float] = ()
) -> Trajectory:
    """Join trajectories end to end, holding still for ``pause_s[i]`` after part i."""
    t_all, p_all = [], []
    t0 = 0.0
    dt = float(parts[0].t[1] - parts[0].t[0])
    for i, part in enumerate(parts):
        t_all.append(part.t - part.t[0] + t0)
        p_all.append(part.p)
        t0 = t_all[-1][-1]
        pause = pause_s[i] if i < len(pause_s) else 0.0
        if pause > 0:
            hold_t = t0 + np.arange(1, int(round(pause / dt)) + 1) * dt
            t_all.append(hold_t)
            p_all.append(np.repeat(part.p[-1:], len(hold_t), axis=0))
            t0 = hold_t[-1]
        t0 += dt
    return Trajectory(np.concatenate(t_all), np.vstack(p_all), label)


@dataclass
class MotionStats:
    duration_s: float
    peak_speed: float  # mm/s
    peak_accel: float | None  # mm/s^2; None when the speed itself jumps (unbounded)
    speed_jumps: int  # instant changes of speed or direction
    largest_speed_jump: float  # mm/s
    accel_jumps: int | None  # instant changes of acceleration; None when speed jumps


def _count_events(flags: np.ndarray) -> int:
    """Number of runs of True (neighbouring samples belong to the same event)."""
    if flags.size == 0:
        return 0
    return int(np.sum(flags[1:] & ~flags[:-1]) + (1 if flags[0] else 0))


def motion_stats(
    traj: Trajectory, jump_threshold: float = 20.0, accel_jump_fraction: float = 0.1
) -> MotionStats:
    """Speed and acceleration figures for a uniformly sampled trajectory.

    The tool is taken to be at rest just before and just after the trajectory. A speed
    jump is a change in the velocity vector of more than ``jump_threshold`` mm/s between
    neighbouring samples (20,000 mm/s^2 at 1 kHz): the reference asks for an instant
    change of speed or direction. An acceleration jump is the same idea one derivative
    up: acceleration changing by more than ``accel_jump_fraction`` of its peak between
    neighbouring samples, i.e. a step rather than a ramp.
    """
    dt = float(traj.t[1] - traj.t[0])
    p = np.vstack([traj.p[:1], traj.p, traj.p[-1:]])
    v = np.diff(p, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    dv = np.linalg.norm(a, axis=1) * dt
    speed_flags = dv > jump_threshold
    speed_jumps = _count_events(speed_flags)
    if speed_jumps:
        peak_accel = None
        accel_jumps = None
    else:
        peak_accel = float(np.linalg.norm(a, axis=1).max())
        da = np.linalg.norm(np.diff(a, axis=0), axis=1)
        accel_jumps = _count_events(da > accel_jump_fraction * peak_accel)
    return MotionStats(
        duration_s=traj.duration,
        peak_speed=float(np.linalg.norm(v, axis=1).max()),
        peak_accel=peak_accel,
        speed_jumps=speed_jumps,
        largest_speed_jump=float(dv.max()) if speed_jumps else 0.0,
        accel_jumps=accel_jumps,
    )
