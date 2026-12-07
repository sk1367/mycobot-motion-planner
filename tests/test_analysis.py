"""Regression tests for the numbers quoted in the README."""

import pytest

from cobot.analysis import (
    MIN_JERK,
    ORIGINAL,
    TRAPEZOID,
    cycle_breakdown,
    cycle_trajectories,
    feasible_band,
    profile_stats,
    safe_z_sweep,
    seconds_per_10mm,
)


def test_cycle_breakdown(demo_cell):
    parts = cycle_breakdown(demo_cell, "A")
    assert parts["total"] == pytest.approx(10.4)
    assert parts["gripper waits"] == pytest.approx(4.0)
    assert parts["total"] == pytest.approx(sum(v for k, v in parts.items() if k != "total"))


def test_profiles_share_the_cycle_time_but_not_the_jumps(demo_cell):
    stats = profile_stats(cycle_trajectories(demo_cell, "A"))
    durations = {name: s.duration_s for name, s in stats.items()}
    assert max(durations.values()) - min(durations.values()) < 0.01
    assert stats[ORIGINAL].speed_jumps == 10
    assert stats[TRAPEZOID].speed_jumps == 0 and stats[TRAPEZOID].accel_jumps > 0
    assert stats[MIN_JERK].speed_jumps == 0 and stats[MIN_JERK].accel_jumps == 0


def test_safe_height_band_and_cost(demo_cell):
    rows = safe_z_sweep(demo_cell, [50, 60, 120, 230, 240], [10.0], "A")
    by_z = {row.safe_z: row for row in rows}
    assert not by_z[50].clears_objects  # 40 mm blocks + 20 mm margin
    assert by_z[60].feasible and by_z[230].feasible
    assert not by_z[240].reachable
    assert feasible_band(rows) == (60.0, 230.0)
    assert seconds_per_10mm(rows, 10.0) == pytest.approx(0.4)
