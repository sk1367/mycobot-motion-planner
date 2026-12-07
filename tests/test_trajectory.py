import numpy as np
import pytest

from cobot.trajectory import (
    fixed_delay_trajectory,
    min_jerk,
    motion_stats,
    safe_route,
    step_count,
    step_line,
    time_scaled_trajectory,
    trapezoid,
)


def test_step_line_counts_like_the_original():
    # original: n = max(1, int(max(|dx|, |dy|, |dz|) / step))
    start, end = [0.0, 0.0, 140.0], [-158.2, -101.77, 140.0]
    points = step_line(start, end, 10)
    assert len(points) == step_count(start, end, 10) == 15
    assert points[-1] == pytest.approx(end)
    assert points[0] == pytest.approx(np.array(start) + (np.array(end) - start) / 15)


def test_zero_length_step_line_still_sends_one_waypoint():
    points = step_line([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 10)
    assert points.shape == (1, 3)


def test_safe_route_drops_zero_length_segments():
    assert len(safe_route([0, 0, 80], [100, 0, 20], safe_z=80)) == 3
    assert len(safe_route([0, 0, 80], [100, 0, 20], safe_z=80, drop_repeats=False)) == 4
    corners = safe_route([0, 0, 20], [100, 50, 20], safe_z=80)
    assert corners[1] == pytest.approx([0, 0, 80])
    assert corners[2] == pytest.approx([100, 50, 80])


@pytest.mark.parametrize("profile", [min_jerk, trapezoid])
def test_profiles_go_from_zero_to_one_and_never_go_back(profile):
    tau = np.linspace(0, 1, 1001)
    s = profile(tau)
    assert s[0] == pytest.approx(0) and s[-1] == pytest.approx(1)
    assert np.all(np.diff(s) >= -1e-12)


def test_min_jerk_starts_and_ends_at_rest():
    h = 1e-4
    for tau in (0.0, 1.0):
        speed = (min_jerk(np.array([tau + h])) - min_jerk(np.array([tau - h])))[0] / (2 * h)
        assert abs(speed) < 1e-3


def test_trapezoid_rejects_impossible_ramps():
    with pytest.raises(ValueError):
        trapezoid(np.array([0.5]), ramp=0.6)


def _l_shaped_route():
    corners = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 60.0], [100.0, 0.0, 60.0]])
    segments = [step_line(a, b, 10) for a, b in zip(corners[:-1], corners[1:], strict=True)]
    durations = [len(s) * 0.1 for s in segments]
    return corners, segments, durations


def test_fixed_delay_jumps_at_start_corner_and_stop():
    corners, segments, _ = _l_shaped_route()
    stats = motion_stats(fixed_delay_trajectory(corners[0], np.vstack(segments), 0.1))
    assert stats.speed_jumps == 3
    assert stats.peak_accel is None
    assert stats.largest_speed_jump == pytest.approx(np.hypot(100, 100), rel=0.01)


def test_smooth_profiles_take_the_same_time_without_speed_jumps():
    corners, segments, durations = _l_shaped_route()
    original = fixed_delay_trajectory(corners[0], np.vstack(segments), 0.1)
    for profile in ("min-jerk", "trapezoid"):
        traj = time_scaled_trajectory(corners, durations, profile)
        stats = motion_stats(traj)
        assert traj.duration == pytest.approx(original.duration, abs=2e-3)
        assert traj.p[-1] == pytest.approx(corners[-1])
        assert stats.speed_jumps == 0
    assert motion_stats(time_scaled_trajectory(corners, durations, "min-jerk")).accel_jumps == 0
    assert motion_stats(time_scaled_trajectory(corners, durations, "trapezoid")).accel_jumps > 0


def test_time_scaled_trajectory_needs_one_duration_per_segment():
    corners, _, _ = _l_shaped_route()
    with pytest.raises(ValueError):
        time_scaled_trajectory(corners, [1.0], "min-jerk")
