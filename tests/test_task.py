import numpy as np
import pytest

from cobot.arm import SimArm
from cobot.task import (
    Grip,
    Move,
    ask_cycles,
    ask_target,
    estimated_duration,
    execute,
    go_safe,
    moves_of,
    parse_jobs,
    plan_job,
    validate_plan,
)


def test_plan_has_the_expected_gripper_sequence(demo_cell):
    steps = plan_job(demo_cell, ["A", "B"])
    grips = [s.closed for s in steps if isinstance(s, Grip)]
    assert grips == [False, True, False, True, False]
    assert isinstance(steps[0], Grip) and steps[0].closed is False


def test_go_safe_lifts_then_crosses_then_descends(demo_cell):
    pick = demo_cell.pose("PICK").xyz()
    moves = go_safe(demo_cell, pick, 0.0, "A", "test")
    segments = [m.segment for m in moves]
    assert segments == sorted(segments, key=["lift", "transit", "descend"].index)
    lift = np.array([m.tcp for m in moves if m.segment == "lift"])
    transit = np.array([m.tcp for m in moves if m.segment == "transit"])
    assert np.allclose(lift[:, :2], pick[:2])  # straight up
    assert np.allclose(transit[:, 2], demo_cell.safe_z)  # across at the safe height
    assert moves[-1].tcp == pytest.approx(demo_cell.pose("A").xyz())


def test_plan_from_somewhere_else_goes_home_first(demo_cell):
    start = np.array([200.0, 50.0, 100.0])
    steps = plan_job(demo_cell, ["A"], start=start)
    first_move = next(s for s in steps if isinstance(s, Move))
    assert first_move.label.startswith("go home")


def test_unknown_target_is_refused(demo_cell):
    with pytest.raises(ValueError, match="unknown target"):
        plan_job(demo_cell, ["C"])


def test_demo_plan_passes_and_original_plan_fails(demo_cell, original_cell):
    assert validate_plan(demo_cell, plan_job(demo_cell, ["A", "B"])).ok
    report = validate_plan(original_cell, plan_job(original_cell, ["POS_A"]), stop_at_first=True)
    assert not report.ok


def test_simulated_run_matches_the_timing_estimate(demo_cell):
    steps = plan_job(demo_cell, ["B"])
    arm = SimArm(demo_cell)
    result = execute(demo_cell, steps, arm)
    assert result.completed
    assert result.moves == len(moves_of(steps))
    assert arm.clock == pytest.approx(estimated_duration(demo_cell, steps))
    assert arm.events[-1].tcp == pytest.approx(demo_cell.pose("HOME").xyz())


class InterruptedArm:
    """Fake arm whose third move is interrupted with Ctrl+C."""

    def __init__(self):
        self.moves = 0
        self.stopped = False

    def move_to(self, tcp, yaw_deg=0.0):
        self.moves += 1
        if self.moves == 3:
            raise KeyboardInterrupt

    def grip(self, closed):
        pass

    def wait(self, seconds):
        pass

    def position(self):
        return None

    def stop(self):
        self.stopped = True


def test_ctrl_c_stops_the_arm(demo_cell):
    arm = InterruptedArm()
    result = execute(demo_cell, plan_job(demo_cell, ["A"]), arm)
    assert not result.completed and arm.stopped and result.moves == 2


def test_parse_jobs():
    assert parse_jobs(" a, B ,a", ("A", "B")) == ["A", "B", "A"]
    with pytest.raises(ValueError):
        parse_jobs("A,C", ("A", "B"))
    with pytest.raises(ValueError):
        parse_jobs(" , ", ("A", "B"))


def test_prompts_ask_again_until_the_answer_is_valid():
    answers = iter(["c", " b "])
    said = []
    assert ask_target(("A", "B"), ask=lambda _: next(answers), say=said.append) == "B"
    assert len(said) == 1
    answers = iter(["zero", "0", "101", "3"])
    assert ask_cycles(ask=lambda _: next(answers), say=said.append) == 3
