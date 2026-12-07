import numpy as np

from cobot.safety import (
    Issue,
    ValidationReport,
    audit_cell,
    audit_table,
    check_cell,
    check_point,
    validate_waypoints,
)
from cobot.trajectory import step_line


def test_original_script_poses_fail_except_pick(original_cell, model):
    rows = {row.name: row for row in audit_cell(original_cell, model)}
    assert not rows["HOME"].pose.reachable  # x = y = z = 0 is the centre of the base
    assert rows["POS_A"].pose.inside_keepout and rows["POS_B"].pose.inside_keepout
    assert rows["PICK"].ok
    assert [name for name, row in rows.items() if not row.ok] == ["HOME", "POS_A", "POS_B"]


def test_demo_cell_passes_audit(demo_cell, model):
    rows = audit_cell(demo_cell, model)
    assert all(row.ok for row in rows)
    verdicts = [line.rstrip(" |").split("|")[-1].strip() for line in audit_table(rows).splitlines()]
    assert verdicts[2:] == ["pass"] * len(rows)  # skip the header and the rule


def test_point_next_to_the_base_is_in_the_keep_out_zone(demo_cell, model):
    check = check_point(demo_cell, model, [30.0, 0.0, 50.0])
    assert check.inside_keepout and not check.ok


def test_tool_tip_below_the_table_is_rejected(demo_cell, model):
    check = check_point(demo_cell, model, [220.0, 0.0, -5.0])
    assert check.below_table and not check.ok


def test_safe_height_must_clear_the_tallest_object(demo_cell):
    assert check_cell(demo_cell) == []
    low = demo_cell.with_changes(safe_z=50.0)
    issues = check_cell(low)
    assert len(issues) == 1 and "below the tallest object" in issues[0].message


def test_large_joint_change_between_waypoints_is_flagged(demo_cell, model):
    # Start from the ready pose (in front of the base), then ask for B, far off to the
    # side: the arm would have to swing, which the check reports as a joint jump.
    b = demo_cell.pose("B").xyz()
    report = validate_waypoints(demo_cell, model, [(b, 0.0, "B")], q_start=model.ready_q)
    assert any("joint jump" in issue.message for issue in report.issues)


def test_consecutive_issues_are_grouped():
    report = ValidationReport(
        issues=[
            Issue(0, "leg 1", "unreachable (closest solution 38 mm away)"),
            Issue(1, "leg 1", "unreachable (closest solution 37 mm away)"),
            Issue(2, "leg 1", "unreachable (closest solution 39 mm away)"),
            Issue(5, "leg 1", "unreachable (closest solution 50 mm away)"),
            Issue(None, "safe height", "too low"),
        ]
    )
    assert report.summary() == [
        "waypoints 0-2 (leg 1): unreachable",
        "waypoint 5 (leg 1): unreachable",
        "safe height: too low",
    ]


def test_validation_keeps_one_arm_configuration(demo_cell, model):
    # Lift from PICK, then cross to above A in 10 mm steps: each step should need only a
    # small joint change, because every solve starts from the previous solution.
    pick, a = demo_cell.pose("PICK").xyz(), demo_cell.pose("A").xyz()
    above_pick = np.array([pick[0], pick[1], 80.0])
    waypoints = [(p, 0.0, "lift") for p in step_line(pick, above_pick, 10)]
    waypoints += [(p, 0.0, "across") for p in step_line(above_pick, [a[0], a[1], 80.0], 10)]
    report = validate_waypoints(demo_cell, model, waypoints)
    assert report.ok
    assert np.degrees(np.max(np.abs(np.diff(report.joint_path(), axis=0)))) < 10
