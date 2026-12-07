import numpy as np
import pytest

from cobot.kinematics import ArmModel, rotation_angle_between, tool_down_rotation


def test_zero_pose_matches_hand_calculation(model):
    # At zero the arm stands straight up: 173.9 + 135 + 120 to joint 4, then 87.78 more
    # to joint 6. The 95 mm wrist offset and the 65.5 mm flange both point along -y.
    flange = model.fk(np.zeros(6))[:3, 3]
    assert flange == pytest.approx([0.0, -160.5, 516.68], abs=1e-9)


def test_link_points_show_the_wrist_offset_corner(model):
    links = model.link_points(np.zeros(6))
    assert len(links) > len(model.joint_points(np.zeros(6))) - 1
    # the top of the forearm, before the 95 mm sideways offset, is a corner of the drawing
    assert np.any(np.all(np.isclose(links, [0.0, 0.0, 428.9]), axis=1))


def test_jacobian_matches_finite_differences(model):
    q = np.random.default_rng(1).uniform(-1.0, 1.0, 6)
    jac = model.jacobian(q)
    eps = 1e-6
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        lin = (model.fk(q + dq)[:3, 3] - model.fk(q - dq)[:3, 3]) / (2 * eps)
        rot = (model.fk(q + dq)[:3, :3] @ model.fk(q - dq)[:3, :3].T - np.eye(3)) / (2 * eps)
        ang = np.array([rot[2, 1], rot[0, 2], rot[1, 0]])
        assert jac[:3, i] == pytest.approx(lin, abs=1e-5)
        assert jac[3:, i] == pytest.approx(ang, abs=1e-5)


@pytest.mark.parametrize("seed", range(5))
def test_ik_reaches_poses_produced_by_fk(model, seed):
    rng = np.random.default_rng(seed)
    q_true = rng.uniform(model.limits[:, 0], model.limits[:, 1]) * 0.6
    pose = model.fk(q_true)
    result = model.ik(pose[:3, 3], pose[:3, :3])
    assert result.ok
    assert model.within_limits(result.q)
    solved = model.fk(result.q)
    assert np.linalg.norm(solved[:3, 3] - pose[:3, 3]) < 0.5
    assert rotation_angle_between(solved[:3, :3], pose[:3, :3]) < np.radians(0.5)


def test_tool_down_rotation_points_down():
    rot = tool_down_rotation(np.radians(30))
    assert rot[:, 2] == pytest.approx([0, 0, -1])
    assert np.linalg.det(rot) == pytest.approx(1.0)
    assert rot[:, 0] == pytest.approx([np.cos(np.radians(30)), np.sin(np.radians(30)), 0])


def test_flange_cannot_reach_the_centre_of_its_own_base(model):
    result = model.ik([0.0, 0.0, 0.0], None)
    assert not result.ok
    assert result.position_error > 30


def test_accept_test_that_always_fails_is_reported(model):
    target = model.fk(model.ready_q)[:3, 3]
    result = model.ik(target, None, accept=lambda q: False, restarts=2)
    assert result.ok and not result.accepted


def test_limits_shape_is_checked():
    with pytest.raises(ValueError):
        ArmModel(limits_deg=np.zeros((5, 2)))
