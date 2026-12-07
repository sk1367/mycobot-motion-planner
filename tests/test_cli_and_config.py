import sys
import types

import numpy as np
import pytest

from cobot import arm as arm_module
from cobot.cli import main
from cobot.config import load_cell


def test_audit_exit_codes(config_dir, capsys):
    assert main(["audit", "--cell", str(config_dir / "original_cell.yaml")]) == 1
    assert "3 of 4 poses failed: HOME, POS_A, POS_B" in capsys.readouterr().out
    assert main(["audit", "--cell", str(config_dir / "demo_cell.yaml")]) == 0


def test_run_in_simulation(config_dir, capsys):
    assert main(["run", "--cell", str(config_dir / "demo_cell.yaml"), "--jobs", "A,B"]) == 0
    out = capsys.readouterr().out
    assert "Safety checks passed" in out and "Run complete (simulator" in out


def test_run_refuses_an_unsafe_plan(config_dir, capsys):
    cell = str(config_dir / "original_cell.yaml")
    assert main(["run", "--cell", cell, "--target", "POS_A", "--dry-run"]) == 1
    assert "Refusing to run" in capsys.readouterr().out


def test_run_rejects_unknown_target(config_dir):
    assert main(["run", "--cell", str(config_dir / "demo_cell.yaml"), "--jobs", "A,Z"]) == 2


def _write(tmp_path, text):
    path = tmp_path / "cell.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_config_errors_are_readable(tmp_path):
    with pytest.raises(ValueError, match="missing required poses"):
        load_cell(_write(tmp_path, "poses:\n  HOME: {x: 1, y: 2, z: 3}\n"))
    with pytest.raises(ValueError, match="no matching pose"):
        load_cell(
            _write(
                tmp_path,
                "poses:\n  HOME: {x: 1, y: 2, z: 3}\n  PICK: {x: 1, y: 2, z: 3}\ntargets: [A]\n",
            )
        )
    with pytest.raises(ValueError, match="frame must be"):
        load_cell(_write(tmp_path, "frame: wrist\n"))
    with pytest.raises(ValueError, match="numeric x, y and z"):
        load_cell(_write(tmp_path, "poses:\n  HOME: {x: 1, y: 2}\n"))


class FakeRobot:
    """Stands in for pymycobot.MyCobot320 so the hardware path can be tested."""

    def __init__(self, port, baud):
        self.port, self.baud, self.calls = port, baud, []
        self.coords_reply = [170.0, 0.0, 180.0, -180.0, 0.0, -90.0]

    def send_coords(self, coords, speed, mode):
        self.calls.append(("send_coords", list(coords), speed, mode))

    def set_gripper_state(self, flag, speed):
        self.calls.append(("gripper", flag, speed))

    def get_coords(self):
        return self.coords_reply

    def stop(self):
        self.calls.append(("stop",))


def test_hardware_backend_sends_flange_coordinates(demo_cell, monkeypatch):
    monkeypatch.setitem(sys.modules, "pymycobot", types.SimpleNamespace(MyCobot320=FakeRobot))
    monkeypatch.setattr(arm_module.time, "sleep", lambda s: None)
    robot = arm_module.MyCobotArm(demo_cell)
    robot.move_to(np.array([230.0, 0.0, 20.0]))
    robot.grip(True)
    name, coords, speed, mode = robot.mc.calls[0]
    assert coords == pytest.approx([230.0, 0.0, 120.0, -180.0, 0.0, -90.0])  # +100 mm tool
    assert (speed, mode) == (60, 1)
    assert robot.mc.calls[1] == ("gripper", 1, 50)
    assert robot.position() == pytest.approx([170.0, 0.0, 80.0])
    robot.mc.coords_reply = -1  # what pymycobot returns when a read fails
    assert robot.position() is None
