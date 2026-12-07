from pathlib import Path

import pytest

from cobot.config import load_cell
from cobot.kinematics import ArmModel

CONFIG = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture(scope="session")
def model() -> ArmModel:
    return ArmModel()


@pytest.fixture(scope="session")
def demo_cell():
    return load_cell(CONFIG / "demo_cell.yaml")


@pytest.fixture(scope="session")
def original_cell():
    return load_cell(CONFIG / "original_cell.yaml")


@pytest.fixture(scope="session")
def config_dir() -> Path:
    return CONFIG
