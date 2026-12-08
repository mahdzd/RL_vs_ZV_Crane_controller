"""Shared pytest fixtures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from crane_rl.config import EnvConfig, load_env_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "env"
NOMINAL_CFG_PATH = CONFIG_DIR / "crane_nominal.yaml"
ZVD_CFG_PATH = CONFIG_DIR / "crane_zvd_matched.yaml"
RANDOMIZED_CFG_PATH = CONFIG_DIR / "crane_randomized.yaml"


@pytest.fixture
def nominal_cfg() -> EnvConfig:
    """Nominal environment configuration."""
    return load_env_config(NOMINAL_CFG_PATH)


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded NumPy generator."""
    return np.random.default_rng(0)
