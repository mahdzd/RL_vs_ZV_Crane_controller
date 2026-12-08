"""Trivial smoke test so the suite is green from the start."""

import crane_rl


def test_import_version():
    assert isinstance(crane_rl.__version__, str)


def test_nominal_cfg_loads(nominal_cfg):
    assert nominal_cfg.plant.l == 6.0
