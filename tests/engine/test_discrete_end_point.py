"""Discrete samples the whole function: the last sample of the specification is the end point."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from shakermaker.stf_extensions import Discrete


@pytest.mark.parametrize("dt", [0.005, 0.01, 0.02])
def test_end_on_the_grid_is_included(dt):
    t = np.arange(0.0, 0.2 + 1e-12, 0.01)
    data = np.linspace(0.0, 0.6, len(t))            # ends non-zero
    stf = Discrete(data, t)
    stf.dt = dt
    assert stf.t[-1] == pytest.approx(0.2)
    assert stf.data[-1] == pytest.approx(0.6)
    assert stf.t[0] == 0.0 and np.allclose(np.diff(stf.t), dt)


def test_end_off_the_grid_is_covered():
    t = np.array([0.0, 0.05, 0.1, 0.17])
    data = np.array([0.0, 1.0, 0.5, 0.25])
    stf = Discrete(data, t)
    stf.dt = 0.03
    assert stf.t[-1] >= 0.17 and stf.t[-1] - 0.17 < 0.03     # first grid point at or after the end
    assert stf.data[-1] == pytest.approx(0.25)               # holds the end value
    assert len(stf.t) == 7


def test_area_matches_the_function():
    t = np.linspace(0.0, 0.2, 21)
    data = np.sin(np.pi * t / 0.2) ** 2 + 0.3          # non-zero ends
    stf = Discrete(data, t)
    stf.dt = 0.005
    assert trapezoid(stf.data, stf.t) == pytest.approx(trapezoid(data, t), rel=2e-3)
