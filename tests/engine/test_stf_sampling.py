"""One STF resampling for run(), the time path and the frequency path of run_inter.

All three call shakermaker.sourcetimefunction.resample_stf: run() through stf.convolve (the pair's own step), the two
Stage 2 paths through _STFCache (the nominal dt). For a step that is not commensurate with dt (the V7 sin pulses) and for one
that is, the three give the same samples when the pair step equals dt, and the same up to the last bits of the step otherwise."""

import numpy as np
import pytest
from scipy.signal import fftconvolve

from shakermaker.shakermaker import _STFCache
from shakermaker.sourcetimefunction import resample_stf
from shakermaker.stf_extensions import Discrete

DT = 0.005


def _stf(step, last):
    t = np.arange(0.0, 0.2 + 1e-12, step)
    data = np.sin(np.pi * t / t[-1]) + last * t / t[-1]          # `last` makes the final sample non-zero
    stf = Discrete(data, t)
    stf.dt = DT
    return stf


@pytest.mark.parametrize("step", [0.0071, 0.01])               # not commensurate with dt, commensurate
@pytest.mark.parametrize("last", [0.0, 0.5])
def test_three_paths_sample_the_same_stf(step, last):
    stf = _stf(step, last)
    helper = resample_stf(stf.t, stf.data, DT)
    cached = _STFCache().get(stf, DT)[0]
    assert np.array_equal(cached, helper)
    val = np.random.default_rng(1).standard_normal(400)
    t = np.arange(400) * DT
    via_convolve = stf.convolve(val, t)
    assert np.allclose(via_convolve, fftconvolve(val, helper, mode="full")[:400] * DT, rtol=0, atol=1e-12)


@pytest.mark.parametrize("step", [0.0071, 0.01])
def test_pair_step_differs_from_dt_in_the_last_bits_only(step):
    stf = _stf(step, 0.5)
    pair_dt = (DT + 0.123456789) - 0.123456789                   # what run() takes as t[1] - t[0]
    a, b = resample_stf(stf.t, stf.data, DT), resample_stf(stf.t, stf.data, pair_dt)
    n = min(len(a), len(b))
    assert np.allclose(a[:n - 1], b[:n - 1], rtol=0, atol=1e-9 * np.abs(a).max())
    assert abs(len(a) - len(b)) <= 1
