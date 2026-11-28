"""The arrival times of stage2_freq (one core.subtravn call for many distances) are the
float32 values of shakermaker._subtrav_t0, the call per pair used by the time path."""

import copy

import numpy as np

import shakermaker.shakermaker as sm
from shakermaker.stage2_freq import subtrav_t0
from tests.engine.test_stage2_freq import _model


def test_vectorised_t0_is_bit_identical():
    crust = _model()._crust
    crust.depth_tol = 1e-6
    crusts = {}

    def crust_for(z_src, z_rec):
        key = (float(z_src), float(z_rec))
        if key not in crusts:
            aux = copy.deepcopy(crust); aux.split_at_depth(z_src); aux.split_at_depth(z_rec); crusts[key] = aux
        return crusts[key]

    rng = np.random.default_rng(11)
    tbdt = np.float32(np.float32(200) * np.float32(0.005))
    one, many = {}, {}
    pairs = 0
    for z_src in (0.1, 0.9, 3.0, 3.4, 16.0):           # every layer, sources above and below receivers
        for z_rec in (0.0, 0.015, 0.5, 4.0):
            x = (20.0 * rng.random(500)).astype(np.float32)
            ref = np.array([sm._subtrav_t0(crust_for, z_src, z_rec, xi, tbdt, one) for xi in x])
            got = subtrav_t0(crust_for, z_src, z_rec, x, tbdt, many)
            assert got.dtype == np.float32 and np.array_equal(got, ref)
            pairs += len(x)
    assert pairs == 10000
