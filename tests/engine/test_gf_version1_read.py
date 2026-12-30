"""Stage 2 reads a version 1 database whose source levels are not the bit-equal depths of the model.

Databases written before the database checks, under numpy 1.26, have no nfft and tb attributes and
source-depth levels computed in float64 from float32 data. Under numpy 2 (NEP 50) the same
subfault depth comes out in float32, 6.9e-8 km away (2.857699462890625 against 2.857699394226074 km for one
subfault of a production fault), so Stage 2 must match a source to the stored level within DEPTH_MATCH_KM. The
level's Green's functions are used unchanged, so the motions are bit-identical to those of the database with the
exact levels; a level farther than the tolerance is still refused."""

import shutil

import h5py
import numpy as np
import pytest

from shakermaker.gf_database import DEPTH_MATCH_KM
from tests.engine.run_inter_common import FK, _Capture, _model

KW = dict(scheme='tensor', showProgress=False, tmin=0.0, tmax=2.0, store="f32", freq_cut=8.0, f_err=6.4, **FK)
NUMPY_1_SHIFT = 2.857699462890625 - 2.857699394226074          # km, numpy 1.26 minus numpy 2.2.6


def _stage2(db, stage2):
    w = _Capture(db + "_out")
    _model().run_inter(stage=2, h5_database_name=db, stage2=stage2, writer=w, **KW)
    return w.data


def _as_version1(src, dst, shift):
    """Copy of the database src at dst in the older layout, its source levels moved by shift (km)."""
    for suffix in ("_gf.h5", "_map.h5"):
        shutil.copy(src + suffix, dst + suffix)
    with h5py.File(dst + "_gf.h5", "r+") as hg:
        del hg.attrs["gf_db_version"], hg.attrs["shakermaker_version"]
    with h5py.File(dst + "_map.h5", "r+") as hm:
        gt = hm["tensor"]
        del gt.attrs["nfft"], gt.attrs["tb"], gt.attrs["gf_db_version"], gt.attrs["shakermaker_version"]
        for gi in range(int(gt.attrs["ngrids"])):
            g = gt[f"g{gi}"]
            g["zs"][...] = g["zs"][:] + shift
            g.attrs["zmin"] += shift; g.attrs["zmax"] += shift


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    d = tmp_path_factory.mktemp("v1")
    new, old = str(d / "new"), str(d / "old")
    _model().run_inter(stage=1, h5_database_name=new, **KW)
    _as_version1(new, old, NUMPY_1_SHIFT)
    return new, old, d


@pytest.mark.parametrize("stage2", ["time", "freq"])
def test_version1_levels_of_numpy_1_are_read(dbs, stage2):
    new, old, _ = dbs
    assert 0 < NUMPY_1_SHIFT < DEPTH_MATCH_KM
    a, b = _stage2(new, stage2), _stage2(old, stage2)
    assert sorted(a) == sorted(b)
    for i in a:
        for k in range(4):
            assert np.array_equal(a[i][k], b[i][k])


def test_level_beyond_the_tolerance_is_refused(dbs):
    new, _, d = dbs
    far = str(d / "far")
    _as_version1(new, far, 2 * DEPTH_MATCH_KM)
    with pytest.raises(ValueError, match="outside the tensor grid"):
        _stage2(far, "time")
