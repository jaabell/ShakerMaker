"""Version of the run_inter Stage 1 database.

The FK core sums the wavenumbers as a matrix product, so a new database is not
bit-equal to an old one (up to ~1e-5 of the peak). Stage 1 stamps the GF file with
gf_db_version = GF_DATABASE_VERSION and shakermaker_version; a database without the
attributes is of unknown version (ShakerMaker <= 3.0.0), and Stage 2 must read it as before."""

import h5py
import numpy as np
import pytest

from shakermaker.gf_database import GF_DATABASE_VERSION
from shakermaker.version import shakermaker_version
from tests.engine.run_inter_common import FK, _Capture, _model


def _run(db, stage, **kw):
    w = _Capture("unused")
    _model().run_inter(stage=stage, h5_database_name=db, scheme='tensor', stage2='time', writer=w,
                       showProgress=False, tmin=0.0, tmax=2.0, store="f32", freq_cut=8.0, f_err=6.4, **FK, **kw)
    return w.data


def _unstamp(db):
    for suffix, group in (("_gf.h5", None), ("_map.h5", "tensor")):
        with h5py.File(db + suffix, "r+") as f:
            attrs = (f[group] if group else f).attrs
            del attrs["gf_db_version"], attrs["shakermaker_version"]


def test_stage1_stamps_the_version_and_stage2_reads_an_unstamped_file(tmp_path):
    db = str(tmp_path / "gf")
    new = _run(db, 'all')
    for suffix, group in (("_gf.h5", None), ("_map.h5", "tensor")):       # both files carry the stamp
        with h5py.File(db + suffix, "r") as f:
            attrs = (f[group] if group else f).attrs
            assert GF_DATABASE_VERSION == 2 and int(attrs["gf_db_version"]) == 2
            assert attrs["shakermaker_version"] == shakermaker_version
    same = _run(db, 2, gf_db_version=GF_DATABASE_VERSION)                  # the required version matches
    _unstamp(db)                                                          # now an unstamped database
    old = _run(db, 2)
    for i in new:
        for k in range(4):
            assert np.array_equal(old[i][k], new[i][k]) and np.array_equal(same[i][k], new[i][k])


def test_required_version_rejects_another_version_and_an_unstamped_file(tmp_path):
    db = str(tmp_path / "gf")
    _run(db, 'all')
    with pytest.raises(ValueError, match="gf_db_version = 1 \\(database 2\\)"):
        _run(db, 2, gf_db_version=1)
    _unstamp(db)
    with pytest.raises(ValueError, match="unstamped, written by ShakerMaker <= 3.0.0"):
        _run(db, 2, gf_db_version=GF_DATABASE_VERSION)
    _run(db, 2)                                                           # without a requirement it still reads
