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


def _run_two_passes(db, **kw):
    m = _model()
    ws = [_Capture(f"unused{k}") for k in range(2)]
    m.run_inter(stage=2, h5_database_name=db, scheme='tensor', stage2='freq', backend='cpu',
                ruptures=[(m._source, w) for w in ws], resources={"mem_gb": 0.001},        # one rupture per pass
                showProgress=False, tmin=0.0, tmax=2.0, freq_cut=8.0, f_err=6.4, **FK, **kw)
    return [w.data for w in ws]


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


def test_every_pass_of_several_ruptures_checks_the_version(tmp_path):
    db = str(tmp_path / "gf")
    _run(db, 'all')
    assert [len(d) for d in _run_two_passes(db, gf_db_version=GF_DATABASE_VERSION)] == [137, 137]
    _unstamp(db)
    with pytest.raises(ValueError, match="unstamped, written by ShakerMaker <= 3.0.0"):
        _run_two_passes(db, gf_db_version=GF_DATABASE_VERSION)


@pytest.mark.parametrize("stage", [0, 1])
def test_required_version_needs_stage_2(tmp_path, stage):
    with pytest.raises(ValueError, match="gf_db_version is checked by Stage 2"):
        _run(str(tmp_path / "gf"), stage, gf_db_version=GF_DATABASE_VERSION)


@pytest.mark.parametrize("stage2", ["time", "freq"])
def test_a_stamp_in_the_gf_file_only_is_read(tmp_path, stage2):
    db = str(tmp_path / "gf")
    _run(db, 'all')
    with h5py.File(db + "_map.h5", "r+") as f:
        del f["tensor"].attrs["gf_db_version"], f["tensor"].attrs["shakermaker_version"]
    run = (lambda v: _run(db, 2, gf_db_version=v)) if stage2 == "time" else (lambda v: _run_two_passes(db, gf_db_version=v))
    run(GF_DATABASE_VERSION)
    with pytest.raises(ValueError, match="gf_db_version = 1 \\(database 2\\)"):
        run(1)
