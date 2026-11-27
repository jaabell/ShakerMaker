"""Block-wise HDF5 writers (Stage 2 batched output).

The progressive writers buffer stations and write blocks of rows, interpolate
with np.interp (or copy when the station is already on the output grid) and
use chunks of whole stations of about 64 KB. These tests check that the file
holds the same values as the original per-station writer, a minimal copy of
which is kept here (`_reference_rows`): interp1d per component, backward
difference, cumulative trapezoid, rows E, N, Z of station i at 3*i.

The MPI side (batched Stage 2 against one rank, arrival-order receive) is
checked in tests/engine/mpi_engine_contract.py.
"""

import h5py
import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d

from shakermaker.sl_extensions import DRMBox
from shakermaker.slw_extensions import DRMHDF5StationListWriter, HDF5StationListWriter
from shakermaker.slw_extensions import hdf5stationlistwriter as hw
from shakermaker.station import Station
from shakermaker.stationlist import StationList

TMIN, TMAX, DT = 0.0, 2.0, 0.01


def _reference_rows(t, zz, ee, nn, t_final, dt):
    """The per-station path of the writers before block writing."""
    def interp(y):
        return interp1d(t, y, fill_value=(y[0], y[-1]), bounds_error=False)(t_final)
    vel, acc, dis = [], [], []
    for y in (ee, nn, zz):
        v = interp(y)
        a = np.zeros(len(v)); a[1:] = (v[1:] - v[:-1]) / dt
        vel.append(v); acc.append(a)
        dis.append(cumulative_trapezoid(v, t_final, initial=0.))
    return np.array(vel), np.array(acc), np.array(dis)


def _set_response(station, rng, on_grid):
    """Give a station a random response, on the output grid or on a shifted,
    coarser grid that extends past both ends of the output window."""
    if on_grid:
        t = np.arange(TMIN, TMAX, DT)
    else:
        dti = DT * rng.uniform(1.1, 1.9)
        t0 = TMIN - rng.uniform(0.05, 0.3)
        t = t0 + dti * np.arange(int((TMAX + 0.3 - t0) / dti))
    station._t = t
    station._z, station._e, station._n = rng.standard_normal((3, len(t)))
    station._initialized = True


def _expected(stations, t_final):
    ref = [_reference_rows(s._t, s._z, s._e, s._n, t_final, DT) for s in stations]
    return {name: np.concatenate([r[i] for r in ref]) if ref else None
            for i, name in enumerate(("velocity", "acceleration", "displacement"))}


@pytest.mark.parametrize("on_grid", [True, False])
@pytest.mark.parametrize("block", [None, 7])
def test_hdf5_writer_matches_per_station_path(tmp_path, monkeypatch, on_grid, block):
    if block is not None:
        # several blocks, the last one partial
        monkeypatch.setattr(hw, "_block_stations", lambda nt, ns, budget_bytes=None: block)
    rng = np.random.default_rng(1 if on_grid else 2)
    stations = [Station([rng.uniform(), rng.uniform(), rng.uniform()], internal=bool(i % 2))
                for i in range(40)]
    for s in stations:
        _set_response(s, rng, on_grid)
    sl = StationList(stations, {})
    out = tmp_path / "w.h5"
    w = HDF5StationListWriter(str(out))
    w.initialize(sl, 0, tmin=TMIN, tmax=TMAX, dt=DT, writer_mode="progressive")
    # arrival order as from the batched Stage 2: blocks out of order
    order = np.concatenate([np.arange(20, 30), np.arange(0, 10), np.arange(30, 40),
                            np.arange(10, 20)])
    for i in order:
        w.write_station(stations[i], int(i))
    w.close()

    t_final = np.arange(TMIN, TMAX, DT)
    exp = _expected(stations, t_final)
    with h5py.File(out, "r") as f:
        d = f["Data"]
        for name, ref in exp.items():
            assert d[name].shape == ref.shape
            assert np.array_equal(d[name][...], ref), name
            assert d[name].chunks == (hw._chunk_rows(len(t_final), 40), len(t_final))
        assert np.array_equal(d["xyz"][...], np.array([s.x for s in stations]))
        assert np.array_equal(d["internal"][...], [s.is_internal for s in stations])
        assert int(d.attrs["n_written"]) == 40


def test_chunk_rows():
    # whole stations of about 64 KB, never more stations than the file has
    assert hw._chunk_rows(250, 132651) == 3 * (64 * 1024 // (3 * 250 * 8))
    assert hw._chunk_rows(250, 132651) % 3 == 0
    assert hw._chunk_rows(250, 5) == 15
    assert hw._chunk_rows(10 ** 6, 100) == 3         # one station above 64 KB
    assert hw._block_stations(250, 10, budget_bytes=10 ** 9) == 10
    assert hw._block_stations(250, 10 ** 6, budget_bytes=9 * 250 * 8 * 100) == 100


@pytest.mark.parametrize("on_grid", [True, False])
@pytest.mark.parametrize("block", [None, 5])
def test_drm_writer_matches_per_station_path(tmp_path, monkeypatch, on_grid, block):
    if block is not None:
        monkeypatch.setattr(hw, "_block_stations", lambda nt, ns, budget_bytes=None: block)
    rng = np.random.default_rng(3 if on_grid else 4)
    box = DRMBox([0.0, 0.0, 0.0], [2, 2, 2], [0.01, 0.01, 0.01], metadata={"name": "t"})
    stations = [box.get_station_by_id(i) for i in range(box.nstations)]
    assert stations[-1].metadata.get("name") == "QA"
    for s in stations:
        _set_response(s, rng, on_grid)
    out = tmp_path / "w.h5drm"
    w = DRMHDF5StationListWriter(str(out))
    w.initialize(box, 0, tmin=TMIN, tmax=TMAX, dt=DT, writer_mode="progressive")
    n = box.nstations - 1
    # QA in the middle of the stream, boundary nodes in reverse order
    order = list(range(n - 1, n // 2, -1)) + [n] + list(range(n // 2, -1, -1))
    for i in order:
        w.write_station(stations[i], i)
    w.close()

    t_final = np.arange(TMIN, TMAX, DT)
    exp = _expected(stations[:-1], t_final)
    exp_qa = _expected(stations[-1:], t_final)
    with h5py.File(out, "r") as f:
        d, qa = f["DRM_Data"], f["DRM_QA_Data"]
        for name, ref in exp.items():
            assert d[name].shape == ref.shape
            assert np.array_equal(d[name][...], ref), name
            assert d[name].chunks == (hw._chunk_rows(len(t_final), n), len(t_final))
            assert np.array_equal(qa[name][...], exp_qa[name]), "QA " + name
        assert np.array_equal(d["xyz"][...], np.array([s.x for s in stations[:-1]]))
        assert np.array_equal(d["internal"][...], [s.is_internal for s in stations[:-1]])
        assert np.array_equal(qa["xyz"][0], stations[-1].x)
        assert int(d.attrs["n_written"]) == n
