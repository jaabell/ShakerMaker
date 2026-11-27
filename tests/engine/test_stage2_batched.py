"""Block-wise HDF5 writers (Stage 2 batched output).

The progressive writers buffer stations and write blocks of rows, interpolate
with np.interp (or copy when the station is already on the output grid) and
use chunks of whole stations of about 64 KB. These tests check that the file
holds the same values as the original per-station writer, a minimal copy of
which is kept here (`_reference_rows`): interp1d per component, backward
difference, cumulative trapezoid, rows E, N, Z of station i at 3*i.

The MPI side (batched Stage 2 against one rank, arrival-order receive) is
checked in tests/engine/mpi_engine_contract.py. Here, under mpirun: a writer
whose last block fails inside close() aborts every rank instead of leaving
them waiting (run this module with mpirun to get that case).
"""

import os
import shutil
import subprocess
import sys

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


def test_set_response_keeps_the_grid():
    # A response handed over with set_response is the original, grid included;
    # adding it again rebuilds the grid from t[1] - t[0] and in some of these
    # windows gains or loses a sample.
    rng = np.random.default_rng(0)
    readded_differs = 0
    for dt in (0.005, 0.01, 0.025):
        for tmin in (0.0, 0.1, 0.37):
            for _ in range(100):
                tmax = tmin + rng.integers(100, 2000) * dt * rng.choice([1.0, 0.9999])
                t_arr = np.arange(0, 1024 * dt, dt) + rng.uniform(-1, 3)
                z = rng.standard_normal(1024)
                a = Station([0, 0, 0]); a.add_to_response(z, -z, 2 * z, t_arr, tmin, tmax)
                ref = a.get_response()
                b = Station([0, 0, 0]); b.set_response(*ref)
                assert all(np.array_equal(x, y) for x, y in zip(b.get_response(), ref))
                c = Station([0, 0, 0]); c.add_to_response(*ref, tmin, tmax)
                readded_differs += len(c.get_response()[3]) != len(ref[3])
    assert readded_differs > 0


class _FailingCloseWriter(HDF5StationListWriter):
    """Raises in the flush of the last block, which close() writes."""

    def close(self):
        self._closing = True
        super().close()

    def _flush_block(self):
        if getattr(self, "_closing", False):
            raise RuntimeError("injected failure in the last block")
        super()._flush_block()


def _failing_close_run(work):
    from mpi4py import MPI
    from shakermaker.cm_library.LOH import SCEC_LOH_1
    from shakermaker.faultsource import FaultSource
    from shakermaker.pointsource import PointSource
    from shakermaker.shakermaker import ShakerMaker
    from shakermaker.stf_extensions.gaussian import Gaussian
    stf = Gaussian(t0=0.36, freq=1 / 0.06, M0=1000.0, derivative=False)
    src = FaultSource([PointSource([0.0, 0.0, 1.5], [0.0, 90.0, 0.0], stf=stf)], {})
    sta = StationList([Station([2.0 + 0.5 * i, -1.0 + 0.5 * j, 0.0]) for i in range(8) for j in range(5)], {})
    model = ShakerMaker(SCEC_LOH_1(), src, sta)
    w = _FailingCloseWriter(os.path.join(work, "out.h5")) if MPI.COMM_WORLD.rank == 0 else None
    model.run_nearest(h5_database_name=os.path.join(work, "db.h5"), dt=0.02, nfft=256, dk=0.1, tb=50,
                      delta_h=0.0025, delta_v_rec=0.0025, delta_v_src=0.2, writer=w,
                      writer_mode="progressive", tmin=0.0, tmax=4.0, showProgress=False)


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="mpirun not available")
def test_failing_writer_close_aborts_every_rank(tmp_path):
    env = dict(os.environ, SHAKERMAKER_NO_BANNER="1", OMP_NUM_THREADS="1", HDF5_USE_FILE_LOCKING="FALSE")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cmd = ["mpirun", "--oversubscribe", "-n", "4", sys.executable, "-m", "tests.engine.test_stage2_batched",
           str(tmp_path)]
    try:
        out = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        pytest.fail("a failing writer close() left the ranks waiting")
    assert out.returncode != 0
    assert "injected failure in the last block" in out.stdout + out.stderr


if __name__ == "__main__":
    _failing_close_run(sys.argv[1])
