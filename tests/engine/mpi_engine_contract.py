"""MPI contract for run(), the exact pair-by-pair engine.

Run from the repository root with at least 2 ranks, e.g.

    mpirun -n 4 python -m tests.engine.mpi_engine_contract

It checks properties that only show up under MPI:

1. run() on every rank gives the one-rank motions bit for bit (rank 0 adds the
   pairs in the same order whoever computed them), with 4 ranks too when more
   are running, with receivers at depths that differ only by round-off (0.01
   and 0.03 - 0.02), which used to break the crust-model cache.
2. No NaN anywhere.
3. run() without a writer returns on every rank instead of hanging, and rank 0
   holds the one-rank responses (time grid included) with tmin = 0.25.
4. 'legacy' and 'progressive' write the same time grid and the same values.
5. Running twice on the same model gives the same motions (the stations start
   from zero on every run).
6. The DRM writer in 'legacy' mode: a close() slower than 30 s
   (SM_TEST_SLOW_CLOSE seconds, default 35) still produces a complete file
   identical to a fast close.

run_inter is covered by tests/engine/mpi_run_inter_tensor.py and
tests/engine/mpi_stage2_freq.py.

Prints ENGINE_MPI_CONTRACT_PASS on rank 0 when everything holds. Work files go
to SM_TEST_WORKDIR (default ./_engine_contract_work, removed at the end); it
must be visible to every rank.
"""

import os
import shutil
import time

import h5py
import numpy as np
from mpi4py import MPI

import shakermaker.shakermaker as sm_mod
from shakermaker.cm_library.LOH import SCEC_LOH_1
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.shakermaker import ShakerMaker
from shakermaker.sl_extensions import DRMBox
from shakermaker.slw_extensions import DRMHDF5StationListWriter, HDF5StationListWriter
from shakermaker.station import Station
from shakermaker.stationlist import StationList
from shakermaker.stf_extensions.gaussian import Gaussian

comm = MPI.COMM_WORLD
rank, nprocs = comm.rank, comm.size

FK = dict(dt=0.02, nfft=512, dk=0.1, tb=50, smth=1)
TMIN, TMAX = 0.0, 8.0
SLOW_CLOSE = float(os.environ.get("SM_TEST_SLOW_CLOSE", "35"))
FIELDS = ["velocity", "displacement", "acceleration"]

WORK = os.path.abspath(os.environ.get("SM_TEST_WORKDIR", "_engine_contract_work"))


def log(msg):
    if rank == 0:
        print(f"[engine-contract] {msg}", flush=True)


def stf():
    return Gaussian(t0=0.36, freq=1 / 0.06, M0=1000.0, derivative=False)


def fault_sources():
    # 12 point sources on a small dipping patch
    return FaultSource([PointSource([0.2 * i, 0.1 * j, 1.5 + 0.1 * j], [0.0, 90.0, 0.0], stf=stf())
                        for i in range(4) for j in range(3)], {})


def stations_with_roundoff_depths():
    # Three surface stations plus two whose depths differ only by round-off.
    z_a = 0.01
    z_b = 0.03 - 0.02          # 0.009999999999999998
    assert z_a != z_b and abs(z_a - z_b) < 1e-15
    xs = [([6.0, 8.0, 0.0], "a"), ([4.0, -3.0, 0.0], "b"), ([-5.0, 2.0, 0.0], "c"),
          ([6.0, 8.0, z_a], "deep_a"), ([6.0, 8.0, z_b], "deep_b")]
    return StationList([Station(x, metadata={"name": nm}) for x, nm in xs], {})


def new_model():
    return ShakerMaker(SCEC_LOH_1(), fault_sources(), stations_with_roundoff_depths())


def run(model, **kw):
    comm.Barrier()
    model.run(showProgress=False, **FK, **kw)
    comm.Barrier()


def on_ranks(n, fn):
    """Call fn() with the engine seeing only world ranks 0..n-1 (the others wait)."""
    sub = comm.Split(0 if rank < n else MPI.UNDEFINED, rank)
    saved = (sm_mod.comm, sm_mod.rank, sm_mod.nprocs)
    try:
        if sub != MPI.COMM_NULL:
            sm_mod.comm, sm_mod.rank, sm_mod.nprocs = sub, sub.rank, sub.size
            fn()
    finally:
        sm_mod.comm, sm_mod.rank, sm_mod.nprocs = saved
        if sub != MPI.COMM_NULL:
            sub.Free()
    comm.Barrier()


def read(path, groups, names):
    out = {}
    with h5py.File(path, "r") as f:
        for g in groups:
            for n in names:
                if f"{g}/{n}" in f:
                    out[f"{g}/{n}"] = f[f"{g}/{n}"][...]
    return out


def same(a, b):
    return len(a) == len(b) and all(a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in b)


class SlowCloseDRMWriter(DRMHDF5StationListWriter):
    def close(self):
        time.sleep(SLOW_CLOSE)
        super().close()


def main():
    assert nprocs >= 2, "run with mpirun -n 2 or more"
    if rank == 0:
        shutil.rmtree(WORK, ignore_errors=True)
        os.makedirs(WORK)
    comm.Barrier()
    p = lambda name: os.path.join(WORK, name)
    failures = []

    def check(cond, msg):
        if rank == 0:
            print(f"[engine-contract] {'ok  ' if cond else 'FAIL'} {msg}", flush=True)
            if not cond:
                failures.append(msg)

    # ---------------------------------------------------------------- 1 + 2
    counts = [1, nprocs] if nprocs <= 4 else [1, 4, nprocs]
    res = {}
    for n in counts:
        out = p(f"ranks_{n}.h5")
        on_ranks(n, lambda: new_model().run(writer=HDF5StationListWriter(out), writer_mode="progressive",
                                            tmin=TMIN, tmax=TMAX, showProgress=False, **FK))
        if rank == 0:
            res[n] = read(out, ["Data"], FIELDS)
    if rank == 0:
        for n in counts[1:]:
            check(same(res[n], res[1]), f"run() on {n} ranks == 1 rank bit for bit")
        check(all(np.all(np.isfinite(v)) for v in res[1].values()), "run() motions have no NaN")

    # ---------------------------------------------------------------- 3
    t1 = time.perf_counter()
    run(new_model(), writer=None, tmin=TMIN, tmax=TMAX)
    check(True, f"run() without writer returns on every rank ({time.perf_counter() - t1:.1f} s)")
    resp = {}
    for n in (1, nprocs):
        holder = {}

        def go_none():
            m_ = new_model()
            m_.run(writer=None, writer_mode="legacy", tmin=0.25, tmax=TMAX, showProgress=False, **FK)
            holder["m"] = m_
        on_ranks(n, go_none)
        if rank == 0:
            rr = holder["m"]._receivers
            resp[n] = [rr.get_station_by_id(i).get_response() for i in range(rr.nstations)]
    if rank == 0:
        ok = all(len(a) == len(b) and all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b))
                 for a, b in zip(resp[nprocs], resp[1]))
        check(ok, f"run() tmin=0.25, no writer: {nprocs} ranks == 1 rank (responses and time grid)")

    # ---------------------------------------------------------------- 4 + 5
    def write_run(model_, mode, tmax, tag):
        out = p(f"modes_{tag}.h5")
        run(model_, writer=HDF5StationListWriter(out), writer_mode=mode, tmin=TMIN, tmax=tmax)
        return read(out, ["Data"], FIELDS) if rank == 0 else None

    for tmax in (TMAX, 7.3):
        leg = write_run(new_model(), "legacy", tmax, f"legacy_{tmax}")
        pro = write_run(new_model(), "progressive", tmax, f"progressive_{tmax}")
        if rank == 0:
            check(same(leg, pro), f"legacy == progressive (shape and values), tmax={tmax}: "
                                  f"{[leg[k].shape for k in leg]} vs {[pro[k].shape for k in pro]}")
    model = new_model()
    runs = [write_run(model, mode, TMAX, f"reuse_{i}")
            for i, mode in enumerate(("legacy", "legacy", "progressive"))]
    if rank == 0:
        check(same(runs[1], runs[0]), "second legacy run on the same model == first")
        check(same(runs[2], runs[0]), "progressive run after legacy on the same model == first")

    # ---------------------------------------------------------------- 6
    def drm_model():
        # A fresh model per run, so the two closes are independent.
        src = FaultSource([PointSource([0, 0, 2.0], [0.0, 90.0, 0.0], stf=stf())], {})
        drm = DRMBox([6.0, 8.0, 0.0], [4, 4, 2], [0.005, 0.005, 0.005], metadata={"name": "contract"})
        return ShakerMaker(SCEC_LOH_1(), src, drm)

    drm_out = {}
    for tag, cls in (("fast", DRMHDF5StationListWriter), ("slow", SlowCloseDRMWriter)):
        out = p(f"drm_{tag}.h5drm")
        t1 = time.perf_counter()
        run(drm_model(), writer=cls(out), writer_mode="legacy", tmin=TMIN, tmax=TMAX)
        if rank == 0:
            log(f"run() with {tag} writer close: {time.perf_counter() - t1:.1f} s")
            drm_out[tag] = read(out, ["DRM_Data", "DRM_QA_Data"], FIELDS)
    if rank == 0:
        check(set(drm_out["slow"]) == set(drm_out["fast"]) and len(drm_out["fast"]) == 6,
              "slow-close .h5drm has every DRM dataset")
        for k, v in drm_out["slow"].items():
            ref = drm_out["fast"].get(k)
            check(ref is not None and np.array_equal(v, ref),
                  f"slow-close .h5drm {k} identical to the fast close")
            check(np.all(np.isfinite(v)), f".h5drm {k} has no NaN")

    comm.Barrier()
    if rank == 0:
        shutil.rmtree(WORK, ignore_errors=True)
        if failures:
            print(f"ENGINE_MPI_CONTRACT_FAIL ({len(failures)} checks failed)", flush=True)
        else:
            print("ENGINE_MPI_CONTRACT_PASS", flush=True)
    ok = comm.bcast(not failures if rank == 0 else None, root=0)
    if not ok:
        comm.Abort(1)


if __name__ == "__main__":
    main()
