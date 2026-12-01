"""MPI contract of run_inter scheme="tensor": the same motion with any number of processes.

    mpirun -n 4 python -m tests.engine.mpi_run_inter_tensor

Rank 0 first runs the whole pipeline alone (static Stage 1, one call per grid
node); then all ranks run it together (dynamic Stage 1, every node of a pair of
depths in batched calls with the common wavenumber step; Stage 2 split by
sources and summed with one Reduce). Both must agree to the float32 round-off of
the database. Then stage2='freq' runs on the parallel database with all ranks and
with rank 0 alone: the same arithmetic in another order, so complex128 agrees to
1e-12 and complex64 to its round-off.
"""

import os
import shutil
import tempfile

import numpy as np

import shakermaker.shakermaker as sm
from shakermaker.shakermaker import comm, rank, nprocs
from tests.engine.run_inter_common import _Capture, _model, _rel
from tests.engine.test_run_inter_tensor import FK


# second case: freq_cut with the decimated database
CASES = {"full": dict(store='zstd', **FK),
         "decimated": dict(store='zfp20', freq_cut=8.0, f_err=6.4, **dict(FK, nfft=4096))}


def _run(db, kw, stage='all', **extra):
    w = _Capture("unused")
    _model().run_inter(stage=stage, h5_database_name=db, scheme='tensor', eps_v=1e-2, eps_s=5e-2,
                       writer=w, showProgress=False, tmin=0.0, tmax=2.0, **kw, **dict(dict(stage2='time'), **extra))
    return w.data if rank == 0 else None


def _serial(db, kw, **extra):
    """Rank 0 alone: static route, no MPI calls."""
    saved = (sm.use_mpi, sm.nprocs)
    sm.use_mpi, sm.nprocs = False, 1
    try:
        return _run(db, kw, **extra)
    finally:
        sm.use_mpi, sm.nprocs = saved


def main():
    assert nprocs >= 2, "run with mpirun -n 2 or more"
    work = comm.bcast(tempfile.mkdtemp(prefix="mpi_run_inter_tensor_") if rank == 0 else None, root=0)
    ok = True
    for name, kw in CASES.items():
        serial = _serial(os.path.join(work, "serial_" + name), kw) if rank == 0 else None
        comm.Barrier()
        par = _run(os.path.join(work, "mpi_" + name), kw)
        if rank == 0:
            err = _rel(par, serial)
            ok = ok and err < 1e-5
            print(f"MPI_RUN_INTER_TENSOR_{'PASS' if err < 1e-5 else 'FAIL'} {name} (rel {err:.2e})", flush=True)
        # stage2='freq' on the same database: same arithmetic, sources summed in another order
        for precision, tol in (("complex128", 1e-12), ("complex64", 1e-6)):
            db = os.path.join(work, "mpi_" + name)
            extra = dict(stage=2, stage2='freq', precision=precision)
            serial = _serial(db, kw, **extra) if rank == 0 else None
            comm.Barrier()
            par = _run(db, kw, **extra)
            if rank == 0:
                err = _rel(par, serial)
                ok = ok and err <= tol
                print(f"MPI_RUN_INTER_TENSOR_{'PASS' if err <= tol else 'FAIL'} {name} freq {precision} "
                      f"(rel {err:.2e})", flush=True)
    if rank == 0:
        shutil.rmtree(work, ignore_errors=True)
    ok = comm.bcast(ok, root=0)
    if not ok:
        comm.Abort(1)


if __name__ == "__main__":
    main()
