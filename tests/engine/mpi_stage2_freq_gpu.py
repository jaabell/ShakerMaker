"""MPI contract of the GPU backend of stage2='freq': the same motion with any number of ranks.

    mpirun -n 2 python -m tests.engine.mpi_stage2_freq_gpu [database]

Without cupy or a CUDA device it prints MPI_STAGE2_FREQ_GPU_SKIP and exits 0, so it can
sit in the acceptance loop of tools/dev/accept.sh. With a device: the X5 database of
test_stage2_freq is built by rank 0 (unless a database is given), then the GPU backend
runs with all ranks (sources split, the device shared) and with rank 0 alone, and both
must agree to complex64 round-off (1e-6 of the peak); rank 0 alone on the CPU must agree
with the GPU too.
"""

import os
import shutil
import sys
import tempfile

import shakermaker.shakermaker as sm
from shakermaker.shakermaker import comm, rank
from tests.engine.run_inter_common import _Capture
from tests.engine.test_stage2_freq import RUN, _dif, _model, _traces

TOL = 1e-6


def _usable():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _run(db, stage=2, **extra):
    w = _Capture("unused")
    _model().run_inter(stage=stage, h5_database_name=db, writer=w, stage2='freq', **extra, **RUN)
    return _traces(w.data) if rank == 0 and stage == 2 else None


def _serial(db, **extra):
    """Rank 0 alone: no MPI calls inside run_inter."""
    saved = (sm.use_mpi, sm.nprocs)
    sm.use_mpi, sm.nprocs = False, 1
    try:
        return _run(db, **extra)
    finally:
        sm.use_mpi, sm.nprocs = saved


def main():
    usable = comm.bcast(_usable() if rank == 0 else None, root=0)
    if not usable:
        if rank == 0:
            print("MPI_STAGE2_FREQ_GPU_SKIP (no cupy or no CUDA device)", flush=True)
        return 0
    own = len(sys.argv) < 2
    if own:
        work = comm.bcast(tempfile.mkdtemp(prefix="mpi_stage2_freq_gpu_") if rank == 0 else None, root=0)
        db = os.path.join(work, "gf")
        if rank == 0:
            _serial(db, stage=1)                    # rank 0 alone builds the database
    else:
        db = sys.argv[1]
    comm.Barrier()
    par = _run(db, backend='gpu')
    ok = True
    if rank == 0:
        one_gpu = _serial(db, backend='gpu')
        one_cpu = _serial(db)
        for name, ref in (("one rank gpu", one_gpu), ("one rank cpu", one_cpu)):
            err = max(_dif(par, ref), _dif(par, ref, acc=True))
            ok = ok and err <= TOL
            print(f"MPI_STAGE2_FREQ_GPU_{'PASS' if err <= TOL else 'FAIL'} {sm.nprocs} ranks gpu vs {name} "
                  f"(rel {err:.2e})", flush=True)
        if own:
            shutil.rmtree(work, ignore_errors=True)
    ok = comm.bcast(ok, root=0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
