"""MPI contract of the GPU backend of stage2='freq': the same motion with any number of ranks.

    mpirun -n 2 python -m tests.engine.mpi_stage2_freq_gpu [database]

The database of test_stage2_freq (331 receivers, 16 sources, 12.5 Hz) is built by rank 0
unless one is given. First, with or without a device: the device setup failing on rank 1
alone (simulated) must stop every rank with the same RuntimeError naming rank 1, none of
them waiting in a collective. Without cupy or a CUDA device on every rank it then prints
MPI_STAGE2_FREQ_GPU_SKIP and exits 0, so it can sit in the acceptance loop of
tools/dev/accept.sh. With a device: the GPU backend runs with all ranks (the device shared)
and with rank 0 alone, and both must agree to complex64 round-off (1e-6 of the peak); rank 0
alone on the CPU must agree with the GPU too; two receivers on more ranks than receivers
(ranks without receivers) give the CPU result; then the GPU run is stopped on every rank
after its first checkpoint (taken from the device) and resumed with resume=True: same output
as the clean run.
"""

import os
import shutil
import sys
import tempfile

import shakermaker.shakermaker as sm
import shakermaker.stage2_freq as s2
from shakermaker.shakermaker import comm, rank
from shakermaker.station import Station
from shakermaker.stationlist import StationList
from tests.engine.run_inter_common import _Capture
from tests.engine.test_stage2_freq import RUN, _dif, _model, _traces

TOL = 1e-6


def _usable():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


class _Stop(Exception):
    pass


def _few(n):
    """The test model with its first n receivers only (same positions, so the database serves them)."""
    m = _model()
    stations = [m._receivers.get_station_by_id(i) for i in range(n)]
    m._receivers = StationList([Station(list(st.x), metadata=dict(st.metadata)) for st in stations], {"name": "few"})
    return m


def _run(db, stage=2, out="unused", model=None, **extra):
    w = _Capture(out)
    (model or _model()).run_inter(stage=stage, h5_database_name=db, writer=w, stage2='freq', **extra, **RUN)
    return _traces(w.data) if rank == 0 and stage == 2 else None


def _serial(db, **extra):
    """Rank 0 alone: no MPI calls inside run_inter."""
    saved = (sm.use_mpi, sm.nprocs)
    sm.use_mpi, sm.nprocs = False, 1
    try:
        return _run(db, **extra)
    finally:
        sm.use_mpi, sm.nprocs = saved


def _setup_failure_on_rank_1(db):
    """The device setup raises on rank 1 only: every rank must raise the same RuntimeError."""
    real = s2.gpu_device

    def fake(need_bytes):
        if rank == 1:
            raise RuntimeError("simulated: no device on this rank")
        return None, "simulated device"
    s2.gpu_device = fake
    try:
        # stage2_freq directly: through run_inter the planner would refuse backend='gpu' first on a machine
        # without a device, and the device setup is what this check is about
        m = _model()
        m._crust.depth_tol = 1e-6
        s2.stage2_freq(m, db, dt=RUN["dt"], nfft=RUN["nfft"], tb=RUN["tb"], tmin=RUN["tmin"], tmax=RUN["tmax"],
                       writer=_Capture("unused"), backend='gpu', showProgress=False)
        got = "no error"
    except RuntimeError as exc:
        got = "ok" if "rank 1: simulated" in str(exc) else f"another error: {exc}"
    finally:
        s2.gpu_device = real
    return comm.allgather(got)


def main():
    own = len(sys.argv) < 2
    if own:
        work = comm.bcast(tempfile.mkdtemp(prefix="mpi_stage2_freq_gpu_") if rank == 0 else None, root=0)
        db = os.path.join(work, "gf")
        if rank == 0:
            _serial(db, stage=1)                    # rank 0 alone builds the database
    else:
        db = sys.argv[1]
    comm.Barrier()
    ok = True
    if sm.nprocs > 1:
        every = _setup_failure_on_rank_1(db)
        good = all(g == "ok" for g in every)
        ok = ok and good
        if rank == 0:
            print(f"MPI_STAGE2_FREQ_GPU_{'PASS' if good else 'FAIL'} device setup failing on rank 1 stops every "
                  f"rank alike ({every})", flush=True)
    usable = all(comm.allgather(_usable()))
    if not usable:
        if rank == 0:
            print("MPI_STAGE2_FREQ_GPU_SKIP (no cupy or no CUDA device on every rank)", flush=True)
            if own:
                shutil.rmtree(work, ignore_errors=True)
        return 0 if comm.bcast(ok, root=0) else 1
    par = _run(db, backend='gpu')
    if rank == 0:
        one_gpu = _serial(db, backend='gpu')
        one_cpu = _serial(db, backend='cpu')          # explicit: the plan would pick the GPU
        for name, ref in (("one rank gpu", one_gpu), ("one rank cpu", one_cpu)):
            err = max(_dif(par, ref), _dif(par, ref, acc=True))
            ok = ok and err <= TOL
            print(f"MPI_STAGE2_FREQ_GPU_{'PASS' if err <= TOL else 'FAIL'} {sm.nprocs} ranks gpu vs {name} "
                  f"(rel {err:.2e})", flush=True)
    # more ranks than receivers: the ranks without receivers take part in every collective
    if sm.nprocs > 2:
        few_gpu = _run(db, model=_few(2), backend='gpu')
        if rank == 0:
            saved = (sm.use_mpi, sm.nprocs)
            sm.use_mpi, sm.nprocs = False, 1
            try:
                few_cpu = _run(db, model=_few(2))
            finally:
                sm.use_mpi, sm.nprocs = saved
            err = max(_dif(few_gpu, few_cpu), _dif(few_gpu, few_cpu, acc=True))
            ok = ok and err <= TOL
            print(f"MPI_STAGE2_FREQ_GPU_{'PASS' if err <= TOL else 'FAIL'} 2 receivers on {sm.nprocs} ranks gpu "
                  f"vs one rank cpu (rel {err:.2e})", flush=True)
    # checkpoint from the device after the first source depth level, then resume on the device
    out = db + "_gpu_resume"

    def stop(r, li):
        raise _Stop()
    saved = s2._after_level
    s2._after_level = stop
    try:
        try:
            _run(db, out=out, backend='gpu')
            stopped = False
        except _Stop:
            stopped = True
    finally:
        s2._after_level = saved
    comm.Barrier()
    n_files = len(os.listdir(out + ".ckpt")) if rank == 0 and os.path.isdir(out + ".ckpt") else 0
    resumed = _run(db, out=out, backend='gpu', resume=True)
    if rank == 0:
        err = max(_dif(resumed, par), _dif(resumed, par, acc=True))
        good = stopped and n_files == sm.nprocs and err <= TOL and not os.path.exists(out + ".ckpt")
        ok = ok and good
        print(f"MPI_STAGE2_FREQ_GPU_{'PASS' if good else 'FAIL'} checkpoint and resume on the device (stopped "
              f"{stopped}, checkpoints {n_files}, rel {err:.2e}, folder removed {not os.path.exists(out + '.ckpt')})",
              flush=True)
        if own:
            shutil.rmtree(work, ignore_errors=True)
    ok = comm.bcast(ok, root=0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
