"""MPI contract of stage2='freq': receiver ownership, decoupled writer, checkpoints.

    mpirun -n 4 python tests/engine/mpi_stage2_freq.py      (also with -n 5)

On the database of tests/engine/test_stage2_freq.py (a four-layer crust, a DRM box of 331 receivers at
5 m, 16 point sources at four depths, band 12.5 Hz; built once by all ranks):

1. all ranks against rank 0 alone: the same sums per receiver, so complex128 agrees
   to 1e-12 and complex64 to its round-off (1e-6);
2. every rank on its own machine (no shared node spectra) and rank 1 sleeping 2 s
   after every source depth level: the same output, every receiver of the other ranks
   written before the first receiver of rank 1, and a wall time below 1.5 times the
   clean run plus the sleeps of rank 1 (nobody else waits for it);
3. a run stopped on every rank after its first checkpoint and resumed with
   resume=True: the same output as the clean run, and the checkpoint folder removed;
4. resume refused with the same ValueError on every rank (none hangs in a collective) when one
   rank's checkpoint is a generation ahead, when one rank's checkpoint is missing, and when the
   checkpoints are of another run (one source mechanism changed);
5. three ruptures in one pass with all ranks against three separate passes of rank 0
   alone (1e-12 in complex128, 1e-6 in complex64), and the same stop and resume with
   the three ruptures;
6. one rank failing alone: rank 1 raising at the second source level, and the writer of
   rank 0 raising on its second receiver: every rank leaves stage2_freq with the same
   RuntimeError naming the failing rank (none waits in a collective or a receive);
7. SM_STAGE2=freq in the environment and no stage2 argument: the plan picks the
   frequency Stage 2 and the output equals the explicit stage2='freq' run.
"""

import os
import shutil
import tempfile
import time

import h5py
import numpy as np

import shakermaker.shakermaker as sm
import shakermaker.stage2_freq as s2
from shakermaker.shakermaker import comm, rank, nprocs
from tests.engine.run_inter_common import _Capture
from tests.engine.test_stage2_freq import RUN, RUPTURES, _fault, _model

SLEEP_S = 2.0


class _Ordered(_Capture):
    def initialize(self, station_list, num_samples, tmin=None, tmax=None, dt=None, writer_mode=None):
        self.data, self.order = {}, []

    def write_station(self, station, index):
        super().write_station(station, index)
        self.order.append(index)


class _Stop(Exception):
    pass


def _run(db, out, **kw):
    w = _Ordered(out)
    comm.Barrier()
    t = time.perf_counter()
    _model().run_inter(stage=2, h5_database_name=db, writer=w, stage2='freq', **dict(RUN, **kw))
    comm.Barrier()
    return (w if rank == 0 else None), time.perf_counter() - t


def _serial(db, out, **kw):
    saved = (sm.use_mpi, sm.nprocs)
    sm.use_mpi, sm.nprocs = False, 1
    try:
        return _run_alone(db, out, **kw)
    finally:
        sm.use_mpi, sm.nprocs = saved


def _run_alone(db, out, **kw):
    w = _Ordered(out)
    _model().run_inter(stage=2, h5_database_name=db, writer=w, stage2='freq', **dict(RUN, **kw))
    return w


def _rel(a, b):
    worst = peak = 0.0
    for i in b.data:
        assert np.array_equal(a.data[i][3], b.data[i][3])
        for k in range(3):
            worst = max(worst, np.abs(a.data[i][k] - b.data[i][k]).max())
            peak = max(peak, np.abs(b.data[i][k]).max())
    return worst / peak


def main():
    assert nprocs >= 2, "run with mpirun -n 2 or more"
    work = comm.bcast(tempfile.mkdtemp(prefix="mpi_stage2_freq_") if rank == 0 else None, root=0)
    db, out = os.path.join(work, "gf"), os.path.join(work, "out")
    _model().run_inter(stage=1, h5_database_name=db, **RUN)
    ok = True

    def check(name, good, detail):
        nonlocal ok
        ok = ok and good
        if rank == 0:
            print(f"MPI_STAGE2_FREQ_{'PASS' if good else 'FAIL'} {name} ({detail})", flush=True)

    # 1. all ranks against one
    clean = {}
    for precision, tol in (("complex128", 1e-12), ("complex64", 1e-6)):
        one = _serial(db, out, precision=precision) if rank == 0 else None
        clean[precision], t_clean = _run(db, out, precision=precision)
        if rank == 0:
            err = _rel(clean[precision], one)
        check(f"{nprocs} ranks vs 1 {precision}", comm.bcast(err <= tol if rank == 0 else None, root=0),
              f"rel {err:.2e}" if rank == 0 else "")

    # 2. one slow rank, every rank on its own machine
    m = _model()
    with h5py.File(db + "_map.h5", "r") as hm:
        zr_lev = hm["tensor"]["zr_lev"][:]
    r_lev = np.array([int(np.argmin(np.abs(zr_lev - m._receivers.get_station_by_id(i).x[2])))
                      for i in range(m._receivers.nstations)])
    nlevels = len({round(float(m._source.get_source_by_id(i).x[2]), 9) for i in range(m._source.nsources)})
    saved = (s2._machine_comm, s2._after_level)
    s2._machine_comm = lambda c: c.Split(c.Get_rank())
    s2._after_level = lambda r, li: time.sleep(SLEEP_S) if r == 1 else None
    try:
        slow, t_slow = _run(db, out)
    finally:
        s2._machine_comm, s2._after_level = saved
    if rank == 0:
        mine = set(s2.owned_receivers(r_lev, 1, nprocs).tolist())
        first_slow = min(k for k, i in enumerate(slow.order) if i in mine)
        others_first = all(i not in mine for i in slow.order[:first_slow]) and first_slow == len(slow.order) - len(mine)
        limit = 1.5 * (t_clean + nlevels * SLEEP_S)
        good = _rel(slow, clean["complex64"]) <= 1e-6 and others_first and t_slow < limit
        detail = (f"rel {_rel(slow, clean['complex64']):.2e}, other ranks first {others_first}, "
                  f"wall {t_slow:.1f} s < {limit:.1f} s (clean {t_clean:.2f} s)")
    check("slow rank", comm.bcast(good if rank == 0 else None, root=0), detail if rank == 0 else "")

    # 3. stop after the first checkpoint, then resume
    def stop(r, li):
        raise _Stop()
    s2._after_level = stop
    try:
        try:
            _model().run_inter(stage=2, h5_database_name=db, writer=_Ordered(out), stage2='freq', **RUN)
            stopped = False
        except _Stop:
            stopped = True
    finally:
        s2._after_level = saved[1]
    comm.Barrier()
    files = sorted(os.listdir(out + ".ckpt")) if rank == 0 else None
    resumed, _ = _run(db, out, resume=True)
    if rank == 0:
        err = _rel(resumed, clean["complex64"])
        good = stopped and files == [f"rank{r:04d}.npz" for r in range(nprocs)] and err == 0.0 \
            and not os.path.exists(out + ".ckpt")
        detail = f"stopped {stopped}, checkpoints {len(files)}, rel {err:.2e}, folder removed {not os.path.exists(out + '.ckpt')}"
    check("checkpoint and resume", comm.bcast(good if rank == 0 else None, root=0), detail if rank == 0 else "")

    # 4. resume refused on every rank alike
    def interrupted():
        s2._after_level = stop
        try:
            try:
                _model().run_inter(stage=2, h5_database_name=db, writer=_Ordered(out), stage2='freq', **RUN)
            except _Stop:
                pass
        finally:
            s2._after_level = saved[1]
        comm.Barrier()

    def refused(match, model=None):
        try:
            (model or _model()).run_inter(stage=2, h5_database_name=db, writer=_Ordered(out), stage2='freq',
                                          resume=True, **RUN)
            got = "no error"
        except ValueError as e:
            got = "ok" if match in str(e) else f"another error: {e}"
        every = comm.allgather(got)
        return all(g == "ok" for g in every), every

    mine = os.path.join(out + ".ckpt", "rank0001.npz")
    interrupted()
    if rank == 1:
        z = dict(np.load(mine))
        z["next_level"] = z["next_level"] + 1                  # a later generation on rank 1 only
        np.savez(mine, **z)
    comm.Barrier()
    good, every = refused("different generations")
    check("resume refused: one rank a generation ahead", good, str(every))
    interrupted()
    if rank == 1:
        os.remove(mine)
    comm.Barrier()
    good, every = refused("different generations")
    check("resume refused: one checkpoint missing", good, str(every))
    interrupted()
    other = _model()
    other._source.get_source_by_id(5).angles[0] += 1.0
    good, every = refused("another run", other)
    check("resume refused: another run", good, str(every))
    if rank == 0:
        shutil.rmtree(out + ".ckpt", ignore_errors=True)

    # 6. one rank failing alone
    m = _model()
    depths = sorted({round(float(m._source.get_source_by_id(i).x[2]), 9) for i in range(m._source.nsources)})
    real = s2.subtrav_t0

    def failing(crust_for, z_src, z_rec, x, tbdt, cache):
        if rank == 1 and abs(float(z_src) - depths[1]) < 1e-9:
            raise RuntimeError("simulated failure on this rank")
        return real(crust_for, z_src, z_rec, x, tbdt, cache)

    class _FailingWriter(_Ordered):
        def write_station(self, station, index):
            if len(self.order) == 1:
                raise OSError("simulated writer failure")
            super().write_station(station, index)

    def everyone_raises(match, writer):
        try:
            _model().run_inter(stage=2, h5_database_name=db, writer=writer, stage2='freq',
                               **RUN)
            got = "no error"
        except RuntimeError as e:
            got = "ok" if match in str(e) else f"another error: {e}"
        every = comm.allgather(got)
        return all(g == "ok" for g in every), every

    s2.subtrav_t0 = failing
    try:
        good, every = everyone_raises("rank 1: RuntimeError: simulated failure", _Ordered(out))
    finally:
        s2.subtrav_t0 = real
    check("rank 1 failing at level 1 stops every rank", good, str(every))
    good, every = everyone_raises("rank 0: OSError: simulated writer failure", _FailingWriter(out))
    check("writer of rank 0 failing stops every rank", good, str(every))
    if rank == 0:
        shutil.rmtree(out + ".ckpt", ignore_errors=True)

    # 5. three ruptures in one pass
    def one_pass(**kw):
        ws = [_Ordered(f"{out}_rup{k}") for k in range(len(RUPTURES))]
        comm.Barrier()
        _model().run_inter(stage=2, h5_database_name=db, stage2='freq',
                           ruptures=[(_fault(*r), w) for r, w in zip(RUPTURES, ws)], **dict(RUN, **kw))
        comm.Barrier()
        return ws if rank == 0 else None

    for precision, tol in (("complex128", 1e-12), ("complex64", 1e-6)):
        sep = None
        if rank == 0:
            saved_mpi = (sm.use_mpi, sm.nprocs)
            sm.use_mpi, sm.nprocs = False, 1
            try:
                sep = []
                for r in RUPTURES:
                    w = _Ordered(out)
                    _model(_fault(*r)).run_inter(stage=2, h5_database_name=db, writer=w, stage2='freq',
                                                 **dict(RUN, precision=precision))
                    sep.append(w)
            finally:
                sm.use_mpi, sm.nprocs = saved_mpi
        ws = one_pass(precision=precision)
        if rank == 0:
            err = max(_rel(a, b) for a, b in zip(ws, sep))
        check(f"3 ruptures in one pass, {nprocs} ranks vs separate passes {precision}",
              comm.bcast(err <= tol if rank == 0 else None, root=0), f"rel {err:.2e}" if rank == 0 else "")
        if precision == "complex64":
            clean3 = ws

    s2._after_level = stop
    try:
        try:
            one_pass()
            stopped = False
        except _Stop:
            stopped = True
    finally:
        s2._after_level = saved[1]
    comm.Barrier()
    resumed = one_pass(resume=True)
    if rank == 0:
        err = max(_rel(a, b) for a, b in zip(resumed, clean3))
        gone = not os.path.exists(f"{out}_rup0.ckpt")
        good = stopped and err == 0.0 and gone
        detail = f"stopped {stopped}, rel {err:.2e}, folder removed {gone}"
    check("3 ruptures: checkpoint and resume", comm.bcast(good if rank == 0 else None, root=0),
          detail if rank == 0 else "")

    # 7. the plan obeys SM_STAGE2
    os.environ["SM_STAGE2"] = "freq"
    try:
        w = _Ordered(out)
        comm.Barrier()
        _model().run_inter(stage=2, h5_database_name=db, writer=w, **RUN)
        comm.Barrier()
    finally:
        del os.environ["SM_STAGE2"]
    if rank == 0:
        err = _rel(w, clean["complex64"])
    check("SM_STAGE2=freq equals stage2='freq'", comm.bcast(err == 0.0 if rank == 0 else None, root=0),
          f"rel {err:.2e}" if rank == 0 else "")

    if rank == 0:
        shutil.rmtree(work, ignore_errors=True)
    if not comm.bcast(ok, root=0):
        comm.Abort(1)


if __name__ == "__main__":
    main()
