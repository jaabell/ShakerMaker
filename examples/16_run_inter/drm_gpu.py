# 16 - run_inter: the frequency Stage 2 on the GPU (CuPy), against the same Stage 2 on the CPU.
#
# backend='gpu' runs the accumulation of the frequency Stage 2 and its inverse FFTs on the device; every rank must see
# a usable GPU (CuPy and a CUDA device; under MPI one process per GPU is the usual layout). Without one this example
# prints SKIP and exits 0. Otherwise one database, Stage 2 on the CPU and on the GPU, the difference (complex64 on the
# device: ~1e-7 of the peak) and the two times.
#
#   python drm_gpu.py               (or: mpirun -n 4 python drm_gpu.py)

import os
import time

import numpy as np

from shakermaker import planner
from shakermaker import shakermaker as sm
from drm_coherence import FK, HERE, INTER, TMAX, Keep, box, crust, fault

OUT = os.path.join(HERE, "out", "gpu")
RUN = dict(INTER, tmin=0.0, tmax=TMAX, showProgress=False, stage2="freq", **FK)


def stage2(db, backend):
    w = Keep()
    t = time.perf_counter()
    sm.ShakerMaker(crust(), fault(), box()).run_inter(stage=2, h5_database_name=db, backend=backend, writer=w, **RUN)
    return w.v, time.perf_counter() - t


if __name__ == "__main__":
    gpu, why = planner.detect_gpu("auto", planner.detect_scheduler())
    usable = sm.comm.allgather(gpu is not None) if sm.use_mpi else [gpu is not None]
    if not all(usable):
        if sm.rank == 0:
            print(f"SKIP: no usable GPU on every rank ({why})")
        raise SystemExit(0)
    if sm.rank == 0:
        os.makedirs(OUT, exist_ok=True)
        print(f"device: {gpu['name']}, {gpu['mem_bytes'] / 2**30:.1f} GB")
    db = os.path.join(OUT, "gf")
    sm.ShakerMaker(crust(), fault(), box()).run_inter(stage=1, h5_database_name=db, **RUN)
    (vc, tc), (vg, tg) = stage2(db, "cpu"), stage2(db, "gpu")
    if sm.rank == 0:
        n = min(v.shape[1] for v in vc.values())
        peak = max(np.abs(v[:, :n]).max() for v in vc.values())
        dif = max(np.abs(vg[i][:, :n] - vc[i][:, :n]).max() for i in vc) / peak
        print(f"Stage 2 cpu {tc:.1f} s, gpu {tg:.1f} s | gpu against cpu: max |difference| / peak = {dif:.1e}")
        assert dif < 1e-5, dif
        print("PASS")
