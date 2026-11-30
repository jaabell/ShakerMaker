# 16 - run_inter: the frequency Stage 2 against the time Stage 2 on one database.
#
# The DRM box and the 2 x 2 patch of drm_coherence.py, 10 Hz band, the current accuracy rule (freq_cut = 2.5 x band,
# eps_v 1e-3, the defaults; dh_min 10 m). Stage 1 writes one database; Stage 2 runs twice on it: stage2='time' (4-tap Lagrange
# placement of every pair) and stage2='freq' (exact phase shift per pair). The two differ by the placement error
# of the time path: 8e-4 of the peak here, where the 50 Hz source pulse is sampled every 5 ms (about 1e-4 with
# smoother pulses); the times of both are printed.
#
#   python drm_freq.py              (or: mpirun -n 4 python drm_freq.py)

import os
import time

import numpy as np

from shakermaker import shakermaker as sm
from drm_coherence import FK, INTER, HERE, TMAX, Keep, box, crust, fault

OUT = os.path.join(HERE, "out", "freq")
RUN = dict(INTER, tmin=0.0, tmax=TMAX, showProgress=False, **FK)


def stage2(db, path):
    w = Keep()
    t = time.perf_counter()
    sm.ShakerMaker(crust(), fault(), box()).run_inter(stage=2, h5_database_name=db, stage2=path, backend="cpu",
                                                      writer=w, **RUN)
    return w.v, time.perf_counter() - t


if __name__ == "__main__":
    if sm.rank == 0:
        os.makedirs(OUT, exist_ok=True)
    db = os.path.join(OUT, "gf")
    t = time.perf_counter()
    sm.ShakerMaker(crust(), fault(), box()).run_inter(stage=1, h5_database_name=db, **RUN)
    t1 = time.perf_counter() - t
    (vt, tt), (vf, tf) = stage2(db, "time"), stage2(db, "freq")
    if sm.rank == 0:
        n = min(min(v.shape[1] for v in vt.values()), min(v.shape[1] for v in vf.values()))
        peak = max(np.abs(v[:, :n]).max() for v in vf.values())
        dif = max(np.abs(vt[i][:, :n] - vf[i][:, :n]).max() for i in vf) / peak
        print(f"{len(vf)} receivers | Stage 1 {t1:.1f} s | Stage 2 time path {tt:.1f} s, frequency path {tf:.1f} s")
        print(f"time path against frequency path: max |difference| / peak = {dif:.1e}")
        assert dif < 2e-3, dif
        print("PASS")
