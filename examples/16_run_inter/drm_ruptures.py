# 16 - run_inter: several ruptures on one database in one frequency Stage 2 pass.
#
# Three ruptures with the point sources of drm_coherence.py at the same positions, each with its own mechanism, rupture
# times and source time function. Stage 1 runs once; Stage 2 sums the three in one pass (ruptures=[(source, writer),
# ...], one writer and one output file each) and, for comparison, in three separate runs. The one-pass result equals
# the separate runs to 1e-12 of the peak (complex128); the time per rupture is printed.
#
#   python drm_ruptures.py          (or: mpirun -n 4 python drm_ruptures.py)

import os
import time

import numpy as np

from shakermaker import shakermaker as sm
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.stf_extensions.gaussian import Gaussian
from drm_coherence import FK, INTER, HERE, TMAX, Keep, box, crust, fault

OUT = os.path.join(HERE, "out", "ruptures")
RUN = dict(INTER, tmin=0.0, tmax=TMAX, showProgress=False, **FK)


def rupture(k):
    """The patch of drm_coherence.py with rake, rupture speed and corner frequency of rupture k."""
    base = fault()
    srcs = []
    for i in range(base.nsources):
        ps = base.get_source_by_id(i)
        srcs.append(PointSource(np.array(ps.x), [358.0, 40.0, 90.0 + 20.0 * k], tt=ps.tt * (1.0 + 0.3 * k),
                                stf=Gaussian(t0=0.12, freq=40.0 + 5.0 * k, M0=1.0 / 4, derivative=False)))
    return FaultSource(srcs, {"name": f"rupture{k}"})


def peak_difference(a, b):
    n = min(min(v.shape[1] for v in a.values()), min(v.shape[1] for v in b.values()))
    peak = max(np.abs(v[:, :n]).max() for v in b.values())
    return max(np.abs(a[i][:, :n] - b[i][:, :n]).max() for i in b) / peak


if __name__ == "__main__":
    if sm.rank == 0:
        os.makedirs(OUT, exist_ok=True)
    db = os.path.join(OUT, "gf")
    sm.ShakerMaker(crust(), fault(), box()).run_inter(stage=1, h5_database_name=db, **RUN)
    writers = [Keep(os.path.join(OUT, f"rupture{k}")) for k in range(3)]     # distinct writers and names
    t = time.perf_counter()
    sm.ShakerMaker(crust(), fault(), box()).run_inter(stage=2, h5_database_name=db, stage2="freq", backend="cpu",
                                                      precision="complex128",
                                                      ruptures=[(rupture(k), w) for k, w in enumerate(writers)], **RUN)
    t_one = time.perf_counter() - t
    separate, t_sep = [], 0.0
    for k in range(3):
        w = Keep()
        t = time.perf_counter()
        sm.ShakerMaker(crust(), rupture(k), box()).run_inter(stage=2, h5_database_name=db, stage2="freq",
                                                             backend="cpu", precision="complex128", writer=w, **RUN)
        t_sep += time.perf_counter() - t
        separate.append(w.v)
    if sm.rank == 0:
        dif = max(peak_difference(w.v, s) for w, s in zip(writers, separate))
        spread = peak_difference(separate[1], separate[0])
        print(f"one pass of 3 ruptures {t_one:.1f} s ({t_one / 3:.2f} s per rupture) | "
              f"3 separate passes {t_sep:.1f} s ({t_sep / 3:.2f} s per rupture)")
        print(f"one pass against separate passes: max |difference| / peak = {dif:.1e} "
              f"(the ruptures differ by {spread:.2f} of the peak)")
        assert dif < 1e-12 and spread > 0.1, (dif, spread)
        print("PASS")
