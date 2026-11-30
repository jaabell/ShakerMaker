# 16 - run_inter: receivers near a source, on_unresolved and the near-field setting.
#
# A point source at 500 m depth inside a small set of receivers (12, from 20 to 100 m from the source). Stage 1
# refines the distance grid until every cell meets eps_v, down to dh_min; next to a source the Green's functions change
# faster than any coarse grid follows. With the coarse setting (dh_min 40 m) cells keep a largest value error above
# 10 % and run_inter raises ValueError after Stage 1 (on_unresolved='raise', the default), with the counts. The
# near-field setting of run_inter.md ("Source inside the receiver domain": dh_min 1 m, eps_v 1e-4) runs with
# on_unresolved='warn' (a few cells still miss the strict eps_v by tenths of a percent) and is compared, in the
# 0-10 Hz band, with run() (one Green's function per pair, ~20 s each here: 3 receivers at 20, 60 and 100 m).
#
#   python drm_unresolved.py        (or: mpirun -n 4 python drm_unresolved.py)

import os
import time

import numpy as np

from shakermaker import shakermaker as sm
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.station import Station
from shakermaker.stationlist import StationList
from shakermaker.stf_extensions.gaussian import Gaussian
from drm_coherence import FK, HERE, Keep, crust

OUT = os.path.join(HERE, "out", "unresolved")
TMAX, BAND = 1.5, 10.0
SOURCE = np.array([0.0, 0.0, 0.5])


def model(only=None):
    src = FaultSource([PointSource(SOURCE, [30.0, 60.0, 90.0], tt=0.0,
                                   stf=Gaussian(t0=0.12, freq=50.0, M0=1.0, derivative=False))], {"name": "one"})
    rec = []
    for k, r in enumerate((0.020, 0.040, 0.060, 0.080, 0.100, 0.070)):
        for dz in (-0.010, 0.010):
            a = np.deg2rad(60.0 * k)
            rec.append(Station(SOURCE + [r * np.cos(a), r * np.sin(a), dz], metadata={"name": f"r{len(rec)}"}))
    if only is not None:
        rec = [rec[i] for i in only]
    return sm.ShakerMaker(crust(), src, StationList(rec, {"name": "near"}))


def band(x, n):
    """x up to BAND Hz (the f_err band), first n samples."""
    f = np.fft.rfftfreq(2 * n, FK["dt"])
    return np.fft.irfft(np.fft.rfft(x[..., :n], 2 * n, axis=-1) * (f <= BAND), 2 * n, axis=-1)[..., :n]


def inter(db, **kw):
    w = Keep()
    t = time.perf_counter()
    model().run_inter(stage="all", h5_database_name=db, scheme="tensor", f_err=BAND, writer=w, tmin=0.0, tmax=TMAX,
                      showProgress=False, **FK, **kw)
    return w.v, time.perf_counter() - t


if __name__ == "__main__":
    if sm.rank == 0:
        os.makedirs(OUT, exist_ok=True)
    try:
        inter(os.path.join(OUT, "coarse"), dh_min=0.040)
        raise SystemExit("the coarse setting should have raised")
    except ValueError as exc:
        if sm.rank == 0:
            print(f"coarse setting (dh_min 40 m), on_unresolved='raise': ValueError: {exc}")
    near, t_near = inter(os.path.join(OUT, "near"), dh_min=0.001, eps_v=1e-4, on_unresolved="warn")
    ref = [0, 4, 8]                                     # 20, 60 and 100 m from the source
    m = model(ref)
    m._crust.depth_tol = 1e-6                           # every receiver at its own depth, as in run_inter
    w = Keep()
    t = time.perf_counter()
    m.run(writer=w, tmin=0.0, tmax=TMAX, showProgress=False, **FK)
    t_ref = time.perf_counter() - t
    if sm.rank == 0:
        n = min(min(v.shape[1] for v in near.values()), min(v.shape[1] for v in w.v.values()))
        err = [np.abs(band(near[i] - w.v[k], n)).max() / np.abs(band(w.v[k], n)).max() for k, i in enumerate(ref)]
        print(f"near-field setting (dh_min 1 m, eps_v 1e-4), on_unresolved='warn': {t_near:.1f} s | run() on 3 "
              f"receivers {t_ref:.1f} s | 0-{BAND:g} Hz, max |difference| / peak at 20, 60, 100 m: "
              + ", ".join(f"{e:.1e}" for e in err))
        assert max(err) < 1e-3, err
        print("PASS")
