# 16 - run_inter: a frequency Stage 2 interrupted and resumed from its checkpoint.
#
# The frequency Stage 2 saves the spectra it has accumulated every 5 % of the sources (plan: stage2.checkpoint_fraction)
# in <output>.ckpt/, one file per rank. Here the first pass is stopped after its first source depth level (as a killed
# job would stop; the interruption is simulated with the per-level hook of stage2_freq), then the same call with
# resume=True continues from the checkpoint. The checkpoint carries a fingerprint of the run (sources, receivers,
# crust, database, options): a different run refuses it. The resumed output equals an uninterrupted run.
#
#   python drm_resume.py            (or: mpirun -n 4 python drm_resume.py)

import os

import numpy as np

from shakermaker import shakermaker as sm
from shakermaker import stage2_freq as s2
from drm_coherence import FK, HERE, INTER, TMAX, Keep, box, crust, fault

OUT = os.path.join(HERE, "out", "resume")
RUN = dict(INTER, tmin=0.0, tmax=TMAX, showProgress=False, stage2="freq", backend="cpu", **FK)


class Interrupted(Exception):
    pass


def stage2(db, name, **kw):
    w = Keep(os.path.join(OUT, name))                   # the checkpoint folder is <name>.ckpt
    sm.ShakerMaker(crust(), fault(), box()).run_inter(stage=2, h5_database_name=db, writer=w, **RUN, **kw)
    return w.v


if __name__ == "__main__":
    if sm.rank == 0:
        os.makedirs(OUT, exist_ok=True)
    db = os.path.join(OUT, "gf")
    sm.ShakerMaker(crust(), fault(), box()).run_inter(stage=1, h5_database_name=db, **RUN)
    clean = stage2(db, "clean")

    def stop(rank, level):                              # every rank stops after its first source depth level
        raise Interrupted(f"stopped after source depth level {level}")

    s2._after_level = stop
    try:
        stage2(db, "run")
    except Interrupted as exc:
        if sm.rank == 0:
            print(f"first pass: {exc}")
    s2._after_level = lambda rank, level: None
    ckpt = os.path.join(OUT, "run.ckpt")
    if sm.rank == 0:
        print(f"checkpoint left in {os.path.relpath(ckpt, HERE)}: {sorted(os.listdir(ckpt))}")
    resumed = stage2(db, "run", resume=True)            # prints the source it continues from
    if sm.rank == 0:
        n = min(v.shape[1] for v in clean.values())
        peak = max(np.abs(v[:, :n]).max() for v in clean.values())
        dif = max(np.abs(resumed[i][:, :n] - clean[i][:, :n]).max() for i in clean) / peak
        print(f"resumed against uninterrupted: max |difference| / peak = {dif:.1e}; "
              f"checkpoint removed after the run: {not os.path.exists(ckpt)}")
        assert dif < 1e-6 and not os.path.exists(ckpt), dif
        print("PASS")
