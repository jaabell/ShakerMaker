# 16 - run_inter: the resource plan and its dry run, nothing computed.
#
# run_inter(..., dry_run=True) detects the machine (or the Slurm job), applies the policy (resources=, shakermaker.toml,
# SM_DEVICE / SM_STAGE2 / ...), prints one [plan] line (Stage 1 calls per level, the Stage 2 engine and backend,
# receivers per process, ruptures per pass) and a time estimate, and returns the plan. First on the box of
# drm_coherence.py, then on a production-size DRM problem (8 179 receivers, 32 768 sources, 1 792 depth levels,
# 25 Hz band) given as numbers to the planner: the printed estimate is all it does.
#
#   python drm_plan.py              (or: mpirun -n 4 python drm_plan.py)

import os

from shakermaker import planner
from shakermaker import shakermaker as sm
from drm_coherence import FK, INTER, HERE, TMAX, box, crust, fault

PRODUCTION = dict(n_receivers=8179, n_sources=32768, n_levels=1792, n_candidates=465, jtop=7168, ntout=28480,
                  nk_max=8000, nout=26200, nf=6230, n_ruptures=1, dt=0.0025, nfft=65536, band_hz=43.75)

if __name__ == "__main__":
    p = sm.ShakerMaker(crust(), fault(), box()).run_inter(
        stage="all", h5_database_name=os.path.join(HERE, "out", "plan", "gf"), tmin=0.0, tmax=TMAX, dry_run=True,
        **INTER, **FK)
    assert not os.path.exists(os.path.join(HERE, "out", "plan")), "a dry run writes nothing"
    resources = planner.detect_resources()                 # collective under MPI: every rank calls it
    if sm.rank == 0:
        print(f"box: Stage 2 {p['stage2']['scheme']} on {p['stage2']['backend']}, "
              f"{p['problem']['n_levels']} levels, calls_max {p['stage1']['calls_max']}")
        big = planner.plan(PRODUCTION, resources, planner.read_policy())
        print("production-size problem:")
        print(planner.plan_line(big))
        print(planner.estimate_line(big))
        print("PASS")
