"""Optional reporting to the Esmeralda cluster run database.

Schema "esmeralda-run/1" (see the `esmeralda-run-db` project's
docs/run-database-design.md and services/runlog/py/esmeralda_runlog.py).
``esmeralda_runlog`` is only active inside a Slurm job with
``ESMERALDA_RUNLOG_DIR`` and ``SLURM_JOB_ID`` set (its own ``install()``,
called by the job launcher, decides); everywhere else -- including when the
package is not installed at all -- every call below is a no-op. Only rank 0
ever reports (shakermaker.py guards every call site the same way: these
calls are cheap but still skipped on other ranks).
"""

try:
    import esmeralda_runlog
except ImportError:
    class _NoopRunlog:
        def update(self, *_args, **_kwargs):
            pass

        def add_analysis(self, *_args, **_kwargs):
            pass

    esmeralda_runlog = _NoopRunlog()
