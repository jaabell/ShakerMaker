"""The run profiler: phase times, units and the record of every run.

Every engine stage already keeps timing counters around its blocks of work
(c['core'], c['conv'], c['write'], ...). At the end of a stage every rank hands
them to the process-wide Profiler, which reduces them over the ranks once (max,
min, mean and slowest rank; min and mean over the ranks that kept the counter)
and keeps the rank x counter table. At the end of
run() / run_inter() rank 0 prints the phase tree and appends one group per run
to an HDF5 record next to the output:

  <output>.smprof.h5
    /runs/<YYYYMMDD_HHMMSS>_<engine>   attrs: problem, accuracy, machine, wall time,
                                       peak RSS, planner estimate
      /phases/<stage>                  attrs: wall_s, share, unit, n_units, s_per_unit
      /phases/<stage>/<counter>        attrs: wall_max, wall_min, wall_mean, share, slowest_rank, ranks_kept
      /ranks/<stage>                   dataset [nprocs x ncounters]; attrs: columns
      /series/<name>                   (deep only) the write timeline and the per-level series

Control (opt-in):
  SM_PROFILE=off        default: nothing is reduced, printed or written
  SM_PROFILE=on         the tree is printed and the record written
  SM_PROFILE=deep       the series are kept too
  SM_PROFILE_FILE=path  where the record goes (default: next to the output)

No clock is added inside the kernels: the counters are the ones the stages keep
anyway, and the only communication is one gather per stage, where a barrier
already exists. The counters are gathered by name: a rank may keep counters the
others do not (the upsample of a decimated slot, the GPU kernel time), and a
counter a rank never touched reads 0 in its row and is left out of its min and
mean; one kept by a single rank is printed as "rank k only" rather than as an
imbalance. SM_PERF_JSON keeps working:
stage() also writes that record. The tree is printed only when the run shows
its progress (showProgress); the record is written either way.

Read a record (shakermaker/__main__.py):
  python -m shakermaker profile list out.smprof.h5
  python -m shakermaker profile show out.smprof.h5 [run_id]
  python -m shakermaker profile diff a.smprof.h5 b.smprof.h5 [run_a run_b]
"""

import os
import socket
import sys
import traceback
from datetime import datetime
from time import perf_counter

import numpy as np

_EXTENSIONS = (".h5drm", ".hdf5", ".h5")


def _mpi():
    from shakermaker import shakermaker as smod
    return smod


def _peak_rss_mb():
    """Peak resident memory of this process, MB (Linux, macOS and Windows)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = _Counters()
            pmc.cb = ctypes.sizeof(_Counters)
            get_info = ctypes.windll.psapi.GetProcessMemoryInfo
            get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
            get_info.restype = wintypes.BOOL
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if get_info(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / 2**20
            return float("nan")
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / 2**20 if sys.platform == "darwin" else rss / 1024.0     # bytes on macOS, KB elsewhere
    except Exception:
        return float("nan")


def _scalar(value):
    """One float out of a counter (a float, a 1-element array or a list)."""
    arr = np.asarray(value, dtype=float).ravel()
    return float(arr[0]) if arr.size else 0.0


def _table(rows):
    """The rank x counter table out of one {counter: seconds} dict per rank.

    The counter names are the union over the ranks, in order of first appearance,
    with 'wall' last; a counter a rank did not keep reads 0 in its row."""
    keys = []
    for row in rows:
        keys.extend(k for k in row if k != "wall" and k not in keys)
    keys.append("wall")
    table = np.array([[float(row.get(k, 0.0)) for k in keys] for row in rows], dtype=float)
    return keys[:-1], table


def _reduce(keys, table):
    """max, min, mean and slowest rank of every counter column of the rank x counter table.

    min and mean are over the ranks that kept the counter (a non-zero value): the
    coordinator's dispatch loop, recv and the station writes live on rank 0 only, and
    the workers' core time is not kept by rank 0; ranks_kept says how many did."""
    reduced = {}
    for j, k in enumerate(keys):
        col = table[:, j]
        kept = col[col > 0] if (col > 0).any() else col
        reduced[k] = dict(wall_max=float(col.max()), wall_min=float(kept.min()), wall_mean=float(kept.mean()),
                          slowest_rank=int(col.argmax()), ranks_kept=int((col > 0).sum()))
    return reduced


def _merge(old, new):
    """One stage out of two calls with the same name (the passes of a multi-pass Stage 2).

    Counters, wall time and units add up rank by rank; the extra scalars of the first
    pass are kept and 'passes' counts the calls."""
    rows = [{k: a.get(k, 0.0) + b.get(k, 0.0) for k in {**a, **b}}
            for a, b in zip(*([dict(zip(st["columns"], r)) for r in st["ranks"]] for st in (old, new)))]
    keys, table = _table(rows)
    units = {k: old["units"].get(k, 0) + new["units"].get(k, 0) for k in {**old["units"], **new["units"]}}
    return _stage(old["name"], keys, table, units, {**new["extra"], **old["extra"], "passes": old["extra"].get("passes", 1) + 1})


def _stage(name, keys, table, units, extra):
    """The entry of a stage in the record, from its rank x counter table ('wall' last)."""
    walls = table[:, -1]
    return dict(name=name, wall_s=float(walls.max()), wall_mean_s=float(walls.mean()),
                counters=_reduce(keys, table), columns=keys + ["wall"], ranks=table, units=units, extra=extra)


def _fmt_time(seconds):
    if seconds >= 1.0:
        return f"{seconds:.3g} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3g} ms"
    return f"{seconds * 1e6:.3g} us"


def _attr(value):
    """A value h5py stores as an attribute."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating, str)):
        return value
    return str(value)


def record_path(output=None):
    """Where the record goes: SM_PROFILE_FILE, else <output>.smprof.h5, else ./shakermaker.smprof.h5."""
    explicit = os.environ.get("SM_PROFILE_FILE", "")
    if explicit:
        return explicit
    if output:
        base = str(output)
        for ext in _EXTENSIONS:
            if base.lower().endswith(ext):
                base = base[:-len(ext)]
                break
        return base + ".smprof.h5"
    return "shakermaker.smprof.h5"


class Profiler:
    """One per process. begin() opens a run, stage() takes the counters of one stage
    (collective: every rank calls it), end() prints the tree and writes the record."""

    def __init__(self):
        self.mode = (os.environ.get("SM_PROFILE", "off").strip().lower() or "off")
        self._reset()

    def _reset(self):
        self.engine = None
        self.header = {}
        self.stages = []
        self.series = {}
        self.started = None
        self.show = True
        self._t0 = None

    @property
    def enabled(self):
        return self.mode != "off"

    @property
    def deep(self):
        return self.mode == "deep"

    # ------------------------------------------------------------------ run
    def begin(self, engine, show=True, **header):
        """Open a run; header holds the problem and the options (None values are dropped).
        show=False (the run's showProgress) writes the record without printing the tree."""
        self._reset()
        if not self.enabled:
            return
        self.engine = engine
        self.show = bool(show)
        self.header = {k: v for k, v in header.items() if v is not None}
        self.started = datetime.now()
        self._t0 = perf_counter()

    def stage(self, name, counters, wall, units=None, extra=None):
        """Collective. counters: {name: seconds} of this rank (floats or 1-element arrays);
        wall: this rank's wall time of the stage; units: {unit: count} for the cost per
        unit; extra: scalars stored with the stage (rank 0's values are kept). A stage called
        again in the same run (one call per pass of the ruptures) adds to its first entry."""
        from shakermaker import perf
        smod = _mpi()
        if self.enabled and self.deep and smod.rank == 0:
            for k, v in perf._PERF_EXTRA.items():          # the write timeline, kept by _perf_timeline
                key, v = f"{name}/{k}", np.asarray(v)
                self.series[key] = np.concatenate([self.series[key], v]) if key in self.series else v
        perf._perf_dump(name, {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in counters.items()}, wall, extra)
        if not self.enabled:
            return
        mine = {k: _scalar(v) for k, v in counters.items()}
        mine["wall"] = float(wall)
        if smod.use_mpi and smod.nprocs > 1:
            rows = smod.comm.gather(mine, root=0)
        else:
            rows = [mine]
        if smod.rank != 0:
            return
        keys, table = _table(rows)                       # nprocs x (ncounters + 1), by counter name
        new = _stage(name, keys, table, {k: int(v) for k, v in (units or {}).items() if v},
                     {k: v for k, v in (extra or {}).items() if v is not None})
        for i, st in enumerate(self.stages):
            if st["name"] == name:
                self.stages[i] = _merge(st, new)
                return
        self.stages.append(new)

    def add_series(self, name, values):
        """Rank 0, deep mode only: keep a per-level or per-receiver series with the run."""
        if self.enabled and self.deep and self.series is not None:
            self.series[name] = np.asarray(values)

    def end(self, output=None, plan=None, **extra):
        """Collective. Gathers the peak RSS, then rank 0 prints the tree and writes the record.
        output: the output file the record sits next to; plan: the planner's estimate dict
        (stage1_s, stage2_s); extra: more header values. Returns the record on rank 0."""
        if not self.enabled or self._t0 is None:
            return None
        smod = _mpi()
        rss = _peak_rss_mb()
        if smod.use_mpi and smod.nprocs > 1:
            all_rss = smod.comm.gather(rss, root=0)
        else:
            all_rss = [rss]
        if smod.rank != 0:
            return None
        total = perf_counter() - self._t0
        header = dict(self.header)
        header.update({k: v for k, v in extra.items() if v is not None})
        header.update(engine=self.engine, started=self.started.strftime("%Y-%m-%d %H:%M:%S"),
                      host=socket.gethostname(), nprocs=smod.nprocs,
                      omp_num_threads=os.environ.get("OMP_NUM_THREADS") or "",
                      slurm_job_id=os.environ.get("SLURM_JOB_ID") or "",
                      wall_s=total, peak_rss_mb_max=float(np.nanmax(all_rss)),
                      peak_rss_mb_mean=float(np.nanmean(all_rss)))
        try:
            from shakermaker.version import shakermaker_version
            header["shakermaker_version"] = shakermaker_version
        except Exception:
            pass
        if plan:
            header["plan_stage1_s"] = float(plan.get("stage1_s", 0.0))
            header["plan_stage2_s"] = float(plan.get("stage2_s", 0.0))
        record = dict(run=f"{self.started:%Y%m%d_%H%M%S}_{self.engine}", header=header,
                      stages=self.stages, series=dict(self.series), peak_rss_mb=list(map(float, all_rss)))
        path = record_path(output)
        try:
            record["path"] = write_record(record, path)
        except Exception:
            print(f"[profile] WARNING: the record could not be written to {path}", flush=True)
            traceback.print_exc()
        if self.show:
            print(format_record(record), flush=True)
        return record


PROFILER = Profiler()


# ----------------------------------------------------------------- record I/O
def write_record(record, path):
    """Append the record as /runs/<id> of the HDF5 file; returns 'path:/runs/<id>'."""
    import h5py
    with h5py.File(path, "a", locking=False) as f:
        runs = f.require_group("runs")
        run_id, n = record["run"], 1
        while run_id in runs:
            n += 1
            run_id = f"{record['run']}_{n}"
        try:
            _write_run(runs.create_group(run_id), record)
        except Exception:
            del runs[run_id]                       # no half-written run is left as the newest
            raise
    return f"{path}:/runs/{run_id}"


def _write_run(g, record):
    for k, v in record["header"].items():
        g.attrs[k] = _attr(v)
    g.create_dataset("peak_rss_mb", data=np.asarray(record["peak_rss_mb"], dtype=float))
    total = max(record["header"]["wall_s"], 1e-12)
    for st in record["stages"]:
        gs = g.create_group(f"phases/{st['name']}")
        gs.attrs["wall_s"] = st["wall_s"]
        gs.attrs["wall_mean_s"] = st["wall_mean_s"]
        gs.attrs["share"] = st["wall_s"] / total
        if st["units"]:
            gs.attrs["units"] = list(st["units"])
            gs.attrs["n_units"] = np.array(list(st["units"].values()), dtype=np.int64)
            gs.attrs["s_per_unit"] = np.array([st["wall_s"] / n for n in st["units"].values()])
        for k, v in st["extra"].items():
            gs.attrs[k] = _attr(v)
        for k, r in st["counters"].items():
            gc = gs.create_group(k)
            for kk, vv in r.items():
                gc.attrs[kk] = vv
            gc.attrs["share"] = r["wall_max"] / total
        gr = g.create_dataset(f"ranks/{st['name']}", data=np.asarray(st["ranks"], dtype=float))
        gr.attrs["columns"] = list(st["columns"])
    for k, v in record["series"].items():
        g.create_dataset(f"series/{k}", data=np.asarray(v))


def read_record(path, run=None):
    """The record of one run of the file (the last one by default), as end() builds it."""
    import h5py
    with h5py.File(path, "r", locking=False) as f:
        runs = sorted(f["runs"])
        if not runs:
            raise ValueError(f"{path}: no runs")
        run_id = run or runs[-1]
        g = f["runs"][run_id]
        header = {k: (v.item() if hasattr(v, "item") else v) for k, v in g.attrs.items()}
        stages = []
        for name in g["phases"] if "phases" in g else []:
            gs = g["phases"][name]
            counters = {k: {kk: (vv.item() if hasattr(vv, "item") else vv) for kk, vv in gs[k].attrs.items()
                            if kk != "share"} for k in gs}
            own = ("wall_s", "wall_mean_s", "share", "units", "n_units", "s_per_unit")
            units = {}
            if "units" in gs.attrs:
                units = {str(u): int(n) for u, n in zip(gs.attrs["units"], gs.attrs["n_units"])}
            table = g["ranks"][name]
            stages.append(dict(name=name, wall_s=float(gs.attrs["wall_s"]),
                               wall_mean_s=float(gs.attrs.get("wall_mean_s", gs.attrs["wall_s"])),
                               counters=counters, columns=[str(c) for c in table.attrs["columns"]],
                               ranks=table[()], units=units,
                               extra={k: (v.item() if hasattr(v, "item") else v) for k, v in gs.attrs.items()
                                      if k not in own}))
        series = {}
        if "series" in g:            # datasets under <stage>/<name>
            g["series"].visititems(lambda n, o: series.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
        rss = g["peak_rss_mb"][()].tolist() if "peak_rss_mb" in g else []
    return dict(run=run_id, header=header, stages=stages, series=series, peak_rss_mb=rss,
                path=f"{path}:/runs/{run_id}")


# ------------------------------------------------------------------ printing
_HEADER_KEYS = (("problem", ("nsources", "nreceivers", "n_depth_levels", "dt", "nfft", "dk", "tb", "tmin", "tmax")),
                ("options", ("stage", "scheme", "stage2", "backend", "precision", "store", "writer_mode")),
                ("accuracy", ("freq_cut", "f_err", "eps_v", "eps_s", "dh_min", "on_unresolved",
                              "unresolved_cells", "unresolved_max_error")))


def format_record(record):
    """The phase tree as text: one line per stage, one per counter, the totals and the plan."""
    h = record["header"]
    total = max(float(h["wall_s"]), 1e-12)
    out = [f"\nShakerMaker profile  {h.get('engine', '?')}  {h.get('started', '')}  {h.get('host', '')}  "
           f"{h.get('nprocs', 1)} rank(s)" + (f"  OMP {h['omp_num_threads']}" if h.get("omp_num_threads") else "")
           + (f"  job {h['slurm_job_id']}" if h.get("slurm_job_id") else "")]
    for label, keys in _HEADER_KEYS:
        items = [f"{k} {h[k]:.4g}" if isinstance(h.get(k), float) else f"{k} {h[k]}" for k in keys if k in h]
        if items:
            out.append(f"  {label:9s} " + "  ".join(items))
    out.append(f"  {'phase':22s} {'wall s':>10s}  {'share':>7s}  {'max/mean':>8s}  per unit")
    for st in record["stages"]:
        ratio = st["wall_s"] / max(st["wall_mean_s"], 1e-12)
        unit_txt = "  ".join(f"{_fmt_time(st['wall_s'] / n)} / {u} ({n})" for u, n in st["units"].items())
        out.append(f"  {st['name']:22s} {st['wall_s']:10.2f}  {100 * st['wall_s'] / total:6.1f} %  {ratio:8.2f}  {unit_txt}")
        for k, r in st["counters"].items():
            if r["wall_max"] <= 0:
                continue
            ratio = r["wall_max"] / max(r["wall_mean"], 1e-12)
            if r.get("ranks_kept") == 1 and h.get("nprocs", 1) > 1:
                slow = f"  rank {r['slowest_rank']} only"
            else:
                slow = f"  rank {r['slowest_rank']} slowest" if ratio > 1.5 else ""
            out.append(f"    {k:20s} {r['wall_max']:10.2f}  {100 * r['wall_max'] / total:6.1f} %  {ratio:8.2f}{slow}")
        for k, v in st["extra"].items():
            out.append(f"    {k:20s} {v:.4g}" if isinstance(v, (float, np.floating)) else f"    {k:20s} {v}")
    rss = [r for r in (record.get("peak_rss_mb") or []) if np.isfinite(r)]
    rss_txt = f"peak RSS {max(rss):.0f} MB/rank (max), {np.mean(rss):.0f} MB (mean)" if rss else "peak RSS n/a"
    out.append(f"  {'total':22s} {total:10.2f} s   {rss_txt}")
    if "plan_stage1_s" in h:
        parts = []
        for st in record["stages"]:
            key = "plan_stage1_s" if st["name"].startswith("stage1") else "plan_stage2_s" if st["name"].startswith("stage2") else None
            if key and h.get(key, 0) > 0:
                parts.append(f"{st['name']} estimate {h[key]:.3g} s, measured {st['wall_s']:.3g} s "
                             f"(x{st['wall_s'] / h[key]:.3g})")
        if parts:
            out.append("  planner   " + "  |  ".join(parts))
    if record.get("path"):
        out.append(f"  record    {record['path']}")
    return "\n".join(out)


def format_diff(a, b):
    """Stage by stage and counter by counter: seconds of a, of b and the change."""
    out = [f"profile diff  A = {a['path']}  B = {b['path']}",
           f"  {'phase':24s} {'A s':>10s} {'B s':>10s} {'change':>8s}"]

    def line(name, va, vb, indent):
        if va <= 0 and vb <= 0:
            return
        change = f"{100 * (vb - va) / va:+.1f} %" if va > 0 else "new"
        out.append(f"  {indent}{name:{24 - len(indent)}s} {va:10.2f} {vb:10.2f} {change:>8s}")

    sa_, sb_ = {s["name"]: s for s in a["stages"]}, {s["name"]: s for s in b["stages"]}
    for name in list(sa_) + [n for n in sb_ if n not in sa_]:
        s1, s2 = sa_.get(name, {}), sb_.get(name, {})
        line(name, s1.get("wall_s", 0.0), s2.get("wall_s", 0.0), "")
        c1, c2 = s1.get("counters", {}), s2.get("counters", {})
        for k in list(c1) + [k for k in c2 if k not in c1]:
            line(k, c1.get(k, {}).get("wall_max", 0.0), c2.get(k, {}).get("wall_max", 0.0), "  ")
    line("total", float(a["header"]["wall_s"]), float(b["header"]["wall_s"]), "")
    keys = ("eps_v", "freq_cut", "dh_min", "unresolved_cells", "nprocs", "backend", "stage2")
    changed = [f"{k}: {a['header'].get(k)} -> {b['header'].get(k)}" for k in keys
               if a["header"].get(k) != b["header"].get(k)]
    if changed:
        out.append("  settings that differ: " + "; ".join(changed))
    return "\n".join(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 2 and argv[0] == "show":
        print(format_record(read_record(argv[1], argv[2] if len(argv) > 2 else None)))
    elif len(argv) >= 3 and argv[0] == "diff":
        print(format_diff(read_record(argv[1], argv[3] if len(argv) > 3 else None),
                          read_record(argv[2], argv[4] if len(argv) > 4 else None)))
    elif len(argv) >= 2 and argv[0] == "list":
        import h5py
        with h5py.File(argv[1], "r", locking=False) as f:
            for run in sorted(f["runs"]):
                g = f["runs"][run]
                print(f"{run:40s} {g.attrs.get('wall_s', float('nan')):10.1f} s  {g.attrs.get('host', '')}")
    else:
        print("usage: python -m shakermaker profile list <file> | show <file> [run] | diff <a> <b> [run_a run_b]")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
