# MPI and HPC — running ShakerMaker on a cluster safely

## What this is

ShakerMaker's OP pipeline (Stage 0/1/2, see `06_engine_run_modes.md`) and the legacy
`run()` path are both MPI-aware: they parallelize across `mpi4py` ranks with no code
changes needed beyond launching under `mpiexec`/`mpirun`. This file documents how MPI is
wired in, which stages actually parallelize what, the two real production hangs that have
hit this codebase on real clusters (one fixed, one still partially open), the environment
variables that matter on shared filesystems, and a real SLURM launch pattern.

Read this before submitting any multi-node job — a config mistake here doesn't crash
loudly, it **hangs** a job silently for hours until someone kills it.

## Source of truth

- `shakermaker/shakermaker.py:111-121` — MPI initialization (module-level `rank`,
  `nprocs`, `comm`, `use_mpi`).
- `shakermaker/shakermaker.py:83-109` — `_win_run` (Windows-only large-stack thread).
- `shakermaker/shakermaker.py:134-171` — `_dbg`, `_print_perf_stats` (the diagnostic
  instrumentation added after the Stage 2 hang investigation).
- `shakermaker/shakermaker.py:190-250` — `_wait_and_open_h5`, `_close_with_timeout`
  (cross-node filesystem hardening).
- `shakermaker/shakermaker.py:2455-2468` — `enable_mpi`, `mpi_is_master_process`,
  `mpi_rank`, `mpi_nprocs`.
- Commit `1093948` — "fix(engine): retry opening `_map.h5`/`_gf.h5` across a cross-node
  visibility lag" (this is `_wait_and_open_h5`).

## How MPI gets initialized

At import time (`shakermaker/shakermaker.py:111-121`):

```python
try:
    from mpi4py import MPI
    use_mpi = True
    comm   = MPI.COMM_WORLD
    rank   = comm.Get_rank()
    nprocs = comm.Get_size()
except (ImportError, RuntimeError):
    # RuntimeError covers mpi4py installed but no MPI runtime available
    use_mpi = False
    rank   = 0
    nprocs = 1
```

There is **no manual MPI setup required** — importing `shakermaker` and running the
script under `mpiexec -n N python script.py` is enough; every rank sees `rank`/`nprocs`
correctly. If `mpi4py` isn't installed (or no MPI runtime is available), ShakerMaker
degrades to a single serial process automatically (`use_mpi=False`, `rank=0`,
`nprocs=1`) — the same script runs fine with plain `python script.py`, just without
parallelism. `ShakerMaker.__init__` also stores `self._mpi_rank`/`self._mpi_nprocs` and
exposes them as `model.mpi_rank`/`model.mpi_nprocs`/`model.mpi_is_master_process()`.

## Which stages actually parallelize

| Call | MPI behavior |
|---|---|
| `run()` (legacy) | Pair-by-pair; parallelizes across (source, receiver) pairs. Full detail in `06_engine_run_modes.md`. |
| `gen_pairs()` (Stage 0) | **Rank 0 alone** builds the map (Numba): slots found through a hash table (linear in the number of pairs), geometry computed per block of stations (~4 bytes per pair), representative = the pair that opened the slot; the grouping is compiled with `nogil=True` so the node monitor keeps sampling. The other ranks wait at a `Barrier`. One node and one process are enough. |
| `compute_gf()` (Stage 1) | Dynamic master-worker: rank 0 hands the next slot to whichever worker finishes first (longest slots first), workers send zlib-compressed slots, and rank 0 also computes in its main thread while a receiver thread does MPI and the HDF5 writes (`write_direct_chunk`). Needs the `threadsafe` core wrappers and `MPI_THREAD_MULTIPLE`. `SM_GF_STATIC=1` restores the round-robin loop; `SM_GF_RANK0_COMPUTE=0` keeps rank 0 as a pure receiver; `SM_GF_COSTFILE` orders slots by a previous run's `<gf_file>.slotcost.npy`. Slots that share the source and receiver depths and lie within `hs` (the finite thickness of the split crust) are computed in one multi-distance core call, bit-identical to one call each; `SM_GF_BATCH=0` disables it, `SM_GF_BATCH_MB`/`SM_GF_BATCH_MAX` cap the distances per call. `SM_GF_F32=1` writes the compact database (float32, non-zero samples only, attribute `nt_full`). |
| `run_fast()` (Stage 2) | With fewer stations than ranks, every station's sources are split over all ranks; each rank sums its share on the station's output grid and an MPI `Reduce` adds the parts on rank 0, which writes the station. Otherwise (e.g. a DRM box) station `i` belongs to rank `i % nprocs`. `SM_S2_SPLIT=1`/`0` forces either mode. Split crust models are cached per exact depth pair. Reads both database layouts. `SM_S2_CONV=fast` convolves with each STF resampled once (per exact pair time step), the three components in one FFT, cropped to the kept samples (1e-7 of the default). `SM_S2_GROUP=1` (grouped Stage 2) convolves the slot components once per (source, slot, pair time step) and applies each receiver's mechanism-azimuth coefficients and shift (Numba kernel, `SM_S2_FUSED`), only on the kept samples; receivers go in chunks (`SM_S2_CHUNK` / `SM_S2_CHUNK_MB`), each rank owns slots balanced by pair count (`SM_S2_ORDER=slot`, or `source`) and one Reduce per chunk sums them. Float64 combination: differs from the per-pair path by its single-precision round-off (~1e-5). DRM box of 8179 receivers: 3.1 vs 27.5 node-hours. |

Launch any of them the same way: `mpiexec -n N python script.py` (or `mpirun` — see the
SLURM example below). No special flag is needed to "enable" MPI; it activates
automatically whenever `nprocs > 1`.

The FK kernel is also OpenMP-parallel. On 16-core / 32-thread nodes the measured best
layouts were 16 ranks x 2 threads per node up to 2 nodes and 8 x 4 from 4 nodes, with
`OMP_PLACES=threads OMP_PROC_BIND=close`. Measurements, launch lines and compiler flags:
`docs/web/guides/performance.md`.

## The `<root>_map.h5` / `<root>_gf.h5` split

The OP pipeline always writes **two separate HDF5 files** from one name you pass in:
`gen_pairs`/Stage 0 writes `<root>_map.h5` (lightweight — geometry + the
`pair_to_slot` index, loadable without touching any Green's Function data), and
`compute_gf`/Stage 1 appends `/tdata_dict` to `<root>_gf.h5` (the actual, much larger,
computed Green's Functions). You always pass the **root** (no `.h5` suffix, or the
methods strip it) to `run_nearest`/`gen_pairs`/`compute_gf`/`run_fast` — never the
suffixed filename directly. This split exists so Stage 2 (and any downstream tool) can
cheaply inspect/reuse the pairing map without opening the (potentially huge) GF file.

## Environment: `HDF5_USE_FILE_LOCKING=FALSE`

Set this **before** launching any OP-pipeline MPI job on a shared cluster filesystem
(NFS, Lustre, etc.):

```bash
export HDF5_USE_FILE_LOCKING=FALSE
```

With dozens to hundreds of MPI ranks opening the *same two* `.h5` files concurrently
(`<root>_map.h5`, `<root>_gf.h5`), HDF5's default file-locking behavior over a network
filesystem routinely causes spurious lock-acquisition failures that have nothing to do
with real data races (ShakerMaker's own read/write ordering — rank 0 writes, others read
after a `Barrier` — already prevents real concurrent-write corruption). The SLURM launcher below
sets this unconditionally before `mpirun`.

## Known hang #1 (fixed): Stage 2 (`run_fast`) hangs after computation finishes

Summary (fix: commit `ccbe2ad`, upstream PR #53):

- **Symptom**: the science finishes (`.h5` output is complete and valid), the log prints
  `"...done. Total time: ... s"`, but the SLURM job never releases its nodes — it hangs
  forever right before the "Performance statistics" block.
- **Root cause**: `_print_perf_stats()` calls `comm.Reduce(...)` unconditionally on every
  rank — a blocking MPI collective. If **any single rank** (out of possibly 100+) raises
  an unhandled exception anywhere before reaching that call — e.g. a transient I/O error
  opening the shared `.h5` files under heavy concurrent access — it used to die silently
  with no `comm.Abort()`, and every other rank would then wait at `comm.Reduce()` forever,
  since a hang (unlike a crash) leaves no trace and nothing to catch.
- **Fix**: `run_fast` now wraps every previously-unprotected block (file open/read
  preamble, the per-subfault loop body, the MPI send/recv blocks) in
  `try/except Exception: traceback.print_exc(); comm.Abort()`, so any real fault now kills
  the job cleanly and loudly within seconds instead of hanging silently. A final
  `comm.Barrier()` was also added to Stage 2, matching what Stage 1 already had.
- **Operational lesson** (not a code fix — a job-sizing one): with few stations Stage 2
  splits each station's sources over all ranks, but past one node it is limited by reading
  the GF database (one node with 16 ranks was the fastest on two finite-fault cases with
  3 stations and 4 096 or 32 768 subfaults). A Stage 2-only run does not need many nodes,
  and fewer ranks also means fewer that could hit a transient fault.

## Known hang #2 (partially open): a second, still-unexplained hang

`shakermaker/shakermaker.py:141-144` documents this directly, in the docstring of the
`_dbg()` diagnostic helper:

> "...this is for the *second*, still-unexplained hang that reproduces even with the
> `comm.Abort()` and `close()`-timeout fixes in place, so the culprit must be somewhere
> neither of those covers."

Two further hardening layers exist specifically to fight this:

- **`_close_with_timeout(f, timeout=30.0, label="")`** (`shakermaker.py:217-250`): HDF5
  file `close()` can itself block indefinitely under NFS close-to-open consistency — a
  rank stuck inside `close()` never reaches the `comm.Reduce()` calls, and being a blocked
  call rather than an exception, no `try/except` can catch it either. This helper runs
  `close()` in a daemon thread and gives up after `timeout` seconds, printing a
  `[WARNING]` and moving on rather than blocking the job forever. It deliberately leaks
  the stuck thread/handle rather than risk hanging the whole MPI collective that follows.
- **`SHAKERMAKER_PERF_STATS_DEBUG=1`** environment variable: turns on `_dbg()`, a
  per-rank, timestamped, `flush=True` print around every step of `_print_perf_stats`
  (before/after each `comm.Reduce` call). Set this on a job that reproduces the hang to
  get a per-rank timeline that pinpoints exactly which rank got stuck at which collective
  — the only way to diagnose a hang, since by definition it produces no exception.

**Practical takeaway**: the two fixes above reduce the blast radius (a stuck `close()`
now times out instead of hanging forever) but do not claim to fully close the root cause.
If Stage 2 (or any stage) hangs on your cluster after already having these fixes,
re-launch with `SHAKERMAKER_PERF_STATS_DEBUG=1` and capture the per-rank log before
escalating — that log is the only diagnostic signal this problem class produces.

## Cross-node filesystem visibility lag

`_wait_and_open_h5(path, mode, timeout=60.0, poll_interval=1.0)`
(`shakermaker.py:190-214`, from commit `1093948`): rank 0 creates and closes
`_map.h5`/`_gf.h5`, then a `comm.Barrier()` releases the other ranks — but the Barrier
only synchronises **MPI**, not the shared filesystem. On NFS (and similar) across compute
nodes, a rank on a *different node* than rank 0 can hit a transient `FileNotFoundError`
right after the barrier even though the file genuinely exists, simply because that node's
filesystem view hasn't caught up yet. `_wait_and_open_h5` polls for the file's existence
and retries the open (up to `timeout` seconds) instead of failing on the very first
attempt. This is used internally wherever a non-rank-0 process needs to open a file rank 0
just wrote — you don't call it directly from user code.

## Minimal working example — SLURM launcher

Adapted from a real, previously-run production script.
**The venv path and the `mpirun` binary path are specific to that one cluster — do not
copy them verbatim onto a different machine; only the structure is the reusable part.**

```bash
#!/bin/bash
#SBATCH --job-name=my_shakermaker_job
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=16
#SBATCH --mem=0
#SBATCH --output=log_my_shakermaker_job.log
pwd; hostname; date
SECONDS=0

source ~/path/to/your/venv/bin/activate

export HDF5_USE_FILE_LOCKING=FALSE
# Uncomment only if you need to diagnose a hang (see "Known hang #2" above):
# export SHAKERMAKER_PERF_STATS_DEBUG=1

mpirun python -s my_script.py

echo "Elapsed: $SECONDS seconds."
date
```

5 nodes × 16 tasks/node = 80 MPI ranks in the reference script — size this to your actual
station/subfault count (see the Stage 2 sizing note above; requesting more
ranks than you can actually use wastes allocation and adds failure surface for free).

## Resource plan of `run_inter`

`ShakerMaker.run_inter` calls `shakermaker/planner.py` first: `read_policy`
(the `resources=` dict, `shakermaker.toml`, `SM_DEVICE` / `SM_PROCS_PER_NODE` /
`SM_THREADS` / `SM_MEM_GB` / `SM_STAGE2`, defaults), `detect_resources`
(collective: processes per machine from the MPI shared-memory split, cores,
memory of the tightest machine from Slurm, cgroup, HTCondor or `/proc/meminfo`,
one 256 MB bandwidth copy per machine, GPU through CuPy only when allowed) and
`plan` (Stage 1 `calls_max` and threads, Stage 2 backend, scheme, precision and
receiver block, writer, ruptures per pass). Rank 0 plans and broadcasts, so
every rank uses the same block sizes. One `[plan] ...` line is printed; with
`dry_run=True` the estimate too, and nothing runs. Rules and the policy table:
`docs/web/guides/performance.md` section 9. With `SM_DEVICE=cpu` the planner
does not probe the GPU (no CuPy import there) and plans the CPU; a Slurm job
without `SLURM_JOB_GPUS` is planned without one.
`run_inter` runs what the plan decides: `stage2='freq'` when the receiver spectra
of one rupture per process fit in half its memory (else `time`), `backend='gpu'`
when a usable GPU was detected and allowed; an explicit `stage2=` / `backend=` /
`precision=` argument wins over everything, so `backend='gpu'` imports CuPy
whatever `SM_DEVICE` says (`13_run_inter.md`, "How Stage 2 is chosen").

## GPU nodes (`run_inter`, `stage2='freq', backend='gpu'`)

The frequency-domain Stage 2 of `run_inter` can sum on an NVIDIA GPU
(`13_run_inter.md`, "Running Stage 2 on a GPU"). On a cluster:

- Ask for the device in the job: `#SBATCH -p gpu --gres=gpu:1 -N 1` (one node;
  the ranks of the node share its GPU, `CUDA_VISIBLE_DEVICES` is set by Slurm).
  `nvidia-smi -L` inside the job shows what the job got.
- The venv must hold the CuPy wheel of the driver's CUDA major version plus the
  `nvidia-cuda-nvrtc`, `nvidia-cuda-runtime`, `nvidia-cufft` and
  `nvidia-nvjitlink` wheels (no toolkit needed; compute nodes without internet
  need the wheels downloaded on the login node and installed with
  `pip install --no-index --find-links <folder>`). Blackwell cards (RTX 5090 /
  5070, `sm_120`) need NVRTC >= 12.8; the CUDA 13 wheels satisfy it.
- Same launch as any MPI Stage 2: `srun --ntasks-per-node=N python script.py`;
  every rank owns its receivers and keeps their spectra on the device, finished
  receivers go to rank 0 as on the CPU, checkpoints in `<output>.ckpt/`. The plan
  picks `backend='gpu'` from `SLURM_JOB_GPUS` / `CUDA_VISIBLE_DEVICES` and CuPy
  (check the `[plan]` line); `backend='gpu'` forces it, and without a usable
  device the run then raises `RuntimeError` with the reason on every rank alike
  (every rank sets up its device first; no fallback).
- The ranks of one machine share its GPU: each keeps its receivers' spectra,
  one level buffer and its batches on the device, so the device memory must
  hold all of them (each rank checks its own share before computing). Map ranks
  to devices with the launcher (`CUDA_VISIBLE_DEVICES` per rank) on machines
  with several GPUs.

Slurm job for one GPU node (adjust the partition, `--gres` and the paths to the
cluster; the venv holds `cupy-cuda13x` and the `nvidia-*` CUDA 13 wheels):

```bash
#!/bin/bash
#SBATCH -J drm_gpu
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --time=04:00:00
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
source $HOME/venvs/shakermaker/bin/activate        # pip install cupy-cuda13x nvidia-cuda-nvrtc nvidia-cuda-runtime nvidia-cufft nvidia-nvjitlink
nvidia-smi -L
python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount(), 'cupy ok')"
srun python drm_stage2.py                          # run_inter(stage=2, ...): the [plan] line must say backend=gpu
```
- `SM_DEVICE=cpu` keeps the plan on the CPU without importing CuPy in the
  planner, for CPU-only partitions where the wheel is present (an explicit
  `backend='gpu'` still runs on the GPU).
- Measure with `SM_PERF_JSON=<dir>` (per-rank counters incl. `kernel`,
  `upload`, `device_mb`) and `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 10`
  in the background of the job.

## Known gotchas

- **Windows large-stack thread (`_win_run`)**: on Windows only, `run`, `compute_gf`,
  `run_fast`, and `run_nearest` automatically relaunch themselves inside a thread with a
  64 MB stack (`_WIN_STACK_SIZE`) before doing any real work, because the Fortran FK core
  needs more stack than Windows' default thread stack provides once `nfft` gets large.
  This is fully automatic — the guard checks
  `getattr(threading.current_thread(), '_sm_large_stack', False)` so it only relaunches
  once, not recursively. **Never bypass this manually** (e.g. by calling an internal
  method directly to "skip the overhead") — doing so risks a silent segfault with large
  `nfft`, not a clean error. This mechanism is a no-op on Linux/macOS (`_win_run` just
  calls the function directly if `sys.platform != 'win32'`).
- **Numba is required by `gen_pairs`** (Stage 0): `pip install numba`. Without it the
  call raises `ImportError`.
- **Plotting inside an MPI script is safe.** `ZENTPlot`, `StationPlot`, and `SourcePlot`
  (see `10_plotting.md`) all check MPI internally and only draw on rank 0 — you can call
  them unconditionally at the end of an MPI-launched script without wrapping them in an
  `if rank == 0:` guard yourself (though doing so anyway doesn't hurt).

## Combines with

- `06_engine_run_modes.md` — the stage semantics this file assumes (Stage 0/1/2, `run()`
  vs `run_nearest`).
- `08_drm_workflow.md` and `RECIPES.md` — real DRM/HPC campaigns combine `PointCloudDRMReceiver` + the OP pipeline +
  this MPI/SLURM pattern together.
- `07_writers_persistence.md` — `writer_mode='progressive'` (the default almost
  everywhere) keeps peak per-rank RAM O(1) during Stage 2, which matters more the more
  ranks/stations a job has.

## Windows

Launch MPI with `mpiexec -n N python script.py` (Intel MPI has no `mpirun`).
Commands sent to a Windows machine through ssh are split again on the Windows
side: a path with spaces needs **inner single quotes inside double quotes**
(`"'C:/path with spaces/ShakerMaker'"`); without them git exits 129 and Python
sees several arguments. The first `setup.py build_ext` of a clean tree can fail
once and succeed the second time (numpy CPU-dispatch cache). `tools/dev/accept.sh` runs from Git
Bash and uses `mpiexec` there by default (`SM_MPIRUN` overrides). `SM_PERF_JSON`
works on Windows without `maxrss_mb`; `SM_NODE_MONITOR` is ignored there (Linux
`/proc` only).

## Build toolchain (one stack on Linux, Windows and Esmeralda)

- **Pins:** `requirements-dev.txt` at the repository root: numpy 2.2.6, scipy 1.15.3,
  h5py 3.16.0, numba 0.67.0, mpi4py 4.1.2, meson 1.12.1, ninja 1.13.2, setuptools
  80.9.0. Python 3.10 on every machine (numpy 2.2.6 and scipy 1.15.3 are the last
  releases for it); 3.12 is tested too. The Windows `shakermaker.cfg` `PYTHON_DEPS`
  carries the same pins.
- **Build:** `python setup.py build_ext --inplace` (or `pip install -e .
  --no-build-isolation`) builds `shakermaker.core` and `shakermaker.ffsp.ffsp_core`
  with f2py's meson backend: gfortran on Linux, `ifx` + `cl.exe` on Windows
  (`FC` overrides). `numpy.distutils` is not used any more. Missing meson, ninja,
  compiler or numpy < 2 stops the build with one `setup.py: ...` line; a failed
  build keeps the previous `.so`/`.pyd`.
- **Import check:** `shakermaker.extension_check.load_extension` imports both
  extensions and raises `ImportError: shakermaker.core was built with numpy X, the
  running numpy is Y; rebuild it ...` when the numpy major versions differ (an f2py
  module's `__version__` is the numpy it was built with), or `... is not built`.
- **Environments:**
  - Linux PC: `tools/dev/linux_env.sh <worktree> <venv>` (fresh venv from the pins,
    in-place build; `PY=` picks the interpreter).
  - Esmeralda: on the login node, `tools/dev/esmeralda_env.sh <repo> <venv>` (pins,
    `mpi4py` compiled against the cluster MPI with `--no-binary mpi4py`, in-place
    build); in the job, `source <venv>/bin/activate` and
    `export LD_LIBRARY_PATH=/mnt/covadongaflash/software/stack/debian13/lib:$LD_LIBRARY_PATH`.
    Never run it on the production venv.
  - Windows: `shakermaker_windows_compilation_files/` scripts (steps 1 and 3), or
    `pip install -r requirements-dev.txt` and `python -m pip install .
    --no-build-isolation` in a CMD with VsDevCmd + setvars.
    ifx needs `/names:lowercase /assume:underscore` (in `setup.py`; without them the
    link misses `subgreen_`, `fftr_`), and the core header is `cmplx_local.h`, because
    a `Complex.h` shadows the system `complex.h` on case-insensitive Windows and breaks
    numpy's headers. `import shakermaker` adds `%ONEAPI_ROOT%\compiler\latest\bin` to
    the DLL search path (Python >= 3.8 ignores `PATH` for extension DLLs), but in a bare
    environment the import is still intermittent: known limit of 2.2.0, keep the oneAPI
    compiler `bin` on `PATH` or run `setvars.bat`. `mpiexec` from Git Bash needs
    `I_MPI_ROOT` (set by `setvars.bat`). An in-place build needs a `.pth` to the clone in
    the venv for scripts run outside it.
- **Tests** integrate with `scipy.integrate.trapezoid` (same on numpy 1.x and 2.x;
  `np.trapz` is deprecated in numpy 2 and `np.trapezoid` does not exist in 1.x).

## Linux development environment

To test MPI code on a Linux PC without touching an installed venv, build a
throw-away worktree + venv with `tools/dev/linux_env.sh <worktree> <venv>` and run
`tools/dev/accept.sh` (pytest, every `tests/*/mpi_*.py` under
`$SM_MPIRUN -n 4`, default `mpirun --oversubscribe`, and
`examples/run_all_smoke.py --pytest --mpi 4`).
Local `mpirun` needs `--oversubscribe` when ranks exceed physical cores. See
`docs/web/guides/development.md`.
