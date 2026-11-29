# MPI and HPC — running ShakerMaker on a cluster safely

## What this is

ShakerMaker's two engines, `run()` and `run_inter()` (Stage 0+1/2, see
`06_engine_run_modes.md`), are both MPI-aware: they parallelize across `mpi4py` ranks with
no code changes needed beyond launching under `mpiexec`/`mpirun`. This file documents how
MPI is wired in, which stages actually parallelize what, the production hang that hit this
codebase on real clusters and its fix, the environment variables that matter on shared
filesystems, and a real SLURM launch pattern.

Read this before submitting any multi-node job — a config mistake here doesn't crash
loudly, it **hangs** a job silently for hours until someone kills it.

## Source of truth

- `shakermaker/shakermaker.py:43-53` — MPI initialization (module-level `rank`,
  `nprocs`, `comm`, `use_mpi`, `MPI`); the engine modules (`gf_database.py`,
  `stage2_time.py`, `stage2_freq.py`, `perf.py`) read this state from
  `shakermaker.shakermaker` at call time.
- `shakermaker/core_calls.py:26-48` — `_win_run` (Windows-only large-stack thread).
- `shakermaker/perf.py:149-171` — `_print_perf_stats` (per-rank counters reduced on
  rank 0); `perf.py:21`, `perf.py:57-136` — `SM_PERF_JSON`, `_NodeMonitor`
  (`SM_NODE_MONITOR`).
- `shakermaker/shakermaker.py:980-993` — `enable_mpi`, `mpi_is_master_process`,
  `mpi_rank`, `mpi_nprocs`.

## How MPI gets initialized

At import time (`shakermaker/shakermaker.py:43-53`):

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
| `run()` | Pair-by-pair; ranks 1..P-1 compute (source, receiver) pairs round-robin and send them to rank 0, which writes. N ranks == 1 rank bit for bit (`tests/engine/mpi_engine_contract.py`). Full detail in `06_engine_run_modes.md`. |
| `run_inter()` Stages 0+1 (`gf_database.stage01_tensor`) | Dynamic master-worker: rank 0 hands core calls (one source-depth level, many distances) to whichever worker is free, receives the traces and writes the database; a `Barrier` releases Stage 2 once it is written. `calls_max` (distances per call) comes from the resource plan. |
| `run_inter()` Stage 2, `stage2='time'` (`stage2_time.stage2_tensor`) | Sources split over all ranks; one `Reduce` per receiver block sums the parts on rank 0, which writes. Receiver block from the plan (or 1 GiB of output buffers per process). |
| `run_inter()` Stage 2, `stage2='freq'` (`stage2_freq.stage2_freq`) | Receiver ownership: every rank owns `nsta/procs` receivers and sums all sources for them; node spectra in one MPI-3 shared-memory window per machine; finished receivers go to rank 0, written in arrival order. Checkpoints and `resume`; GPU with `backend='gpu'`. See `13_run_inter.md`. |

Launch any of them the same way: `mpiexec -n N python script.py` (or `mpirun` — see the
SLURM example below). No special flag is needed to "enable" MPI; it activates
automatically whenever `nprocs > 1`.

The FK kernel is also OpenMP-parallel. On 16-core / 32-thread nodes the measured best
layouts were 16 ranks x 2 threads per node up to 2 nodes and 8 x 4 from 4 nodes, with
`OMP_PLACES=threads OMP_PROC_BIND=close`. Measurements, launch lines and compiler flags:
`docs/web/guides/performance.md`.

## The `<root>_map.h5` / `<root>_gf.h5` split

`run_inter` always writes **two separate HDF5 files** from one name you pass in:
`<root>_map.h5` (lightweight — receiver/source levels, distance nodes, stencils) and
`<root>_gf.h5` (the actual, much larger, compressed node traces). You always pass the
**root** (no `.h5` suffix, or the method strips it) as `h5_database_name` — never the
suffixed filename directly. This split lets Stage 2 (and any downstream tool) cheaply
inspect the geometry without opening the (potentially huge) GF file.

## Environment: `HDF5_USE_FILE_LOCKING=FALSE`

Set this **before** launching any `run_inter` MPI job on a shared cluster filesystem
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

## Known hang (fixed): Stage 2 hangs after computation finishes

- **Symptom**: the science finishes (output complete and valid) but the job never
  releases its nodes — it hangs right before the "Performance statistics" block.
- **Root cause**: `_print_perf_stats()` (`perf.py:149`) calls `comm.Reduce(...)` on every
  rank — a blocking collective. If **any single rank** dies before reaching it without
  `comm.Abort()`, every other rank waits there forever.
- **Fix**: `run()` wraps the accumulation of each received pair in
  `try/except Exception: traceback.print_exc(); comm.Abort()`
  (`shakermaker.py:483-491`), so a real fault kills the job loudly within seconds.
  A second hang (B06) seen only in the old slot-reuse Stage 2 was closed by removing
  that engine in 2.2.
- **Operational lesson**: a Stage 2-only run does not need many nodes; fewer ranks also
  means fewer that could hit a transient fault. For a per-rank timeline of a job that
  hangs, use `SM_PERF_JSON=<dir>` and `SM_NODE_MONITOR=<s>` (`perf.py`).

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
# Uncomment only to record per-rank counters and node load (see "Known hang" above):
# export SM_PERF_JSON=$PWD/perf SM_NODE_MONITOR=10

mpirun python -s my_script.py

echo "Elapsed: $SECONDS seconds."
date
```

5 nodes × 16 tasks/node = 80 MPI ranks in the reference script — size this to your actual
station/subfault count (check the `[plan]` line with `dry_run=True` first; requesting more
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

- **Windows large-stack thread (`_win_run`, `core_calls.py:26`)**: on Windows only,
  `run` automatically relaunches itself inside a thread with a 64 MB stack (`_WIN_STACK_SIZE`) before doing any real work, because the Fortran FK core
  needs more stack than Windows' default thread stack provides once `nfft` gets large.
  This is fully automatic — the guard checks
  `getattr(threading.current_thread(), '_sm_large_stack', False)` so it only relaunches
  once, not recursively. **Never bypass this manually** (e.g. by calling an internal
  method directly to "skip the overhead") — doing so risks a silent segfault with large
  `nfft`, not a clean error. This mechanism is a no-op on Linux/macOS (`_win_run` just
  calls the function directly if `sys.platform != 'win32'`).
- **Numba**: the Stage 2 kernels of `run_inter` use it whenever it imports
  (`pip install numba`); without it the time Stage 2 falls back to NumPy.
- **Plotting inside an MPI script is safe.** `ZENTPlot`, `StationPlot`, and `SourcePlot`
  (see `10_plotting.md`) all check MPI internally and only draw on rank 0 — you can call
  them unconditionally at the end of an MPI-launched script without wrapping them in an
  `if rank == 0:` guard yourself (though doing so anyway doesn't hurt).

## Combines with

- `06_engine_run_modes.md` — the engine semantics this file assumes (`run()` vs
  `run_inter()`, Stage 0+1/2).
- `08_drm_workflow.md` and `RECIPES.md` — real DRM/HPC campaigns combine `PointCloudDRMReceiver` + `run_inter` +
  this MPI/SLURM pattern together.
- `07_writers_persistence.md` — `writer_mode='progressive'` (the default almost
  everywhere) keeps peak per-rank RAM O(1) during Stage 2, which matters more the more
  ranks/stations a job has.

## Windows

Launch MPI with `mpiexec -n N python script.py` (Intel MPI has no `mpirun`).
Commands sent to a Windows machine through ssh are split again on the Windows
side: a path with spaces needs **inner single quotes inside double quotes**
(`"'C:/path with spaces/ShakerMaker'"`); without them git exits 129 and Python
sees several arguments. `tools/dev/accept.sh` runs from Git
Bash and uses `mpiexec` there by default (`SM_MPIRUN` overrides). `SM_PERF_JSON`
works on Windows without `maxrss_mb`; `SM_NODE_MONITOR` is ignored there (Linux
`/proc` only).

## Build toolchain (one stack on Linux, Windows and a cluster)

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
  - Cluster: on the login node, `tools/dev/cluster_env.sh <repo> <venv>` (pins,
    `mpi4py` compiled against the cluster MPI with `--no-binary mpi4py`, in-place
    build); in the job, `source <venv>/bin/activate` and, when the nodes need extra libraries,
    `export LD_LIBRARY_PATH=<LIB_STACK>/lib:$LD_LIBRARY_PATH` (`LIB_STACK` is the variable of the script; the script prints the line).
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
- **numpy 2 changes float32 arithmetic in user scripts** (NEP 50): `z32 / 1e3` with a
  float32 `z32` stays float32 in numpy 2 and became float64 in numpy 1.26. The STG
  campaign's `model.py` computes subfault depths that way, so the same subfault is
  6.9e-8 km deeper under numpy 1.26 (2.857699462890625 against 2.857699394226074 km).
  Stage 2 matches a source to a stored level within `gf_database.DEPTH_MATCH_KM`
  (1e-6 km), so the databases written under numpy 1.26 stay readable; anything else a
  script compares bit for bit across the two numpy versions will differ.

## Linux development environment

To test MPI code on a Linux PC without touching an installed venv, build a
throw-away worktree + venv with `tools/dev/linux_env.sh <worktree> <venv>` and run
`tools/dev/accept.sh` (pytest, every `tests/*/mpi_*.py` under
`$SM_MPIRUN -n 4`, default `mpirun --oversubscribe`, and
`examples/run_all_smoke.py --pytest --mpi 4`).
Local `mpirun` needs `--oversubscribe` when ranks exceed physical cores. See
`docs/web/guides/development.md`.
