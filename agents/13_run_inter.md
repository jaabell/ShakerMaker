# `run_inter` — Green's functions interpolated in distance (coherent DRM boxes)

## What this is

`ShakerMaker.run_inter(...)` is one of the two engines of ShakerMaker, next
to the exact `run()` (`06_engine_run_modes.md`). It exists because reusing one
Green's function for nearby pairs **breaks DRM boxes**: two neighbouring box
nodes either get identical traces or a jump where the reuse changes. The DRM
turns the difference between its two layers of nodes into effective forces, so
the staircase becomes spurious high-frequency input (a free-field FE model fed
with such a box amplified 4.5–7 Hz by 7–12 times and let 32 % of the energy
leave the box). Lowering the reuse tolerances does not fix it.

`run_inter(scheme='tensor')`:
- computes **receiver and source depths exactly** (one level per pair of
  depths; the source depth cannot be interpolated above ~5 Hz because
  surface-reflected phases move the other way);
- **interpolates the horizontal distance** with 4-point (cubic) Lagrange
  weights in **reduced time** (every node trace aligned at its own first
  arrival), and places each pair at its own first arrival, fraction of a
  sample included;
- chooses the distance nodes by **bisection** on candidates computed every
  `dh_min` in shared-kernel core calls (each extra distance ≈ 5 % of a call);
- streams Stage 1 level by level (memory constant), stores a trimmed,
  ZFP-compressed and decimated database, and uses a per-receiver Stage 2
  kernel.

Use it for **DRM boxes** and any dense receiver set whose neighbour
differences matter, and for finite faults with many subfaults. Use `run()`
for a few stations and as the exact reference.

## Source of truth

Module map (file, size, content):

| File | Lines | Content |
|---|---|---|
| `shakermaker/shakermaker.py` | 993 | facade: `ShakerMaker` (`__init__`, `check_parameters`, `run` :312, `run_inter` :525, `export_drm_geometry` :731, `export_sw4`, `export_sw4_topo`, `write`, `enable_mpi`, `mpi_*`) and the MPI state of the package (`comm`, `rank`, `nprocs`, `use_mpi`, `MPI`, :43-53; the engine modules read it from here at call time). Re-exports `_subtrav_t0` and `_STFCache`. `run_inter` sets `depth_tol` on the crust while it runs, `dh0 = 2*dh_min` when `None`, and raises `ValueError` for any `scheme` but `'tensor'`. |
| `shakermaker/core_calls.py` | 155 | calls into the FK core: `call_core` :99 (one `core.subgreen` call per pair, used by `run()`), `_subtrav_t0` :76, `_STFCache` :51, `_win_run` :26 (64 MB stack thread on Windows). |
| `shakermaker/gf_database.py` | 733 | Stages 0 and 1: `stage01_tensor` :278 (with exact source depths it calls `_stage01_exact_streamed` :583), `_Core` :119, `_bisect` :233 (node selection; returns unresolved cells), `decimation` :65, `stencil` :97, `stencil4` :208 (vectorised weights), `lagrange_weights` :86, `calls_max_from_memory` :191, `_levels` :46, `COMPS` :42. |
| `shakermaker/stage2_time.py` | 390 | Stage 2 in time (`stage2='time'`): `stage2_tensor` :126, `_kernel2` :74 (numba kernel, order 3), `_fused` :25 (other orders), `upsample` :57 (rebuilds a decimated database at `dt`). |
| `shakermaker/stage2_freq.py` | 657 | Stage 2 in frequency (`stage2='freq'`): `stage2_freq` :236, `_kernel` :72 (numba, one source and one receiver level per call), `fft_size` :228, `subtrav_t0` :125 (arrival times of many distances in one `core.subtravn` call, bit-identical to `_subtrav_t0`), `owned_receivers` :135 (receiver ownership per rank), `_gpu_kernel` / `gpu_device` (CuPy). |
| `shakermaker/planner.py` | 463 | resource plan: `read_policy` :262, `detect_resources` :209, `plan` :324, `plan_run_inter` :447. |
| `shakermaker/perf.py` | 182 | `_perf_counters`, `_perf_dump`, `_perf_timeline`, `_NodeMonitor`/`_NODE_MONITOR`, `_timed_write`, `_print_perf_stats` (hands the counters to the profiler), `_eta_str`; reads `SM_PERF_JSON` and `SM_NODE_MONITOR`. |
| `shakermaker/profiler.py` | 390 | the run profiler: `PROFILER.begin` / `.stage` (collective, one gather per stage) / `.end` (rank 0 prints the phase tree and appends `/runs/<id>` to `<output>.smprof.h5`), `read_record`, `format_record`, `format_diff`, CLI `python -m shakermaker profile`; reads `SM_PROFILE`, `SM_PROFILE_FILE`. |

Other sources:
- `shakermaker/core/subtrav.f`, `core.pyf` — `subtravn`, `subtrav` for an
  array of distances.
- `shakermaker/station.py` — `lagrange4_taps`, `add_shifted` (placement with a
  fraction of a sample; used by the time Stage 2).
- `shakermaker/core/subfk.f`, `subgreen.f`, `core.pyf` — optional `fcutin`
  (frequency cut), `xmaxin` (common wavenumber step) and `ntout` (leading
  samples returned) of `core.subgreen`; `subfk` keeps a Bessel table per
  (wavenumber, distance), sums only over the computed band, and does the sum
  over wavenumber as a matrix product per chunk of frequencies, in a fixed
  order (a distance gives the same result alone or with others, for any
  thread count). Within 2e-5 of the previous core, not bit-identical
  (`tests/engine/test_core_contracts.py`): databases built before and after
  must not be mixed in one campaign. Stage 1 stamps the GF file with
  `attrs['gf_db_version'] = GF_DATABASE_VERSION` (2, `gf_database.py`) and
  `attrs['shakermaker_version']`; a file without them is of unknown version,
  written by ShakerMaker ≤ 3.0.0 with either core, so it must not be mixed
  with stamped databases either. Stage 2 reads stamped and unstamped files
  alike (`tests/engine/test_gf_db_version.py`). Stage 2 takes the stored source
  level within `DEPTH_MATCH_KM` = 1e-6 km of each source depth
  (`gf_database.grid_lookup`, both Stage 2 paths): a database written under
  numpy 1.26 has levels 6.9e-8 km off the depths a numpy 2 script computes
  from float32 data (`tests/engine/test_gf_version1_read.py`); farther than
  that, `ValueError: source depth ... outside the tensor grid`.

## Signature (tensor scheme, the relevant arguments)

```python
model.run_inter(
    stage='all',                 # 'all' | 0/1 (database) | 2 (convolution)
    h5_database_name=...,        # base name (required): writes <name>_gf.h5 and <name>_map.h5
    scheme='tensor',             # the only scheme; others raise ValueError
    f_err=20.0,                  # Hz, band where the interpolation error is measured
    freq_cut=None,               # Hz, core stops at 1.4*freq_cut; None = 2.5*f_err, 0 = no cut, < 2*f_err warns
    dh_min=0.020,                # km, candidate spacing (0.020*20/band)
    dh0=None,                    # km, initial node spacing (None -> 2*dh_min)
    eps_v=1e-3, eps_s=0.05,      # value / slope tolerances of a distance cell (eps_v was 1e-2)
    on_unresolved='raise',       # unresolved cells with error > 10 % raise ValueError; 'warn' keeps going
    eps_bands=((0.0, 1.0), (0.5, 1.0)),   # fractions of f_err where they hold
    store='zfp20',               # 'zfp<bits>' | 'zstd' | 'f32'
    decimate=True,               # with freq_cut: one sample every q dt in the database
    depth_tol=1e-6,              # km, crust depth tolerance while run_inter runs
    src_levels='exact',          # do not use 'interp' above ~5 Hz
    delta_v_rec=1e-5,            # km, receivers closer in depth share a level
    dt=..., nfft=..., tb=..., dk=..., kc=..., sigma=2, taper=0.9, pmin=0, pmax=1, smth=1,
    tmin=0., tmax=...,
    writer=..., writer_mode='progressive', showProgress=True,
    stage2=None,                 # None: the plan decides | 'time' (stage2_tensor) | 'freq' (stage2_freq)
    precision=None,              # None: the plan (complex64) | 'complex64' | 'complex128'
    node_spectrum='truncated',   # stage2='freq': 'truncated' (exact) | 'direct' (speed tests)
    resume=False,                # stage2='freq': continue from <output>.ckpt/
    backend=None,                # None: the plan decides | 'cpu' (numba) | 'gpu' (CuPy, freq + complex64)
    resources=None, dry_run=False,   # policy dict for the planner; dry_run returns the plan only
    ruptures=None,               # stage=2, stage2='freq': [(FaultSource, writer), ...] in one pass
)
```

## Recommended values by band

| Band (Hz) | `f_err` | `freq_cut` (default 2.5 × `f_err`) | `dh_min` | `dh0` (default) | Core speed-up (at 1.25 ×) |
|---|---|---|---|---|---|
| 20 | 20 | 50 | 0.020 km | 0.040 km | 33× |
| 15 | 15 | 37.5 | 0.027 km | 0.053 km | 57× |
| 10 | 10 | 25 | 0.040 km | 0.080 km | 122× |
| 5 | 5 | 12.5 | 0.080 km | 0.160 km | 292× |

`dt` is the output time step (set by the consumer, e.g. the FE stability
limit); 0.005 s is enough for a 20 Hz band. Keep `nfft*dt` well above `tmax`.

`eps_v` 1e-3 (the default) at `dh_min` 16 m, 25 Hz band (8 179-receiver box, 1 792 levels): the
bisection keeps 99.6 % of the candidates and leaves 412 684 cells above `eps_v`, with the same
worst cell (1.9 %) as `eps_v` 1e-2 (249 cells). Stage 1 time is the same (903 vs 925 s on a
96-subfault test; the core computes every candidate either way); the database doubles (2.9 → 5.5 GB;
257 GB for the full box) and so does the Stage 2 sum. Meeting 1e-3 everywhere needs `dh_min`
≈ 8 m (twice the candidates). `freq_cut`, not `eps_v`, sets the Stage 1 cost (×4 from 31.25 to
62.5 Hz).

## Accuracy rule (PR93)

- `freq_cut=None` means 2.5 × `f_err` (1.25 × was the old behaviour; PR89 text
  "2× as a quality knob" is superseded); below 2 × `f_err` one warning line
  with the measured leak is printed and the run continues; `0` = no cut.
- `eps_v` default 1e-3. `dh_min`, `dh0` defaults unchanged.
- Leak of the cut (max over the peak): FK core 5.2e-3 / 1.7e-3 / 1.3e-3 at 1.25 / 2 /
  2.5 × the band; V7 `run()` cut vs uncut 1.3e-2 / 7.1e-3 / 4.3e-3 and 5.0e-4 at 5 ×.
  The cut dominates the error; `eps_v` and `dh_min` matter once it is at 5 ×.
- Source inside the receiver domain (a 1 km cube, 132 651 receivers every 20 m, one point source inside it): `dh_min` 1 m,
  `eps_v` 1e-4 and `freq_cut` = `f_err` = 20 Hz give at most 6e-5 of the peak against the exact `run()` (60 receivers
  from 17 to 860 m from the source). With `dh_min` 40 m, `eps_v` 1e-2 and a 10 Hz cut, the receivers within about
  100 m of the source are off by up to 80 % of the peak. Receivers within 35 m of the source (two grid cells; 32 of
  132 651) are an artefact and are left out of statistics. Not enforced in code.
- STF sampling: `run()`, `stage2='time'` and `stage2='freq'` resample the STF with the same `resample_stf`; since the `Discrete`
  end-point fix the V7 box (2.5 x band, `eps_v` 1e-3, `dh_min` 20 m) is within 8.9e-4 of the same-cut `run()` on both paths
  (frequency path 3.4e-3 before). The validation V7 compares against `run_cut` (`run()` with the same FK cut).
- Stage 1 unresolved cells: warning at the end of Stage 1 and as the last line of
  `run_inter`; `unresolved_cells` and `unresolved_max_error` in the Stage 1 perf
  JSON and in `_map.h5` (`stat_*`); error > 10 % raises `ValueError` unless
  `on_unresolved='warn'`.
- Stage 2 (`'time'` and `'freq'`) raises `ValueError` if `dt`, `nfft` or `tb` differ from
  the database or `tmax` is longer; the map file stores `nfft` and `tb` (databases
  from older versions skip those two checks).

## Minimal working example

Smallest complete run (one rupture, `stage='all'`; a few seconds on one
process, runs as is with `mpirun -n 4` too; writes `gf_box_*.h5` and
`box.h5drm` in the current directory), with `run()` as the exact reference on
the same model:

```python
import numpy as np
from shakermaker.shakermaker import ShakerMaker
from shakermaker.crustmodel import CrustModel
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.sl_extensions import DRMBox
from shakermaker.stf_extensions import Gaussian
from shakermaker.slw_extensions import DRMHDF5StationListWriter

crust = CrustModel(2)
crust.add_layer(1.0, 4.0, 2.0, 2.6, 1000.0, 1000.0)
crust.add_layer(0.0, 6.0, 3.5, 2.7, 1000.0, 1000.0)
src = FaultSource([PointSource([0.0, 0.0, 2.0], [0, 90, 0], stf=Gaussian(t0=0.3, freq=20.0))], {"name": "src"})
box = DRMBox([2.0, 1.0, 0.0], [4, 4, 2], [0.01] * 3, {"name": "box"})
model = ShakerMaker(crust, src, box)

band = 5.0                                   # Hz
fk = dict(dt=0.01, nfft=1024, tb=50, dk=0.1, kc=15, tmin=0.0, tmax=4.0)
model.check_parameters(dt=fk["dt"], nfft=fk["nfft"], dk=fk["dk"], tb=fk["tb"], tmax=fk["tmax"])
model.run_inter(stage='all', h5_database_name='gf_box', scheme='tensor',
                f_err=band, freq_cut=2.5 * band, dh_min=0.020 * 20.0 / band,
                writer=DRMHDF5StationListWriter("box.h5drm"), **fk)
# exact reference, pair by pair (slow on large boxes; fine here)
ShakerMaker(crust, src, box).run(writer=DRMHDF5StationListWriter("box_exact.h5drm"), **fk)
# compare the two files after a low-pass at f_err: above freq_cut run_inter is tapered
```

`examples/16_run_inter/drm_coherence.py`: a 2.5 m DRM box (531 nodes) and a
2 × 2 patch of point sources in a 4-layer crust; `run_inter` against the exact
`run()` (one Green's function per pair, computed only on the 39 nodes of the
middle vertical section of the box). Error of the difference between the two
DRM layers: `run_inter` 0.15–0.5 % (0.1–10 Hz). `run_inter` alone takes ~4 s on
one process; the reference dominates the runtime (~8 min on one process).

The other configurations, one small runnable example each in
`examples/16_run_inter/` (PASS or SKIP, run by `examples/run_all_smoke.py`):
`drm_freq.py` (`stage2='freq'` against `stage2='time'` on one database),
`drm_ruptures.py` (`ruptures=[(source, writer), ...]`, one pass against
separate passes), `drm_plan.py` (`dry_run=True` and `planner.plan` on a
production-size problem), `drm_resume.py` (checkpoint, interruption,
`resume=True`), `drm_gpu.py` (`backend='gpu'`, SKIP without a device),
`drm_unresolved.py` (`on_unresolved='raise'` in the near field, then
`dh_min` 1 m and `eps_v` 1e-4 with `'warn'`, against `run()`).

Production pattern — one database, many ruptures with the same subfault
positions:

```python
model.run_inter(stage=1, h5_database_name=db, scheme='tensor', **params)       # once
for name, fault in ruptures.items():
    m = ShakerMaker(crust, fault, box)
    m.run_inter(stage=2, h5_database_name=db, scheme='tensor',
                writer=DRMHDF5StationListWriter(f"{name}.h5drm"), **params)
```

Run with MPI (`mpirun -n N python script.py`): rank 0 coordinates Stage 1 and
writes the database, the other ranks compute core calls; Stage 2 splits the
sources over all ranks. On a cluster, copy the database to node-local disk
before Stage 2.

## How Stage 2 is chosen (resource plan)

Read this first when you need to know which Stage 2 will run. `run_inter`
asks `shakermaker/planner.py` for a plan before anything else, prints it as
one `[plan] ...` line on rank 0 and then **runs what the plan says**.

Precedence for `stage2`, `backend` (the policy's `device`) and `precision`,
highest first:

1. the explicit `run_inter` argument (`stage2='time'`, `backend='cpu'`, ...);
2. the `resources=` dict (`dict(stage2='freq', device='gpu', precision=...)`);
3. `./shakermaker.toml`, then `~/.config/shakermaker/shakermaker.toml`
   (`[resources]` table, same keys);
4. `SM_STAGE2=auto|time|freq`, `SM_DEVICE=auto|cpu|gpu`;
5. the default `auto`, decided by these rules:

| Decision | Rule |
|---|---|
| backend | `gpu` only when CuPy finds a device, the policy does not say `cpu`, the job got GPUs (Slurm `SLURM_JOB_GPUS`, non-empty `CUDA_VISIBLE_DEVICES`) and `U` fits in 75 % of the card; else `cpu` |
| stage2 | `freq` when the GPU is used or the spectra of one rupture per process, `nsta/procs × 3 × nf × 8` B, fit in half the memory per process; else `time` |
| precision | `complex64` (the GPU needs it: with `complex128` the plan stays on the CPU, or raises if the policy demands the GPU) |
| ruptures per pass | `min(len(ruptures), half the memory per process / U per process)`; 1 on the GPU |
| checkpoints | every 5 % of the sources (`plan["stage2"]["checkpoint_fraction"]`) |

`ruptures=` or `resume=True` without `stage2` mean `stage2='freq'`. A policy
that demands the GPU when none is usable, or the GPU with `stage2='time'` or
`complex128`, raises `ValueError` at planning. See the plan without running:

```python
p = model.run_inter(stage='all', h5_database_name=db, dry_run=True, **params)
# [plan] stage1: calls_max=... | stage2: backend=cpu scheme=freq precision=complex64 procs=4 threads=2
#        U=0.04 GB (0.010 GB per process and rupture) ruptures/pass=1 of 1 block=35 x 1 | writer: rank0 | ...
p["stage2"]["scheme"], p["stage2"]["backend"]
```

To keep the time path (e.g. to compare with older boxes): `stage2='time'`
or `SM_STAGE2=time`.

## Stage 2 in the frequency domain (`stage2='freq'`)

Read this section first to use the frequency path; `docs/web/guides/run_inter.md`
("Stage 2 in the frequency domain") has the why and the memory formula.

What it is: the same pairs as the time path, added to receiver spectra with an
exact phase shift (no Lagrange taps); differs from `'time'` by ~3e-4 (the time
path's error), matches an exact reference to ~1e-6. Every MPI rank owns
`nsta/procs` receivers and sums all sources for them; finished receivers go to
rank 0, which writes them in arrival order.

| Argument | Default | Notes |
|---|---|---|
| `stage2` | `None` (plan) | `'freq'` needs `order=3`; the plan picks it when `U` fits (above) |
| `precision` | `None` (plan: `'complex64'`) | `'complex128'` doubles `U` |
| `node_spectrum` | `'truncated'` | `'direct'` only for speed tests (1e-4 precursor) |
| `resume` | `False` | same call again after an interruption, same number of processes |
| `ruptures` | `None` | list of `(FaultSource, writer)`; needs `stage=2`, `writer=None`; every rupture has the model's point sources at the same positions (`ValueError` otherwise) |

Environment variables: none of its own. `SM_PERF_JSON=<dir>` writes the
counters (`read spectra core add send recv final wstation ckpt`) to
`stage2_freq_rank<NNNN>.json`; `OMP_NUM_THREADS=1` as for every Stage 2.

Memory per process: `n_rup × (nsta/procs) × 3 × nf × 8` bytes (complex64), `nf`
≈ `1.4·freq_cut·N·dt`, printed when `n_rup > 1`. A resource plan (PR85) can
limit `ruptures_per_pass`; the list is then summed in consecutive passes.
Checkpoints: `<first writer's file>.ckpt/rank<NNNN>.npz` every 5 % of the
sources, removed at the end.

Minimal runnable example (3 ruptures, one pass; ~4 s on one process, runs
as is with `mpirun -n 4` too; writes `gf_*.h5` and `rupture*.h5drm` in the
current directory):

```python
import numpy as np
from scipy.integrate import trapezoid
from shakermaker.shakermaker import ShakerMaker
from shakermaker.crustmodel import CrustModel
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.sl_extensions import DRMBox
from shakermaker.stf_extensions import Discrete
from shakermaker.slw_extensions import DRMHDF5StationListWriter

crust = CrustModel(3)
crust.add_layer(0.2, 1.32, 0.75, 2.4, 1000.0, 1000.0)
crust.add_layer(0.8, 2.75, 1.57, 2.5, 1000.0, 1000.0)
crust.add_layer(0.0, 5.50, 3.14, 2.5, 1000.0, 1000.0)
box = DRMBox([0.0, 0.0, 0.0], [4, 4, 2], [0.01] * 3, {"name": "box"})

def fault(seed):                       # same positions, own mechanism, rupture time and STF
    rng = np.random.default_rng(seed); src = []
    for k in range(4):
        tr = 0.2 + 0.2 * rng.random(); t = np.linspace(0, tr, 40)
        svf = np.sin(np.pi * t / tr) ** 2; svf /= trapezoid(svf, dx=t[1] - t[0])
        src.append(PointSource([1.5 + 0.2 * k, 0.5, 1.5], [360 * rng.random(), 60, 90], tt=0.2 * k * rng.random(),
                               stf=Discrete(svf, t)))
    return FaultSource(src, {"name": f"rupture{seed}"})

band = 5.0
params = dict(scheme='tensor', f_err=band, dh_min=0.020 * 20.0 / band,
              dt=0.01, nfft=1024, tb=50, dk=0.1, kc=15, tmin=0.0, tmax=3.0)
db = "gf"
ShakerMaker(crust, fault(1), box).run_inter(stage=1, h5_database_name=db, **params)     # database once
ruptures = [(fault(s), DRMHDF5StationListWriter(f"rupture{s}.h5drm")) for s in (1, 2, 3)]
ShakerMaker(crust, fault(1), box).run_inter(stage=2, h5_database_name=db, stage2='freq',
                                             ruptures=ruptures, **params)               # all in one pass
# after an interruption: the same call with resume=True
```

Platform notes:
- **Needs the rebuilt core** (`core.subtravn`, PR84b). Linux:
  `docs/web/guides/development.md` (recompile, then restore the FFSP `.so`);
  Windows: `shakermaker_windows_compilation_files/SCRIPTS/03_shakermaker_build.ps1`;
  a cluster: rebuild in the job's copy of the repository before Stage 2.
  Symptom of an old core: `AttributeError: ... has no attribute 'subtravn'`.
- **MPI**: needs MPI-3 shared memory (`MPI.Win.Allocate_shared`; OpenMPI and
  MPICH have it; MS-MPI 10 should, not tested here). Launch as any `run_inter`:
  `mpirun -n N python script.py` (`mpiexec` on Windows, `srun` under Slurm).
- The checkpoint folder must be on a disk every rank sees (the writer's folder).

## Running Stage 2 on a GPU (`stage2='freq', backend='gpu'`)

What a fresh agent needs, in order. Nothing of this is required for the CPU
paths; without CuPy everything else runs as before.

1. **Driver and wheel.** `nvidia-smi` prints the CUDA version of the driver.
   Install the CuPy wheel of that major version into the venv that runs
   ShakerMaker: `pip install cupy-cuda13x` (a CUDA 13 driver, e.g. a laptop RTX 4050
   or Blackwell nodes) or `pip install cupy-cuda12x` (CUDA 12). CuPy 14 needs
   `numpy >= 2`, which is the project's pinned stack (numpy 2.2.6,
   `requirements-dev.txt`, `agents/11_mpi_and_hpc.md` "Build toolchain"); only an
   old numpy 1.x venv needs `cupy-cuda13x==13.6.0`. No CUDA toolkit is needed on
   the machine.
2. **Runtime libraries without a toolkit.** CuPy loads `libnvrtc`,
   `libcudart` and `libcufft` from the `nvidia-*` wheels (`nvidia-cuda-nvrtc`,
   `nvidia-cuda-runtime`, `nvidia-cufft`, `nvidia-nvjitlink` for CUDA 13; the
   `-cu12` names for CUDA 12). The CUDA 13 packages named `*-cu13` on PyPI are
   1 kB placeholders that do not build: use the unsuffixed names. If the wheels
   are not in the venv's `site-packages/nvidia/cu13/lib`, point `CUDA_PATH` at
   a folder that holds `lib/libnvrtc.so.13` and `lib/libcufft.so.12` (on this
   PC: `CUDA_PATH=~/wt/gpu_libs13/nvidia/cu13` with
   `PYTHONPATH=~/wt/gpu_libs13`). CuPy 14 also compiles the kernel with the
   CUDA headers: the same folder needs `include/` with `cuComplex.h` and
   `cuda_runtime.h` (the `nvidia-cuda-runtime` / `cuda-toolkit` wheels ship
   them), otherwise `RuntimeError: Failed to find CUDA headers`. `libcufft.so.12`
   comes from the `nvidia-cufft` wheel; when the libraries and headers sit in
   different wheel folders, make one folder with `lib/` and `include/` of
   symbolic links to both and point `CUDA_PATH` at it.
3. **Check** before any run (compiles a kernel and runs cuFFT):

   ```bash
   python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount(), cupy.cuda.Device().compute_capability); \
   cupy.fft.irfft(cupy.zeros((2, 5), cupy.complex128), n=8); print('cupy ok')"
   ```

4. **Run.** The same `run_inter` call with two keywords; `precision` must stay
   `'complex64'` (the kernel is single precision):

   ```python
   model.run_inter(stage=2, h5_database_name=db, scheme='tensor', stage2='freq', backend='gpu',
                   writer=DRMHDF5StationListWriter("box.h5drm"), **params)
   ```

   With MPI (`mpirun -n N`) every rank owns `nsta/N` receivers and keeps their
   spectra on the device it sees; ranks of one machine share its GPU, and the
   device memory must hold every rank's share (its receivers' spectra, one
   level of node spectra and its batches; each rank checks before computing,
   and eight ranks on an 8 GB card did not fit). The ranks prepare the pairs on
   the CPU (the bottleneck) and accumulate the receiver sums on the device.
   On machines with several GPUs the launcher maps ranks to devices
   (`CUDA_VISIBLE_DEVICES` per rank). With `backend=None` the plan picks the
   GPU when one is usable ("How Stage 2 is chosen"); `SM_DEVICE=cpu` or
   `backend='cpu'` keeps the CPU, and an explicit `backend` wins over the plan.
   On the GPU each pass sums one rupture: a list of ruptures runs as
   consecutive passes.
5. **What you should see.** Rank 0 prints one line per Stage 2:
   `[Stage 2 freq] 331 stations x 16 sources, N 8192, nf 898 (complex64, truncated, gpu, NVIDIA GeForce RTX 4050 Laptop GPU, kernel 0.0 s, 94 MB), 1 ranks: 0.7 s (...)`.
   `kernel` is the device time of the sum (CUDA events), the MB figure the
   CuPy pool in use. Expect the same output as `backend='cpu'` to ~1e-7 of the
   peak (complex64 round-off), bit-identical between GPU runs and between
   rank counts, and `RuntimeError` with the reason (no cupy / no device /
   `x GB needed on the device, y GB free`) instead of a silent CPU fallback.
6. **Checkpoints and resume** work the same as on the CPU (`resume=True`,
   same rank count): the device spectra are saved every 5 % of the sources.
7. **Tests** (skip without a device): `pytest tests/engine/test_stage2_freq_gpu.py`,
   `mpirun -n 2 python -m tests.engine.mpi_stage2_freq_gpu` (prints
   `MPI_STAGE2_FREQ_GPU_SKIP` without CuPy).

Device memory: `n_own x 3 x nf x 8` B for the own spectra, the node spectra of
one source depth (`rows x 8 x nf x 8` B, 1.5 GB for a production level at
`nf` 7 168), 256 sources of pair arrays (~130 MB for 8 179 receivers) and 0.75
GB of inverse-FFT work area; a 6 GB card holds the production box on one rank.
Cost on an RTX 4050: 77 ms per source for 8 179 receivers at `nf` 7 168
(`docs/web/guides/performance.md`, GPU backend).

## Environment variables

The only environment variables the engine reads (`os.environ` appears only in
`planner.py`, `perf.py` and `profiler.py`):

| Variable | Where | Effect |
|---|---|---|
| `SM_DEVICE`, `SM_PROCS_PER_NODE`, `SM_THREADS`, `SM_MEM_GB`, `SM_STAGE2` | `planner.py` | policy overrides; precedence: `run_inter` argument > `resources=` > `./shakermaker.toml` > `~/.config/shakermaker/shakermaker.toml` > `SM_*` > defaults |
| `SLURM_*`, `_CONDOR_*`, `PBS_JOBID`, `CUDA_VISIBLE_DEVICES` | `planner.py` | scheduler, memory and GPU detection (read only) |
| `SM_PERF_JSON=<dir>` | `perf.py` | per-rank counters of every stage as JSON |
| `SM_NODE_MONITOR=<s>` | `perf.py` | with `SM_PERF_JSON`: one sampler per machine writes CPU, memory, network and disk every `s` seconds to `node_<host>.jsonl` |
| `OMP_NUM_THREADS` | `perf.py` | only recorded in the perf JSON (set it to 1 for Stage 2) |
| `SM_PROFILE=on|deep` | `profiler.py` | the run profiler (off by default): phase tree printed and `<output>.smprof.h5` written at the end of every run (`locking=False`; counters gathered by name over the ranks; no tree with `showProgress=False`); `deep` also keeps the write timeline |
| `SM_PROFILE_FILE=<path>` | `profiler.py` | where the profiler record goes (default: next to the output) |

Removed (no longer read anywhere; setting them has no effect):
`SM_S2_SPLIT`, `SM_S2_CONV`, `SM_S2_GROUP`, `SM_S2_ORDER`, `SM_S2_CHUNK`,
`SM_S2_CHUNK_MB`, `SM_S2_CACHE_MB`, `SM_S2_FUSED`, `SM_S2_KERNEL`, `SM_S2_T0`,
`SM_S2_T0_CHECK`, `SM_S2_BATCH`, `SM_GF_STATIC`, `SM_GF_COSTFILE`,
`SM_GF_RANK0_COMPUTE`, `SM_GF_BATCH`, `SM_GF_BATCH_MB`, `SM_GF_BATCH_MAX`,
`SM_GF_F32`, `SM_S0_LEGACY`, `SHAKERMAKER_PERF_STATS_DEBUG`. The time Stage 2
now uses fixed defaults (node-trace cache 1024 MB per process, numba kernels
always on when numba imports, receiver block from the plan or 1 GiB of output
buffers per process); the `SM_GF_*` batching is the plan's `calls_max`;
`run_inter` stores float32 by design. Also removed with them: `run_nearest`,
`gen_pairs`, `compute_gf`, `run_fast` (slot-reuse engine and its
`/pair_to_slot` database), the `grid` scheme of `run_inter`, and the module
`shakermaker/run_inter_tensor.py` (split into `gf_database.py` and
`stage2_time.py`). Table with replacements: `docs/web/guides/performance.md`,
"Removed engines and variables".

## Reading Stage 1 output

- `[Stage 1 tensor] k/N levels, M nodes, T s` — progress, linear in levels.
- `... nodes stored (C computed, K calls, N levels), S MB (zfp20)` — summary.
- `WARNING: n distance cells miss eps_v ... below dh_min = X m (largest value
  error E %)` — cells that still miss the value tolerance at the finest
  spacing. **E of tens of percent or more = interpolation failed there (near
  field): reduce `dh_min` and rebuild.** E of a few percent = tolerance
  slightly exceeded.

## Gotchas

- **Near field.** Reduced time aligns the first arrival only; later phases
  move by Δp·Δx between nodes. Rule: `f_max * Δp * dh_min ≲ 0.1`, with Δp ≈
  1/Vs − 1/Vp of the source layer when the source is shallow and the box is
  close (< ~1 km). Example: source 100 m deep in a Vs 0.75 km/s layer, box
  0.5 km away, 20 Hz → needs ~8 m; `dh_min` 20 m gave 24 % error at 15–20 Hz,
  5 m gave 0.3 %. Far field (sources at km depth, boxes several km away):
  defaults are fine.
- **Do not use the output above the band.** Above `freq_cut` it is tapered,
  above 1.4·`freq_cut` it is zero.
- **The cut also leaks into the band**: the core multiplies each trace by
  exp(sigma t) after the inverse FFT over a periodic window, which spreads the
  removed and uncomputed content back into every band, as a transient at the
  start of the trace (before the first arrival). One V7 pair, 10 Hz band, sigma
  2, nfft 1024: 5.2e-3 of the peak before the arrival, ~2e-4 after it; V7
  motions vs `run` without a cut 1.7 % max (8.2e-3 median), vs `run` with the
  same cut 2.6e-4. Not a bent taper: a damping-corrected taper changes it by
  4e-6. A taper starting at the band edge lowers the peak but moves the error
  into the top of the band (worse against SW4), so the cosine from `freq_cut`
  stays. Guarded by `test_frequency_cut_leak` (5.3e-3 overall, 5e-4 from 20
  samples after the arrival).
- **Validation-grade references** (`docs/web/guides/run_inter.md`, "The
  frequency cut in the band"): `freq_cut` = 2 x band gives 1.7e-3 at the core
  and V7 3.0e-3 median / 9.2e-3 max vs `run` without a cut, at about 1.6x the
  Stage 1 frequencies; 2.5 x band 1.3e-3 and 2.8e-3 / 5.8e-3 at 2x; sigma 1
  with nfft x 2 gives 5e-4 to 1.2e-3 at the core, at 2x the cost. Default
  since PR93: 2.5 x `f_err` (sigma 2).
- **Keep `dh0` at its default.** Starting at 8·`dh_min` let cells with interior
  error pass (4.3 % vs 0.9 % at 5–10 Hz, 10 Hz band).
- **A database is tied to its run**: `dt`, `nfft`, band, receiver set and
  source positions (not slip, mechanism, rupture times or STF).
- **Placement**: contributions are placed at their real time (fraction of a
  sample, 4 Lagrange taps in time, exact phase shift in frequency).
- **Database folder**: `run_inter` creates it.
- **The core must be rebuilt** after updating (Fortran `subfk.f`,
  `subgreen.f`, `subfocal.f`, `subgreen2.f`, `core.pyf` changed).
- **Distances per core call (`calls_max`)** is an argument of
  `stage01_tensor` (`gf_database.py`), set by the resource plan, not by
  `run_inter`. Without a plan: the largest `nx` whose call fits in half the
  available memory of each rank on the node (`psutil`; 64 without it), from
  `gf_database.core_memory`: per distance
  `9*(jtop*8 + 2*ntout*4) + 20*nk_max + 88*T` bytes, fixed `24*nfft` plus
  `T*max(16 MB, 88*nk_max)` (the chunk matrices every OpenMP thread of
  `subfk` allocates, `T` threads per rank), where `jtop` is the number of
  computed frequencies, `ntout = max(nkeep, nstore, nhead)` and `nk_max` the
  wavenumbers of the Bessel table (`_nk_max`); the resource plan uses the same
  estimate. A level with fewer candidates is one call. The value is printed once. Each
  call pays a fixed cost (the wavenumber kernel) and each distance ~1 % of it,
  so one call per level is the fastest; the database does not depend on it.
- **`depth_tol`**: `CrustModel.depth_tol` stays 0.01 km for `run`;
  `run_inter` sets 1e-6 km on the crust only while it runs.
- **`stage2='freq'` is not bit-identical with `'time'`**: it places every pair
  with an exact phase shift, the time path with 4 Lagrange taps; they differ by
  ~3e-4 (the Lagrange error), and `'freq'` agrees with an exact reference to
  ~4e-7 (velocity) / 1e-6 (acceleration) low-passed at 1.4·`freq_cut`. Compare
  outputs after that low-pass: above it the frequency path has nothing.
  Output time grid: `tmin + k*dt` with the nominal `dt`. Needs `order=3`.
  Memory: `n_own*3*nf*8` bytes per process (complex64), `n_own = nsta/procs`.
- **`ruptures`**: rank 0 holds one writer per rupture; each `(rupture,
  receiver)` travels as one message (tag `rupture*nsta + receiver`), so
  `n_rup*nsta` must stay below `MPI_TAG_UB` (checked). A plan with
  `ruptures_per_pass` smaller than the list makes several passes; a resumed
  multi-pass run recomputes the passes that had already finished.
- **`stage2='freq'` with MPI**: receiver ownership (no `Reduce`), node spectra
  per source depth in one shared-memory window per machine, finished receivers
  sent to rank 0 and written in arrival order. Checkpoints every 5 % of the
  sources in `<output>.ckpt/rank<NNNN>.npz`; `resume=True` needs the same number
  of processes. `run_inter` passes the plan to `stage2_freq` (receivers per
  process, `checkpoint_fraction`, `ruptures_per_pass`); a plan that splits a
  process's receivers in blocks (`stage2='freq'` forced when `U` does not fit)
  is refused. Needs the rebuilt
  core (`core.subtravn`).
- **`backend='gpu'`** (`stage2_freq`, CuPy `RawKernel`): `cupy` is imported
  inside `stage2_freq` only when asked, never at module import; the function
  raises `RuntimeError` (no cupy, no device, not enough free device memory)
  instead of falling back, on every rank alike when one rank fails (an
  explicit `backend` or the plan chooses it). Called directly with several
  ruptures and no plan it raises `ValueError` (one rupture per pass on the
  device; `run_inter` splits the list through the plan). The own
  receiver spectra, the node spectra of a level (uploaded once per level), the
  checkpoints and the final inverse FFT are on the device; the writer path
  (`Isend` to rank 0, arrival order) is the CPU one. Equals the CPU path to
  1.3e-7 (test box of `test_stage2_freq.py`); `tests/engine/test_stage2_freq_gpu.py` and
  `mpi_stage2_freq_gpu.py` skip without a device. The CuPy wheel must match the
  CUDA driver (`cupy-cuda13x` for a CUDA 13 driver) and needs `libcufft` of that version.

## Validation summary

- 2.5 m DRM box, 4-layer crust (200 m at Vs 0.75 km/s), 256 point sources at
  7–8 km: layer-difference error 0.20 % (P95 0.49 %) at 15–20 Hz vs 457–1 631 %
  with reuse.
- Five-layer crust (phase crossings), 20 Hz: 0.58 % (P95 1.4 %).
- Free-field FE model: Fourier ratio 1.01–1.02 at 4.5–7 Hz, 0.005 % energy
  leaving the box (reuse: 7–12 and 32 %).
- Against SW4 (8 179-node box, 32 768 point sources, 6.5–24 km): displacement
  correlation 0.975–0.988, response spectra 0.5–5 s median ratio 0.97–0.99.
- Cost of that box (dt 0.005 s, 10 Hz, 64 processes): Stage 1 34 min
  (10.7 GB database), Stage 2 38 min (7.7 GB output).
- Same box at 25 Hz, `dt` 0.0025 s, 32 768 subfaults (nodes of 16 cores; node·h = nodes × s / 3 600):
  previous engine, time path, 4 nodes × 8 ranks: 19.9 node·h per box (179.2 for nine); frequency path,
  1 node × 16 ranks: 1.9 ± 0.6 node·h per box (17.5 for nine, 10.2×). Agreement with the
  production boxes: velocity 8e-5–3e-4, acceleration 1.4e-3–3e-3, displacement ~1e-5, correlation
  1.000. Time path 2 / 5 / 10 nodes: 15.2 / 16.4 / 16.8 node·h; the frequency path does not scale
  across nodes (4 096 subfaults: 1 162 s on 2 × 16 vs 622 s on 1 × 16): one box per node.
- Current defaults on that box (`freq_cut` 62.5, `eps_v` 1e-3, `dh_min` 16 m): Stage 1 8.2 node·h
  (4 × 16, 257 GB, 830 598 nodes) vs 31.8 node·h / 62 GB with the old core at 31.25 Hz; Stage 2
  freq 4.6 node·h on one node (add 13 869 of 16 607 s). In band (25 Hz low-pass) against the
  production box: velocity 7.3e-4, acceleration 1.3e-3, displacement 8.4e-3 (the old cut's leak);
  raw acceleration 0.45 is the 31–87 Hz content the old cut removed (12 % of the energy).
- Full faults against SW4 (131 072 subfaults, 1 node × 16 ranks, frequency path): 557 receivers
  3.4 node·h vs 12.8, 932 receivers 11.4 vs 70; new vs SW4 = old vs SW4 to the 4th decimal
  (0.1–5 Hz median correlation 0.9994 / 0.9997); the fault database is 83–95 % of the time.
- Generated ruptures, speed only (s per station, old / frequency path): 32 768 subfaults 47–77×,
  65 536: 67×, 131 072: 3.5–103×. Details: `docs/web/guides/performance.md` section 13.
- `stage2='freq'` (`tests/engine/test_stage2_freq.py`: 331 receivers, 16 sources, 12.5 Hz): against
  the exact-placement reference 3.9e-7 (velocity), 1.1e-6 (acceleration); time
  path against it 3.0e-4; complex64 against complex128 3.9e-7; `'direct'` node
  spectrum 1.6e-4. 4 ranks against 1 rank: 3e-16 (complex128).

## Combines with

- `04_receivers.md` — `DRMBox`, `PointCloudDRMReceiver` (receiver depths become levels).
- `07_writers_persistence.md` — `DRMHDF5StationListWriter` (output unchanged).
- `08_drm_workflow.md` — the DRM campaign with `run_inter`.
- `03_ffsp_source.md` — FFSP ruptures with the same subfault positions share one database.
- `11_mpi_and_hpc.md` — MPI launch, node-local copy of the database.

## See also

- `docs/web/background/gf_interpolation.md` — the method with figures.
- `docs/web/guides/run_inter.md` — the user guide (how to use, how not to).
- `examples/16_run_inter/` — runnable comparison.
- `tests/engine/test_run_inter_tensor.py` (against `run()` as the exact
  reference), `test_decimated_store.py`, `test_bisect_unresolved.py`,
  `test_freq_cut.py`, `test_drmbox_depths.py`, `mpi_run_inter_tensor.py`;
  `mpi_engine_contract.py` is the MPI contract of `run()`. Acceptance:
  `tools/dev/accept.sh 4`, `python examples/run_all_smoke.py --pytest --mpi 4`.

## Validation

`validation/` (see `14_validation_suite.md`) checks `run_inter(scheme='tensor')` against SW4, against `run` and, for the interpolation method, against an
exact-shift reference: `tools/dev/accept.sh --validation`.
