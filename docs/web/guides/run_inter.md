# Interpolated Green's functions: `run_inter`

`run_inter(scheme='tensor')` is the engine for **DRM boxes** and any dense
receiver set where neighbouring receivers must stay coherent with each other;
the other engine, `run()`, computes every pair exactly. `run_inter` builds a
Green's function database once and interpolates it in distance: receiver and
source depths are computed exactly and the horizontal distance is
interpolated with 4-point Lagrange weights in reduced time. The method, its
validation and its limits are explained in
[Interpolated Green's functions](../background/gf_interpolation.md).

## When to use which

| Case | Use |
|---|---|
| DRM box (two layers of nodes one element apart) | **`run_inter(scheme='tensor')`** |
| dense receiver grid whose differences matter (gradients, strains, arrays) | **`run_inter(scheme='tensor')`** |
| finite fault with many subfaults, any number of stations | **`run_inter(scheme='tensor')`** |
| a few stations, validation, debugging, exact reference | `run()` |

## Minimal example

```python
from shakermaker.shakermaker import ShakerMaker
from shakermaker.slw_extensions import DRMHDF5StationListWriter
from shakermaker.sl_extensions import DRMBox

box = DRMBox([x0, y0, 0.0], [42, 42, 12], [0.0025, 0.0025, 0.0025], metadata={"name": "box"})
model = ShakerMaker(crust, fault, box)

band = 20.0                                  # Hz, band of use
model.run_inter(
    stage="all", h5_database_name="./gf/gf", scheme="tensor",
    f_err=band, dh_min=0.020 * 20.0 / band,
    dt=0.0025, nfft=65536, tb=800, dk=0.1, kc=30, sigma=2, taper=0.9, pmax=1,
    tmin=0.0, tmax=65.5,
    writer=DRMHDF5StationListWriter("./box.h5drm"), writer_mode="progressive",
)
```

```bash
mpirun -n 64 python run_box.py
```

Rank 0 coordinates Stage 1 and writes the database; the other ranks compute
core calls. In Stage 2 the sources are split among all ranks. The database is
`<h5_database_name>_gf.h5` and `_map.h5`.

### One example per configuration

Each runs in `examples/16_run_inter/` on one process (or `mpirun -n 4`), in
seconds to a minute and a half, and prints PASS (or SKIP):

| Configuration | Example |
|---|---|
| time Stage 2 against the exact `run()` (DRM layer difference) | `drm_coherence.py` |
| frequency Stage 2 (`stage2='freq'`) against the time Stage 2 on one database | `drm_freq.py` |
| several ruptures on one database in one Stage 2 pass ([below](#one-database-many-ruptures)) | `drm_ruptures.py` |
| the resource plan and its dry run (`dry_run=True`), also for a production-size problem | `drm_plan.py` |
| checkpoint and `resume=True` of the frequency Stage 2 | `drm_resume.py` |
| `backend='gpu'` (SKIP without a usable GPU) | `drm_gpu.py` |
| receivers near a source: `on_unresolved` and the [near-field setting](#accuracy-rule) | `drm_unresolved.py` |

## Parameters

| Parameter | Recommended | Meaning |
|---|---|---|
| `scheme` | `'tensor'` | the only scheme (any other value raises `ValueError`); `src_levels='interp'` is experimental |
| `f_err` | the band of use (Hz) | band in which the interpolation error is measured |
| `freq_cut` | default 2.5 × `f_err` (`None`); `0` = no cut | the core stops at 1.4 × `freq_cut`; nothing changes below `freq_cut`. A value below 2 × `f_err` prints a warning (leak, below) |
| `dh_min` | 0.020 × 20 / band (km): 20 m at 20 Hz, 27 m at 15 Hz, 40 m at 10 Hz, 80 m at 5 Hz | spacing of the candidate distances; smaller in the near field (below) |
| `dh0` | default (2 × `dh_min`) | initial node spacing of the bisection; starting coarser accepts cells with a larger interior error |
| `eps_v`, `eps_s` | 1e-3, 0.05 (default; `eps_v` was 1e-2) | value and slope tolerances of a distance cell |
| `on_unresolved` | `'raise'` (default) or `'warn'` | cells that miss `eps_v` at `dh_min` with a largest value error above 10 % raise `ValueError` after Stage 1; `'warn'` only prints |
| `eps_bands` | default (whole band and upper half) | frequency ranges where the tolerances hold |
| `store` | `'zfp20'` (default) | database compression: `'zfp<bits>'` (lossy, ~1e-4 at 20 bits), `'zstd'` (lossless), `'f32'` |
| `decimate` | `True` (default) | with `freq_cut`, one sample every *q* in the database, rebuilt in Stage 2 (~4 times smaller) |
| `depth_tol` | 1e-6 km (default) | depth tolerance of the crust while `run_inter` runs (restored afterwards) |
| `delta_v_rec` | 1e-5 km (default) | receiver depths closer than this share a level |
| core parameters | as `run()` | `dt`, `nfft`, `tb`, `dk`, `kc`, `sigma`, `taper`, `pmin`, `pmax`, `smth` |
| `stage` | `'all'`, `1` or `2` | `1` builds the database; `2` convolves with an existing one |
| `resources` | `None` (default) | resource policy dict (`device`, `procs_per_node`, `threads`, `mem_gb`, `stage2`, `precision`), above `shakermaker.toml` and the `SM_*` variables |
| `dry_run` | `False` (default) | `True` prints the plan and the time estimate and returns without computing |
| `stage2` | `None` (default: the plan decides, see *Which Stage 2 runs*) | Stage 2 in the time domain (`'time'`) or in the frequency domain (`'freq'`, below) |
| `precision`, `node_spectrum` | `None` (plan: `'complex64'`), `'truncated'` (default) | options of `stage2='freq'` |

**Time step.** `dt` is the time step of the output and is set by the model
that reads it (for a finite element model, its stability limit). For a 20 Hz
band, `dt` = 0.005 s is enough for the FK solution; if the finite element model
runs at 0.0025 s and interpolates the input linearly in time, use 0.0025 s to
avoid a few percent of error near 20 Hz.

**Window.** Keep `nfft × dt` well above `tmax` (wrap-around) and `tb × dt` of a
second or two before the first arrival. The database stores only the samples
up to `tmax`.

**Resources.** Before computing, `run_inter` detects the machine or the
job (processes per machine, cores, memory, bandwidth, GPU, scheduler), prints
one `[plan] ...` line and takes from it the Stage 1 `calls_max` and the Stage
2 receiver block. Nothing has to be set; a policy can force the device, the
threads or the memory (`resources=dict(device="cpu")`, a `shakermaker.toml`
file or `SM_DEVICE=cpu`). `dry_run=True` prints the plan and an estimate of
both stages without running anything, so the plan can be checked on the
login node or on the PC before a job is launched. The rules are in
[How ShakerMaker chooses its resources](performance.md#9-how-shakermaker-chooses-its-resources).

## One database, many ruptures

The database depends on the receiver positions, the source **positions** and
the crust, not on slip, rupture times or source time functions. Build it once
(`stage=1`) and run `stage=2` for every rupture with the same subfault
positions:

```python
model.run_inter(stage=1, h5_database_name=db, scheme="tensor", **params)        # once
for rupture in ruptures:                                                         # many
    model_r = ShakerMaker(crust, rupture_fault, box)
    model_r.run_inter(stage=2, h5_database_name=db, scheme="tensor",
                      writer=DRMHDF5StationListWriter(out[rupture]), **params)
```

On a cluster, copy the database to the node-local disk before Stage 2: every
rank reads it many times.

With the frequency Stage 2 the ruptures can share **one pass**: the database is
read and the node spectra are built once, and every source adds its pairs to all
ruptures at once (the node combination per pair is shared; mechanism, rupture
time and source time function are per rupture):

```python
model.run_inter(stage=2, h5_database_name=db, scheme="tensor", stage2="freq",
                ruptures=[(fault, DRMHDF5StationListWriter(out[name]))
                          for name, fault in ruptures.items()], **params)
```

Every rupture must have the same point sources at the same positions as the
others (checked); `writer` stays `None` (each rupture has its own). The receiver
spectra of all ruptures are in memory at once: `n_rup × nsta/procs × 3 × nf × 8`
bytes per process, printed at the start. The result is the same, bit for bit,
as one Stage 2 per rupture.

## Which Stage 2 runs

`run_inter` starts with a resource plan and prints it as one `[plan] ...` line;
then it runs what the plan says. `stage2`, `backend` and `precision` default to
`None` (the plan decides); an explicit value wins.

| Setting (highest first) | Example |
|---|---|
| argument of `run_inter` | `stage2='time'`, `backend='cpu'`, `precision='complex128'` |
| `resources=` | `resources=dict(stage2='freq', device='gpu')` |
| `shakermaker.toml` (`[resources]`, working folder, then `~/.config/shakermaker/`) | `stage2 = "freq"` |
| environment | `SM_STAGE2=time`, `SM_DEVICE=cpu` |
| default (`auto`) | see the rules below |

| Decision | Default rule |
|---|---|
| Stage 2 | frequency when the GPU is used or the spectra of one rupture per process (`nsta/procs × 3 × nf × 8` bytes) fit in half the memory of a process; else time |
| backend | GPU when CuPy finds a device that the job may use and the spectra fit in 75 % of it; else CPU |
| precision | complex64 |
| ruptures per pass | as many as fit in half the memory of a process (one on the GPU) |

`ruptures=` and `resume=True` imply the frequency Stage 2. `dry_run=True` prints
the plan (and a time estimate) and returns it without computing anything. To keep
the time path, pass `stage2='time'` or set `SM_STAGE2=time`.

## Stage 2 in the frequency domain

`stage2='freq'` (`shakermaker/stage2_freq.py`; the plan's default when the spectra fit) reads the same database
and sums the same pairs as the default time path, but in the frequency domain:
every node is transformed once (8 components, bins up to 1.4 × `freq_cut`),
every pair adds

$$U_m(f) \mathrel{+}= e^{-i\omega(t_t + t_0 - t_{min})}\, S(f)\, P_m\Big(\sum_k W_k G_k(f)\Big)$$

to the spectrum of its receiver ($G_k$ its 4 distance nodes, $S$ the source time
function, $P_m$ the mechanism and azimuth projection), and one inverse FFT per
receiver gives the motion on the grid `tmin + k dt`. The FFT length covers
`tmax - tmin`, the stored samples and the longest source time function, so no
contribution wraps around.

**Why it is more exact.** The time path places every pair at its first arrival
with a 4-point Lagrange interpolation, whose amplitude error near the top of
the band is a few 1e-4 (1.7e-4 in velocity and 9.7e-4 in acceleration on the
test box of `tests/engine/test_stage2_freq.py`, 12.5 Hz band at `dt` 0.005 s). In the frequency domain the
placement is an exact phase shift: against an exact reference (the time path
with an exact FFT shift instead of the Lagrange taps) the frequency path agrees
to 4e-7 in velocity and 1e-6 in acceleration, low-passed at 1.4 × `freq_cut`.
The difference between `'time'` and `'freq'` (~3e-4) is therefore the error of
the time path.

**The start of the trace.** A stored node starts `tb` before its first arrival
but not at zero (pre-arrival noise of the FK solution, 1e-5 to 1e-4 of the
peak). Its band-limited spectrum treats the first sample as a step, which rings
backwards and, once the pair is shifted, enters the record before the first
arrival (~1.7e-4 of the peak). The default `node_spectrum='truncated'` avoids it
by building exactly what the time path combines: the decimated trace rebuilt at
`dt` by ideal band-limited interpolation, its head overwritten with the stored
`dt` samples and cut at the stored length, and only then transformed.
`node_spectrum='direct'` transforms the decimated trace as stored: 8 to 17
times cheaper per node, for speed tests only.

| Option | Values | Meaning |
|---|---|---|
| `stage2` | `None` (plan), `'time'`, `'freq'` | which Stage 2 runs; `'freq'` needs `order=3` |
| `precision` | `'complex64'` (default), `'complex128'` | spectra and receiver accumulation; complex64 agrees with complex128 to 4e-7 |
| `node_spectrum` | `'truncated'` (default), `'direct'` | see above |
| `resume` | `False` (default) | continue an interrupted `stage2='freq'` from its checkpoints |
| `backend` | `None` (plan), `'cpu'`, `'gpu'` | where the sum runs; `'gpu'` needs CuPy and `precision='complex64'` |
| `ruptures` | `None` (default) | `stage=2`, `stage2='freq'`: a list of `(FaultSource, writer)` summed in one pass (below) |

**Processes.** Every process owns a share of the receivers (dealt in turn by
receiver depth, so each gets its part of every depth) and sums **all** the
sources for them; there is no `Reduce`. The sources are taken by source depth:
the processes of one machine compute the node spectra of that depth once,
together, in shared memory, and then all read them. When a process has summed
every source for a receiver it transforms it back and sends it to rank 0, which
writes it on arrival, between its own sums. A slow machine only delays its own
receivers; the processes of one machine move from one source depth to the next
together.

**Memory.** Every process keeps the spectra of its own receivers,
`n_own × 3 × nf × 8` bytes in complex64 (16 in complex128), with
`n_own = nsta / processes` and `nf` the bins up to 1.4 × `freq_cut` (about
`1.4 freq_cut × N dt`): 88 MB per process for 8 179 receivers, 7 168 bins and
16 processes. Each machine also holds the spectra of the nodes of one source
depth once (`8 × nf × 8` bytes per node).

**Checkpoints and resume.** Every 5 % of the sources each process saves its
spectra to `<output>.ckpt/rank<NNNN>.npz` (`<output>` is the writer's file, or
the database name when the writer has none), one atomic file per process. If the
run stops, run the same Stage 2 again with `resume=True` and the same number of
processes: each process continues after its last checkpoint (it starts from the
first source if its file is missing or from another run), and the result is
the same as an uninterrupted run. The folder is removed when Stage 2 ends.

```python
model.run_inter(stage=2, h5_database_name=db, scheme="tensor", stage2="freq",
                writer=writer, **params)
# after an interruption, the same call with resume=True
```

The arrival times use `core.subtravn` (one call per source and receiver
depth); rebuild the core after updating.

**GPU.** `backend='gpu'` runs the same sum on an NVIDIA GPU through CuPy
([installation](installation.md#8-optional-gpu-backend-of-run_inter)). The
spectra of the process's own receivers live on the device, the node spectra of
one source depth (computed per machine as above) are uploaded once per depth,
the per-pair arrays of up to 256 sources go up in one transfer and one kernel
launch (a thread per receiver and frequency bin), the checkpoints are taken
from the device, and the inverse FFT of the finished receivers runs on the
device before they are written or sent to rank 0 as on the CPU. The result
equals the CPU path to 1.3e-7 of the peak (both complex64;
`precision='complex128'` is not available on the GPU). Device memory: the own
receiver spectra (`n_own × 3 × nf × 8` bytes, 1.4 GB for 8 179 receivers and
7 168 bins on one process) plus the node spectra of one source depth
(`8 × nf × 8` bytes per node) and about 0.9 GB of work area. When CuPy is
missing, no device is visible or the device has not enough free memory,
`run_inter` raises `RuntimeError` with the reason; with MPI every process uses
the device it sees (processes of one machine share it).

## Reading the output of Stage 1

```text
[Stage 1 tensor] 50/1792 levels, 5694 nodes, 79 s
...
[Stage 1 tensor] 172683 nodes stored (343224 computed, 6216 calls, 1792 levels), 10734.9 MB (zfp20), 2020 s
```

- *levels*: one per (receiver depth, source depth); progress is linear;
- *nodes stored* against *computed*: how many candidates the bisection kept;
- a **warning** means some cells could not meet `eps_v` with `dh_min`:

```text
[Stage 1 tensor] WARNING: 84 distance cells miss eps_v at their midpoint and cannot
be split below dh_min = 20.0 m (largest value error 173.3 %, tolerance 1.0 %).
```

| Largest value error | Meaning | Action |
|---|---|---|
| no warning | every tested cell met the tolerances | none |
| a few percent | tolerance slightly exceeded in a few cells | usually acceptable; check the DRM layer difference if in doubt |
| tens of percent or more | the interpolation failed there (near field) | reduce `dh_min` (e.g. 5 m) and rebuild the database; above 10 % `run_inter` raises (`on_unresolved='warn'` keeps going) |

## Accuracy rule

Three settings set the accuracy floor of the new engine, not `dh_min` alone:

1. **`freq_cut`**: the cut leaks into the band. The default is 2.5 × `f_err`
   (1.25 × was the old behaviour); below 2 × `f_err` `run_inter` prints one
   warning line and continues.
2. **`eps_v`**: 1e-3 by default.
3. **`dh_min`**: it matters in the near field only (below).

| Evidence | 1.25 × band | 2 × | 2.5 × | 5 × |
|---|---|---|---|---|
| FK core, cut vs uncut (sigma 2, nfft 1024) | 5.2e-3 | 1.7e-3 | 1.3e-3 | – |
| V7 box, `run()` with the cut vs the uncut `run()` (max over the peak) | 1.3e-2 | 7.1e-3 | 4.3e-3 | 5.0e-4 |
| V7, `run_inter` freq path (`eps_v` 1e-2, `dh_min` 40 m) vs the uncut `run()` | 1.5e-2 | – | 7e-3 | – |

The cut itself dominates the error on V7; `eps_v` and `dh_min` change it only
once the cut is at 5 × the band (time path: 9.1e-4 with `eps_v` 1e-3 and
`dh_min` 20 m). The price of a longer cut is Stage 1 time (the core runs to
1.4 × `freq_cut`: 2.2 × the time of 1.25 × on V7) and, with `stage2='freq'`,
the number of frequencies in Stage 2.

**Source inside the receiver domain** (a cube around a point source, such as the
1 km cube of 132 651 receivers every 20 m): use `dh_min` 1 m, `eps_v` 1e-4 and
`freq_cut` = `f_err` = 20, which gave 5e-5 against the exact `run()` at 60
receivers from 17 to 860 m; the coarse setting (10 Hz, 40 m, `eps_v` 1e-2)
left 0.1 to 0.8 of the peak within 150 m of the source. Receivers within two
cells of the source (35 m on the 20 m grid; 32 of 132 651) are an artefact and
are left out of statistics. This rule is not in the code.

**The rule at production scale.** A DRM box of 8 179 receivers and 32 768
subfaults (25 Hz band, `dt` 0.0025 s) computed with the defaults (`freq_cut`
62.5 Hz, `eps_v` 1e-3, `dh_min` 16 m) against the same box computed with
`freq_cut` 31.25 Hz (1.25 ×) and `eps_v` 1e-2, both low-passed at 25 Hz:
velocity 7.3e-4, acceleration 1.3e-3 (correlation 1.0000, peak ratios
0.999–1.001), displacement 8.4e-3 (median 5.9e-3, correlation 0.9996). The
old cut left about 1 % of the peak in the displacement inside the band. Without
the low-pass the acceleration differs by 0.45: that is the 31–87 Hz content the
old cut removed, 12 % of the acceleration energy of the new box (0.02 % of the
velocity energy). Compare boxes in the band of use.

**What `eps_v` 1e-3 buys at `dh_min` 16 m.** In that box the bisection keeps
99.6 % of the candidates (830 598 of 834 036) and reports 412 684 cells that
miss `eps_v`; the worst cell (1.9 %) is the same cell, to seven digits, as with
`eps_v` 1e-2, which leaves 249 cells. The tolerance is below what nodes 16 m
apart can certify. The core computes every candidate in both cases, so `eps_v`
changes what is stored (twice the database) and the Stage 2 sum, not the
Stage 1 time. A reduced test (96 subfaults, the same 8 179 receivers, one node
× 16 ranks, low-pass 25 Hz) separates the two settings:

| Setting | Stage 1 | Database | In band against `freq_cut` 62.5 / `eps_v` 1e-2 (velocity / acceleration / displacement) |
|---|---|---|---|
| `freq_cut` 62.5, `eps_v` 1e-2 | 903 s | 2.9 GB | – |
| `freq_cut` 62.5, `eps_v` 1e-3 (default) | 925 s | 5.5 GB | 4.3e-4 / 1.2e-3 / 1.0e-3 |
| `freq_cut` 31.25, `eps_v` 1e-2 | 230 s | 1.2 GB | 1.3e-4 / 1.9e-5 / 7.0e-3 |

The cut sets the Stage 1 cost (×4 from 31.25 to 62.5 Hz) and the displacement
error; `eps_v` moves velocity and acceleration by about 1e-3. Which of the two
`eps_v` values is closer to the exact engine is being measured. To meet
`eps_v` 1e-3 in every cell, `dh_min` has to be about 8 m (twice the
candidates).

## Checks of `run_inter`

- Stage 1 ends with the line "cells miss `eps_v`" (rank 0), repeated as the
  last line of `run_inter`; the counts `unresolved_cells` and
  `unresolved_max_error` are in the map file attributes (`stat_*`) and in the
  Stage 1 perf JSON.
- Stage 2 compares `dt`, `nfft`, `tb` and `tmax` with the database and raises
  `ValueError` if `dt`, `nfft` or `tb` differ or `tmax` is longer than the
  database's.

## The frequency cut in the band

`freq_cut` saves most of Stage 1 (frequencies above 1.4 × `freq_cut` are not
computed), but it is not exact inside the band. The core works on the damped
contour (ω − iσ) and multiplies every trace by exp(σt) after the inverse FFT;
that product spreads the content the cut removes into every band, as a
transient at the **start** of each trace, in the samples before the first
arrival. On one pair of the validation case V7 (10 Hz band, `sigma` 2,
`nfft` 1024) it is 5.2e-3 of the peak before the arrival and 2e-4 after it;
the motions of V7 differ from `run` without a cut by 1.7 % at most (0.8 %
median), and from `run` with the same cut by 2.6e-4. A taper that starts lower
(at the band edge) lowers that peak but moves the error into the top of the
band and compares worse with SW4, so the cosine taper from `freq_cut` stays.

The default is now 2.5 × `f_err`. The settings and their cost:

| Setting | Leak at the core (one V7 pair) | V7 vs `run` without a cut (median / max) | V1-V4 against SW4 | Stage 1 cost |
|---|---|---|---|---|
| `freq_cut` = 1.25 × band (the former default) | 5.2e-3 | 8.2e-3 / 1.7e-2 | peak ratio 0.982-0.995, lag up to 2 samples | 1 |
| `freq_cut` = 2 × band | 1.7e-3 | 3.0e-3 / 9.2e-3 | peak ratio 0.990-1.000, lag up to 1 sample | about 1.6 × the frequencies |
| `freq_cut` = 2.5 × band | 1.3e-3 | 2.8e-3 / 5.8e-3 | peak ratio 0.990-1.000, lag 0-1 | 2 × the frequencies |
| `sigma` 1 and `nfft` × 2 | 5e-4 to 1.2e-3 | not measured | not measured | 2 × |

The cost factors are the computed frequencies (1.4 × `freq_cut`); on the small
V1-V4 cases the whole `run_inter` took 1.27× (2 ×) and 1.46× (2.5 ×) longer.
The worst receiver correlation is not monotonic: in two LOH.1 cases with
receivers near the source depth it dips at 2 × band (0.83-0.89, against
0.91-0.97 at 1.25 ×) and is back at 2.5 × (0.92-0.97).

## How not to use it

- **Near field with the default `dh_min`.** A source in a slow shallow layer
  with receivers at a similar depth and less than ~1 km away needs nodes closer
  than $0.1 / (f_\text{max} \Delta p)$, with $\Delta p \approx 1/V_s - 1/V_p$
  of that layer (about 8 m at 20 Hz for $V_s$ = 0.75 km/s). Watch the warning.
- **A `freq_cut` below 2 × `f_err`.** The default is 2.5 ×; 1.25 × was the old
  behaviour and leaks about 1e-2 of the peak into the band.
- **A band above `freq_cut`.** Content above `freq_cut` is tapered and above
  1.4 × `freq_cut` it is zero. Do not use the output above the band of use,
  and expect a few 1e-3 of the peak inside it (see "The frequency cut in the
  band").
- **A coarser `dh0`.** Starting the bisection at 8 × `dh_min` lets cells with a
  large interior error pass (4.3 % instead of 0.9 % at 5–10 Hz in a 10 Hz
  band). Keep the default.
- **Interpolating the source depth** (`src_levels='interp'`). Above ~5 Hz the
  surface-reflected phases make it fail (10 % at 20 Hz with 80 m rows).
- **Mixing databases.** A database built with one `dt`, `nfft`, band,
  receiver set or set of source positions is only valid for that one, and
  databases built with two core versions must not be mixed (see the
  performance guide). Stage 2 needs the same source depths as Stage 1, within
  1e-6 km: a database written under numpy 1.x is read with the depths a numpy 2
  script computes (they differ by ~1e-7 km when derived from float32 data).

## Cost and size

A DRM box of 8 179 receivers driven by 32 768 point sources at 2.9–13 km
(1 792 source depth levels), on nodes of 16 cores:

| Setting | Stage | Time | Size / memory |
|---|---|---|---|
| 25 Hz band, `dt` 0.0025 s, current defaults (`freq_cut` 62.5, `eps_v` 1e-3, `dh_min` 16 m) | Stage 1 | 7 360 s on 4 nodes × 16 ranks (8.2 node·h) | database 257 GB (830 598 nodes, zfp20) |
| | Stage 2, `stage2='freq'` | 16 607 s on 1 node × 16 ranks (4.6 node·h) | `nf` 14 338 |
| 10 Hz band, `dt` 0.005 s, 64 MPI processes | Stage 1 | 34 min | database 10.7 GB (172 683 nodes); memory constant (~7 GB with 8 processes) |
| | Stage 2, `stage2='time'` | 38 min | `.h5drm` 7.7 GB; ~2.3 GB per process |

The same 25 Hz box with the previous core and `freq_cut` 31.25 Hz took 31.8
node·h in Stage 1 (62 GB) and 14.8 node·h in Stage 2 (time path, 4 nodes).
More measurements at this scale: [performance guide, section
13](performance.md#13-measured-at-production-scale).

Per stored Green's function: ~118 KB with `nfft` 65 536, dt 0.0025 s, 20 Hz,
zfp20 and decimation (2.4 MB without trimming, compression and decimation).
The `.h5drm` output does not depend on the method; for many ruptures it is the
largest part of the disk.

## Reference

- Method and validation: [Interpolated Green's functions](../background/gf_interpolation.md)
- Example: `examples/16_run_inter/`
- API: [`ShakerMaker.run_inter`](../api/shakermaker.md)
