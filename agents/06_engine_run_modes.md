# Engine run modes — `run()` (exact, pair by pair) vs. `run_inter(scheme='tensor')` (interpolated database)

## What this is

`ShakerMaker` offers two ways to turn a `(CrustModel, FaultSource,
StationList)` triple into seismograms:

1. **Exact — `run()`**: every (source, receiver) pair gets its own
   independent FK evaluation. Simple, no intermediate files, the exact
   reference every other result is checked against, but cost grows with
   `nsources × nstations`.
2. **Interpolated — `run_inter(scheme='tensor')`**: in a horizontally-layered
   crust a Green's function depends only on `(horizontal distance, source
   depth, receiver depth)`. `run_inter` builds a Green's function database on
   a tensor grid (source-depth levels × distances per receiver depth),
   receiver and source depths exact, and interpolates the horizontal distance
   (4-point Lagrange weights in reduced time). Stage 2 sums the pairs in time
   (`stage2='time'`) or in frequency (`stage2='freq'`, CPU or GPU). This is
   what makes DRM boxes / surface grids with thousands of receivers and
   finite faults with thousands of subfaults tractable.

Pick **`run()`** for a few stations, debugging and validation. Pick
**`run_inter`** for DRM boxes, dense receiver sets, anything you'll run on
HPC/MPI, or anything where you'll reuse the same database across several
source realizations (e.g. FFSP ensembles — see `03_ffsp_source.md` §
"Ensemble eficiente").

## Source of truth

- `shakermaker/shakermaker.py` — `ShakerMaker.run` (line 312),
  `ShakerMaker.run_inter` (line 525).
- `shakermaker/core_calls.py` — `call_core` (line 99, one `core.subgreen`
  call per pair, used by `run()`), `_win_run` (line 26).
- `shakermaker/gf_database.py` — Stages 0 and 1 of `run_inter`
  (`stage01_tensor`, line 278).
- `shakermaker/stage2_time.py` — Stage 2 in time (`stage2_tensor`, line 126).
- `shakermaker/stage2_freq.py` — Stage 2 in frequency (`stage2_freq`).
- `shakermaker/planner.py` — the resource plan that picks Stage 2, the
  backend and the batch sizes.

Full reference of `run_inter`: `13_run_inter.md`.

## 1. Exact: `run(...)`

```python
run(self, dt=0.05, nfft=4096, tb=1000, smth=1, sigma=2, taper=0.9, wc1=1,
    wc2=2, pmin=0, pmax=1, dk=0.3, nx=1, kc=15.0, writer=None,
    verbose=False, debugMPI=False, tmin=0.0, tmax=100, showProgress=True,
    writer_mode='progressive')
```

Every (source, receiver) pair is computed independently — "the exact
reference: run_inter is validated against it," per its own docstring. No
HDF5 Green's-Function database is created; results go straight to each
`Station`'s in-memory response (retrievable via `station.get_response()`)
and, optionally, to a `writer`.

Key parameters (shared with `run_inter`):
- `dt` — simulation time step (s). Sets the usable frequency band.
- `nfft` — number of FFT time points (**must be a power of 2**).
- `dk` — wavenumber sample interval, in units of `pi/x` (0.1-0.4 typical).
  Coarser = faster but less resolved; see `05_check_parameters.md`.
- `tb` — number of samples of pre-arrival zero padding.
- `sigma` — damps the trace at rate `exp(-sigma*t)` to reduce wrap-around.
- `taper` — low-pass taper fraction (0-1); sets `f_max = (1-taper)*f_Nyq`.
- `pmin`/`pmax` — phase-velocity integration bounds, in `1/Vs`.
- `kc` — evanescent wavenumber cutoff (`kmax = kc/hs`); needs `kc > 10`.
- `nx` — number of distance ranges to compute (structural; always `1` in
  every example in this repo).
- `writer` — a `StationListWriter` instance (see `07_writers_persistence.md`)
  to persist output; if `None`, results only live in each `Station` object.
- `writer_mode` — `'progressive'` (default; writes/frees each station as it
  finishes, O(1) RAM) or `'legacy'` (accumulates everything in memory,
  flushes once at the end).
- `tmin`/`tmax` — output time window (s).

MPI: rank 0 receives and writes; ranks 1..P-1 compute pairs round-robin and
send them to rank 0 (`shakermaker.py:419-511`). N ranks give the same
output as one rank, bit for bit (`tests/engine/mpi_engine_contract.py`).

**Never call `run()` directly on Windows-thread-unsafe stacks** — it
self-relaunches in a 64 MB-stack thread automatically on `win32` for large
`nfft` (`shakermaker.py:372`, `core_calls._win_run`); see `11_mpi_and_hpc.md`.

```python
model.check_parameters(dt=dt, nfft=nfft, dk=dk, tb=tb, tmax=tmax)  # always first
model.run(dt=dt, nfft=nfft, tb=tb, dk=dk, tmax=tmax,
          writer=my_writer, writer_mode='progressive')
```

## 2. Interpolated: `run_inter(scheme='tensor')`

`run_inter` keeps a three-stage structure (Stages 0 and 1 build the
database, Stage 2 sums the pairs) but computes receiver and source depths
exactly and interpolates the horizontal distance (4-point Lagrange weights
in reduced time, nodes chosen by bisection), with a streamed Stage 1, a
compressed and decimated database, an optional frequency cut in the FK core
(`freq_cut`) and a per-receiver Stage 2 kernel. `scheme` accepts only
`'tensor'` (`ValueError` otherwise).

```python
model.check_parameters(dt=dt, nfft=nfft, dk=dk, tb=tb, tmax=tmax)  # always first
model.run_inter(stage='all', h5_database_name='gf/box', scheme='tensor',
                f_err=10.0, freq_cut=12.5, dh_min=0.040,
                dt=dt, nfft=nfft, tb=tb, dk=dk, tmin=0.0, tmax=tmax,
                writer=DRMHDF5StationListWriter("box.h5drm"), writer_mode='progressive')
```

- `stage` — `'all'`, `0`/`1` (database only; Stages 0 and 1 run together) or
  `2` (sum only, from an existing database).
- `h5_database_name` — **required**; root name, writes `<root>_map.h5` and
  `<root>_gf.h5` (the folder is created).
- `f_err` — band (Hz) where the interpolation error is controlled;
  `freq_cut` — the FK core stops at 1.4·`freq_cut`; `dh_min` — finest
  distance spacing (km). Values by band: `13_run_inter.md`.
- `delta_v_rec` — receivers closer in depth than this share a level
  (default 1e-5 km: every receiver depth exact).
- `stage2`, `backend`, `precision` — `None` lets the resource plan decide
  (`'freq'` when its spectra fit, else `'time'`; GPU only when usable).
- `ruptures`, `resume` — several ruptures in one Stage 2 pass, restart of an
  interrupted frequency Stage 2.

Launch with `mpirun -n N python script.py` to parallelize Stage 1 and
Stage 2 (see `11_mpi_and_hpc.md`). Full reference, parameters by band, the
near-field limit and the Stage 1 warning: `13_run_inter.md`.

**Placement.** `run_inter` adds each contribution at its real time, fraction
of a sample included (`station.add_shifted`, 4 Lagrange taps, or an exact
phase shift with `stage2='freq'`).

## Gotchas

- **`nfft` must be a power of 2** for both engines — `check_parameters`
  (`05_check_parameters.md`) flags this as a hard error if violated.
- **Always pass the database root name** to `run_inter`, not
  `<root>_map.h5` or `<root>_gf.h5` — it appends the suffixes itself.
- **Databases from before and after the matrix-form FK sum differ** (by up to
  about 1e-5 of the peak; `subfk.f` sums over wavenumber as a matrix product,
  see `docs/web/guides/performance.md`, "Sum over wavenumber as a matrix
  product"): do not mix databases built with the two cores in one campaign.
- **`stage=2` needs a database** built by `stage=0`/`1`/`'all'` with the same
  `dt`, `nfft`, band, receiver set and source positions (slip, mechanism,
  rupture times and STF may change).
- **`writer_mode='progressive'` is the default and the right choice for
  large campaigns** — `'legacy'` mode buffers every station in memory
  before writing, which defeats O(1)-RAM processing on a big DRM box or
  surface grid.
- **`run()` on a DRM box is exact but slow**: cost is one FK evaluation per
  pair. Use it as the reference on a small box, `run_inter` for production.

## Combines with

- `05_check_parameters.md` — always run first, with the exact same
  `dt/nfft/dk/tb/tmax` you're about to pass to whichever engine you picked.
- `04_receivers.md` — any receiver type (`Station`, `DRMBox`, `SurfaceGrid`,
  `PointCloudDRMReceiver`) works with either engine; `run_inter` is what
  makes the DRM/SurfaceGrid receiver types practical at real scale.
- `07_writers_persistence.md` — `writer`/`writer_mode` are shared parameters
  of `run()` and `run_inter()`.
- `03_ffsp_source.md` — the "ensemble efficient" pattern (database once,
  Stage 2 per realization, or all realizations in one pass with `ruptures=`).
- `11_mpi_and_hpc.md` — how each engine uses MPI and how to launch.
- `13_run_inter.md` — the full `run_inter` reference.
- `RECIPES.md` — worked minimal templates for each receiver × engine
  combination.

## See also

- `examples/05_engine_direct/` — `run()` walkthrough.
- `examples/16_run_inter/` — `run_inter` against `run()` on a DRM box.
- `examples/08_drm/drm_loh1.py` — `run_inter` against a real `DRMBox`.
