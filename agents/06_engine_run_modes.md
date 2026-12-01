# Engine run modes — legacy `run()` vs. the OP pipeline (`gen_pairs`/`compute_gf`/`run_fast`/`run_nearest`)

**Deprecated:** `run_nearest`, `gen_pairs`, `compute_gf` and `run_fast` are scheduled for removal; use `run_inter(scheme='tensor')` for dense receiver sets and DRM boxes, `run()` for a few stations (B15, B18, P11 explain why slot reuse is unfit for DRM). They emit a `DeprecationWarning`.

## What this is

`ShakerMaker` offers two fundamentally different ways to turn a
`(CrustModel, FaultSource, StationList)` triple into seismograms:

1. **Legacy / direct — `run()`**: every (source, receiver) pair gets its own
   independent FK evaluation. Simple, no intermediate files, but cost grows
   with `nsources × nstations` even when many pairs are geometrically
   equivalent (same horizontal distance and depths, just translated).
2. **OP pipeline ("nearest method") — `gen_pairs` → `compute_gf` →
   `run_fast`, or the single-call wrapper `run_nearest(stage=...)`**: in a
   horizontally-layered crust, a Green's Function depends only on
   `(horizontal distance, source depth, receiver depth)`. The OP pipeline
   deduplicates (source, receiver) pairs that share those three numbers
   within a tolerance, computes each unique Green's Function exactly once,
   and reuses it for every pair that maps to the same "slot." This is what
   makes DRM boxes / surface grids with thousands to millions of receivers
   tractable.

Pick **legacy** for small models, debugging, and validation. Pick the **OP
pipeline** for anything with many receivers, anything you'll run on HPC/MPI,
or anything where you'll reuse the same Green's Functions across multiple
source realizations (e.g. FFSP ensembles — see `03_ffsp_source.md` §
"Ensemble eficiente").

## Source of truth

`shakermaker/shakermaker.py`:
- `run` — line 513
- `gen_pairs` (Stage 0) — line 724
- `compute_gf` (Stage 1) — line 1098
- `run_fast` (Stage 2) — line 1363
- `run_nearest` (orchestrator) — line 1767

## 1. Legacy: `run(...)`

```python
run(self, dt=0.05, nfft=4096, tb=1000, smth=1, sigma=2, taper=0.9, wc1=1,
    wc2=2, pmin=0, pmax=1, dk=0.3, nx=1, kc=15.0, writer=None,
    verbose=False, debugMPI=False, tmin=0.0, tmax=100, showProgress=True,
    writer_mode='progressive')
```

Every (source, receiver) pair is computed independently — "useful for
debugging and validating results against the OP pipeline," per its own
docstring. No HDF5 Green's-Function database is created; results go
straight to each `Station`'s in-memory response (retrievable via
`station.get_response()`) and, optionally, to a `writer`.

Key parameters (shared with every run tier below):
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

**Never call `run()` directly on Windows-thread-unsafe stacks** — it
self-relaunches in a 64 MB-stack thread automatically on `win32` for large
`nfft`; see `11_mpi_and_hpc.md`.

## 2. The OP pipeline — three explicit stages

### Stage 0 — `gen_pairs(h5_database_name, delta_h=0.04, delta_v_rec=0.002, delta_v_src=0.2, npairs_max=200000, showProgress=True)`

Scans every (station, source) pair, groups geometrically-equivalent ones
into "slots" within the given tolerances, and writes the flat index
`pair_to_slot[i_station*nsources + i_psource] = k` to
`<h5_database_name>` (root name — becomes `<root>_map.h5`).

- `delta_h` — horizontal distance tolerance (**km**) for grouping pairs
  into the same slot.
- `delta_v_rec` — receiver depth tolerance (km).
- `delta_v_src` — source depth tolerance (km).
- `npairs_max` — kept for API compatibility; **not used internally**.

Algorithm: pairs visited in canonical order; each joins the covering slot
with the smallest L1 distance (lowest index on ties) or opens a new one, so
the decisions are sequential. By default (Numba installed) rank 0 does it
alone: candidate slots come from a hash table over cells slightly larger
than the tolerances (cost linear in the number of pairs), the geometry is
computed one block of stations at a time (~4 bytes per pair in memory), and
the other ranks wait at a `Barrier`. Numba is required. Measured
on a DRM box of 8179 receivers x 32768 subfaults (2.7e8 pairs, 14k-57k
slots): 3-4.5 min and 1.7 GB in one process, against 30-55 min with the
legacy path on 10 nodes. This is cheap enough to run alone just to
inspect the dedup ratio before spending any real FK compute — see
`examples/06_nearest_method/notebooks/nearest_explained.ipynb`.

Writes to `<root>_map.h5`: `/pairs_to_compute` (n_slots,2),
`/dh_of_pairs`, `/dv_of_pairs`, `/zrec_of_pairs`, `/zsrc_of_pairs`
(n_slots,), `/pair_to_slot` (nsta*nsrc,), `/delta_h`, `/delta_v_rec`,
`/delta_v_src`, `/nstations`, `/nsources`.

**Picking tolerances**: tighter tolerances (smaller `delta_h` etc.) mean
less reuse (more unique slots, closer to legacy-run cost) but more
geometric fidelity; looser tolerances mean more reuse (faster) at the cost
of approximating nearby pairs with one shared Green's Function. There is no
universal default — size them to your problem: `examples/08_drm/drm_loh1.py`
uses `delta_h=40m, delta_v_rec=5m, delta_v_src=200m` (defined via
`_m = 0.001` km-per-metre) for a benchmark-accuracy DRM box. **A tolerance
many orders of magnitude smaller than your coordinate precision (e.g.
`1e-15` km) is not "extra safe" — it effectively disables reuse and can
signal a units bug; verify the arithmetic before trusting it.**

### Stage 1 — `compute_gf(h5_database_name, dt=0.05, nfft=4096, tb=1000, smth=1, sigma=2, taper=0.9, wc1=1, wc2=2, pmin=0, pmax=1, dk=0.3, nx=1, kc=15.0, verbose=False, debugMPI=False, showProgress=True)`

Computes the FK kernel (`tdata`) for every unique slot from Stage 0.
MPI-parallel: rank 0 coordinates and writes, worker ranks compute and send.
Appends `/tdata_dict` to `<root>_gf.h5` (a **second** file, sibling to
`<root>_map.h5` — read Stage 0's map first). Same FK parameters as `run()`.

### Stage 2 — `run_fast(h5_database_name, dt=..., ..., writer=None, writer_mode='progressive', tmin=0., tmax=100, ...)`

For each (station, source) pair, looks up the precomputed `tdata` via the
`pair_to_slot` index (O(1), no FK integration), convolves with each
source's STF, and accumulates the station response. **Requires
`/pair_to_slot` to already exist** in the database (written by Stage 0).

MPI: single unified pass — every rank iterates all stations in canonical
order; owner of station `i` is `i % nprocs`; each station is computed,
sent/received, written, and cleared immediately (O(1) RAM per rank
regardless of station count). See `11_mpi_and_hpc.md` for the historical
hang bug this loop's error handling was hardened against.

Batched path (default when `nprocs >= 4` and `nstations >= 8 * nprocs`, and
neither the source split nor `SM_S2_GROUP=1` applies): rank 0 computes
nothing and only receives and writes; ranks 1..P-1 compute blocks of
contiguous stations (`bsz` from the record length: about 4 MB per message,
at least 4 blocks per worker, number of blocks below `MPI_TAG_UB`) and send
one pickled message per block with `isend`, tag = block id, up to 4 in
flight. Rank 0 receives with `MPI.ANY_SOURCE`/`MPI.ANY_TAG` in arrival order
and passes the stations to the writer in that order (the block writers sort
within their buffer). `SM_S2_BATCH=0` forces the per-station loop above.
Output is bit-identical to the per-station loop and to one rank (checked in
`tests/engine/mpi_engine_contract.py`, section 13). Every rank also caches
the `/tdata` slots it reads, up to 30 % of the available RAM (`psutil`,
2 GB assumed without it) split over the ranks. Measured: 132 651 receivers
x 250 samples, one source, 10 ranks, 339.5 s -> 18.7-19.6 s (with the block
writers of `07_writers_persistence.md`).

`SM_S2_GROUP=1` replaces that loop with the grouped Stage 2
(`_stage2_grouped`): the slot components are convolved once per
(source, slot, pair time step) and each receiver of the group applies its own
mechanism-azimuth coefficients and integer shift, only on the samples
`add_to_response` keeps. Receivers go in chunks (`SM_S2_CHUNK`, or
`SM_S2_CHUNK_MB` of buffers per rank, default 1024 MB); each rank owns slots
balanced by pair count and one Reduce per chunk sums the responses on rank 0.
It is the per-pair arithmetic in float64 and in another order: the motions
differ from the default loop only by that loop's single-precision round-off
(~1e-5 of the peak), with identical time grids. Gains measured: 6.8x on 64
DRM receivers, 2.4-3.1x with one receiver, ~9x fewer node-hours on a DRM box
of 8179 receivers. Off by default for that reason; it needs no new database.

### The orchestrator — `run_nearest(stage='all', h5_database_name=None, ...)`

Single entry point that runs stage `0`, `1`, `2`, `'0_1'` (0 then 1), or
`'all'` (0, 1, and 2) in one call — accepts the union of Stage 0's and
Stage 2's parameters. `h5_database_name` is **required**. This is the
recommended entry point for most scripts; call the stages **separately**
(via `gen_pairs`/`compute_gf`/`run_fast` directly, or `stage='0_1'` then
`stage=2`) when you're on HPC and want Stage 1-2 (the MPI-heavy,
compute-bound stages) scheduled with different resources than Stage 0, or
when — as with an FFSP realization ensemble — you want to compute Stage 0-1
**once** and re-run only Stage 2 per realization (see `03_ffsp_source.md`).

```python
model.check_parameters(dt=dt, nfft=nfft, dk=dk, tb=tb, tmax=tmax)  # always first
model.run_nearest(stage='all', h5_database_name='sim_001.h5',
                   dt=dt, nfft=nfft, tb=tb, dk=dk, tmax=tmax,
                   writer=my_writer, writer_mode='progressive')
```
Produces `sim_001_map.h5` + `sim_001_gf.h5` — pass the **root**, not either
suffixed filename. Launch with `mpiexec -n N python script.py` for
Stage 1-2 to actually parallelize (see `11_mpi_and_hpc.md`).

## 2b. Interpolated Green's functions — `run_inter(scheme='tensor')`

The OP pipeline reuses one Green's function per slot. That is fine for
sparse stations but not for a **DRM box**: neighbouring nodes in one slot get
identical traces and the trace jumps at slot edges, and the DRM turns the
difference between its two layers into effective forces (spurious
high-frequency input). `run_inter` keeps the three-stage idea but computes
receiver and source depths exactly and interpolates the horizontal distance
(4-point Lagrange weights in reduced time, nodes chosen by bisection), with a
streamed Stage 1, a compressed and decimated database, an optional frequency
cut in the FK core (`freq_cut`) and a per-receiver Stage 2 kernel.

```python
model.run_inter(stage='all', h5_database_name=db, scheme='tensor',
                f_err=20.0, freq_cut=25.0, dh_min=0.020,
                dt=0.0025, nfft=65536, tb=800, dk=0.1, kc=30, tmin=0.0, tmax=65.5,
                writer=DRMHDF5StationListWriter("box.h5drm"), writer_mode='progressive')
```

Full reference, parameters by band, the near-field limit and the Stage 1
warning: `13_run_inter.md`.

**Placement changed in every Stage 2 path.** `run_fast`/`run_nearest`
Stage 2 and `run_inter` add each contribution at its real time, fraction of
a sample included (`station.add_shifted`, 4 Lagrange taps); a contribution
on the output grid is added exactly as before. Results are not bit-identical
with runs made before this change.

## Gotchas

- **`nfft` must be a power of 2** in every tier — `check_parameters`
  (`05_check_parameters.md`) flags this as a hard error if violated.
- **Always pass the database root name**, not `<root>_map.h5` or
  `<root>_gf.h5` explicitly, to `gen_pairs`/`compute_gf`/`run_fast`/
  `run_nearest` — they append the suffixes themselves.
- **Databases from before and after the matrix-form FK sum differ** (by up to
  about 1e-5 of the peak; `subfk.f` sums over wavenumber as a matrix product,
  see `docs/web/guides/performance.md`, "Sum over wavenumber as a matrix
  product"). This holds for `compute_gf` (`run_nearest`) and `run_inter`
  alike: do not mix databases built with the two cores in one campaign.
- **Stage 2 needs Stage 0's `/pair_to_slot`** to already exist in the
  `_map.h5` file — running `run_fast`/`run_nearest(stage=2)` cold, without
  ever running Stage 0, will fail.
- **Stage 0 needs Numba** (`pip install numba`); without it `gen_pairs` raises
  `ImportError`.
- **Stage 0 needs one process.** Running it inside a many-node `stage='all'`
  job only keeps those nodes waiting for a few minutes; a separate
  `stage=0` job on one node is enough (several stations' maps fit at once).
- **`writer_mode='progressive'` is the default and the right choice for
  large campaigns** — `'legacy'` mode buffers every station in memory
  before writing, which defeats the whole point of O(1)-RAM staged
  processing on a big DRM box or surface grid.
- **A `_m`-style tolerance constant many orders of magnitude smaller than
  your coordinate precision is a red flag, not a safety margin** — see the
  Stage 0 tolerance note above; an extra unintended `/1e12` factor once
  collapsed `delta_h` to `~1e-15` km in two example scripts (removed).

## Combines with

- `05_check_parameters.md` — always run first, with the exact same
  `dt/nfft/dk/tb/tmax` you're about to pass to whichever tier you picked.
- `04_receivers.md` — any receiver type (`Station`, `DRMBox`, `SurfaceGrid`,
  `PointCloudDRMReceiver`) works with either tier; the OP pipeline is what
  makes the DRM/SurfaceGrid receiver types practical at real scale.
- `07_writers_persistence.md` — `writer`/`writer_mode` are shared parameters
  across `run()`, `run_fast()`, and `run_nearest()`.
- `03_ffsp_source.md` — the "ensemble efficient" pattern (Stage 0-1 once,
  Stage 2 per realization) is the main reason to use the OP pipeline
  explicitly staged rather than via `run_nearest(stage='all')`.
- `11_mpi_and_hpc.md` — which stages are MPI-parallel, how to launch, and
  the historical Stage 2 hang bug and its fix.
- `RECIPES.md` — worked minimal templates for each receiver × run-tier
  combination.

## See also

- `examples/05_engine_direct/` — legacy `run()` walkthrough.
- `examples/06_nearest_method/` — `run_nearest(stage='all')` vs. explicit
  `stage_by_stage.py`, plus the
  `nearest_explained.ipynb` visual proof of Stage-0 dedup.
- `examples/08_drm/drm_loh1.py` — full OP pipeline against a real `DRMBox`.
