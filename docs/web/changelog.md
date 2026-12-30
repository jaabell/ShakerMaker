# Changelog

## Unreleased

**Run profiler (opt-in).** With `SM_PROFILE=on` every `run()` and
`run_inter()` ends with a profile: the phase tree (wall time, share,
`max/mean` over the ranks, seconds per Green's function, per pair and per
receiver, peak RSS, the planner's estimate next to the measured time) printed
by rank 0 and appended as one group per run to `<output>.smprof.h5`;
`python -m shakermaker profile show|diff|list` reads it. Off by default;
results are unchanged either way. The
`SM_PERF_JSON` files take the stage names of the tree (`stage1_gf_rank*.json`,
`stage2_time_rank*.json`; before `stage01_tensor_*`, `stage2_tensor_*`). See
[The run profiler](guides/performance.md#14-the-run-profiler).

**Two engines remain.**

- `ShakerMaker.run()`: every (source, receiver) pair computed on its own by
  the FK core; the exact reference. Use it for a few stations, debugging and
  validation.
- `ShakerMaker.run_inter(scheme='tensor')`: a Green's function database on a
  tensor grid (source-depth levels × distances per receiver depth),
  interpolated in distance; Stage 2 in time (`stage2='time'`) or in frequency
  (`stage2='freq'`, CPU or GPU). Use it for DRM boxes, dense receiver sets and
  finite faults with many subfaults. See the [run_inter guide](guides/run_inter.md).

**Removed.**

- `run_nearest` and its stages `gen_pairs`, `compute_gf` and `run_fast`,
  together with the pair-to-slot database (`<root>_map.h5` with
  `/pair_to_slot`, `/pairs_to_compute`, and `/tdata` in `<root>_gf.h5`).
  Reusing one Green's function per slot leaves a staircase across a DRM box;
  `run_inter` replaces it. To port a script: `delta_h` → `dh_min`, the band
  of use → `f_err` with `freq_cut = 2.5 * f_err`; receiver depths stay exact
  by default (`delta_v_rec` 1e-5 km).
- The `grid` scheme of `run_inter`: `scheme` accepts only `'tensor'`
  (`ValueError` otherwise).
- The environment variables `SM_S2_*`, `SM_GF_*`, `SM_S0_LEGACY` and
  `SHAKERMAKER_PERF_STATS_DEBUG`; each one and its replacement are listed in
  [Removed engines and variables](guides/performance.md#11-removed-engines-and-variables).
- `examples/06_nearest_method/` (examples 05 and 16 show the two engines).

**Package layout.** `shakermaker/shakermaker.py` (3 689 lines before, about 1 000
now) keeps the `ShakerMaker` facade and the MPI state of the package; the
engine is split into modules. `from shakermaker import ShakerMaker` and
`from shakermaker.shakermaker import ShakerMaker` are unchanged.

| Module | Content |
|---|---|
| `shakermaker/shakermaker.py` | `ShakerMaker` (`run`, `run_inter`, `check_parameters`, exporters, MPI helpers) and `comm`, `rank`, `nprocs`, `use_mpi`, `MPI` |
| `shakermaker/core_calls.py` | calls into the FK core used by `run()` (`call_core`), first-arrival times, the 64 MB stack thread on Windows |
| `shakermaker/gf_database.py` | Stages 0 and 1 of `run_inter` (the database) |
| `shakermaker/stage2_time.py` | Stage 2 of `run_inter` in time |
| `shakermaker/stage2_freq.py` | Stage 2 of `run_inter` in frequency (CPU and GPU) |
| `shakermaker/planner.py` | resource plan of `run_inter` |
| `shakermaker/perf.py` | performance counters (`SM_PERF_JSON`, `SM_NODE_MONITOR`) |
| `shakermaker/profiler.py` | the run profiler: phase tree and `<output>.smprof.h5` record of every run |

The module `shakermaker/run_inter_tensor.py` is now
`gf_database.py` and `stage2_time.py`.

**Results change** (rebuild the databases of a campaign; do not mix them with older ones).

- The FK core sums over wavenumber as a matrix product per chunk of frequencies (2.9-3.1x faster
  `subfk`); within about 1e-5 of the peak of the previous core, not bit-identical.
- `run_inter`: `freq_cut` defaults to `2.5 * f_err` (was no cut; the old recommendation,
  1.25 times the band, leaks about 1e-2 of the peak into the band on the V7 box, 2.5 times
  4e-3); a value below `2 * f_err` prints a warning, `freq_cut=0` keeps the uncut run.
  `eps_v` defaults to `1e-3` (was `1e-2`).
- `Discrete` includes the end point of its function: an STF whose last sample is not zero no
  longer loses it (`run()` outputs change for such STFs).
- Stage 2 in time samples the STF and the time grid with `dt`, as the frequency path does, and
  `run()`, `stage2='time'` and `stage2='freq'` resample the STF with one function,
  `resample_stf`. V7 against `run()` with the same cut is below 1e-3 on both Stage 2 paths
  (the frequency path was 3.4e-3).

**Added.**

- `run_inter(on_unresolved='raise')` (or `'warn'`): distance cells that miss `eps_v` at
  `dh_min` with a largest value error above 10 % raise `ValueError` after Stage 1;
  `unresolved_cells` and `unresolved_max_error` go to the Stage 1 perf JSON.
- The database stores `nfft` and `tb`; Stage 2 raises `ValueError` when `dt`, `nfft` or `tb`
  differ from the database or `tmax` is longer than the database's.
- Stage 2 in frequency (`stage2='freq'`, CPU or GPU, every process owning a share of the
  receivers, checkpoints and `resume`), several ruptures in one pass (`ruptures=`), and the
  resource plan (`resources=`, `shakermaker.toml`, `dry_run=True`).
- The validation suite `validation/` (V1-V7 against stored SW4 solutions and `run()`), and
  `tools/dev/accept.sh`, one-command acceptance.

**Build.** One pinned stack on Linux, Windows and the cluster, `requirements-dev.txt`
(numpy 2.2.6, scipy 1.15.3, meson, ninja; Python 3.10 to 3.12). Both Fortran extensions are
built with f2py's meson backend (`numpy.distutils` is no longer used), and importing
ShakerMaker raises a clear `ImportError` when an extension was built against another numpy.
See [Installation](guides/installation.md). numpy 2 keeps float32 arithmetic in float32
(NEP 50), so a script deriving source depths from float32 data gets values ~1e-7 km from
those of numpy 1.x; Stage 2 matches source depths to the stored levels within 1e-6 km, and
databases written under numpy 1.x stay readable.

**Measured.** The engine was measured at the scale of a production campaign (DRM boxes of
8 179 receivers and 32 768 subfaults at 25 Hz, full faults of 131 072 subfaults against
SW4): node-hours per box, scaling across nodes, Stage 1 and Stage 2 with the current
accuracy rule, full faults against SW4 and the speed on generated ruptures are in the
[performance guide, section 13](guides/performance.md#13-measured-at-production-scale);
the in-band accuracy of the rule and what `eps_v` 1e-3 buys at `dh_min` 16 m are in the
[`run_inter` guide](guides/run_inter.md#accuracy-rule).

**Topics** (branch numbers of the series of pull requests).

| PR | Change |
|---|---|
| 80 | Stage 2 writes the stations in batches |
| 81 | Linux development environment (`tools/dev/`) |
| 82 | Bessel table in the FK core |
| 83 | unused code paths removed |
| 84a-84d | Stage 2 in frequency: the path, receiver ownership, GPU backend, several ruptures |
| 85 | resource planner |
| 86 | two engines (`run`, `run_inter`), `shakermaker.py` split into modules |
| 87 | wavenumber sum as a matrix product |
| 88 | SW4 validation suite |
| 89 | guard test and documentation of the frequency-cut leak |
| 91, 93 | accuracy defaults (`freq_cut`, `eps_v`, `on_unresolved`), `Discrete` end point, Stage 2 database checks, the time path on `dt` |
| 92 | numpy and build toolchain |
| 94 | one STF resampling for the three paths, V7 against the same-cut `run()` |
