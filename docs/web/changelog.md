# Changelog

## 2.2.0

**Two engines remain.**

- `ShakerMaker.run()`: every (source, receiver) pair computed on its own by
  the FK core; the exact reference. Use it for a few stations, debugging and
  validation.
- `ShakerMaker.run_inter(scheme='tensor')`: a Green's function database on a
  tensor grid (source-depth levels × distances per receiver depth),
  interpolated in distance; Stage 2 in time (`stage2='time'`) or in frequency
  (`stage2='freq'`, CPU or GPU). Use it for DRM boxes, dense receiver sets and
  finite faults with many subfaults. See the [run_inter guide](guides/run_inter.md).

**Removed in 2.2.**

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
  [Removed in 2.2](guides/performance.md#11-removed-in-22).
- `examples/06_nearest_method/` (examples 05 and 16 show the two engines).

**Package layout.** `shakermaker/shakermaker.py` (3 689 lines in 2.1, 993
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

The module `shakermaker/run_inter_tensor.py` of 2.1 is now
`gf_database.py` and `stage2_time.py`.
