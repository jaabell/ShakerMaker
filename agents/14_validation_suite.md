# `validation/` — the validation suite (SW4 and the exact engine)

## What this is

`validation/` runs seven fixed cases (V1-V7) for the two engines that stay, `ShakerMaker.run()` and
`run_inter(scheme='tensor')`, compares them with stored SW4 solutions and with the exact engine, applies the thresholds of
`validation/cases.toml` and prints a PASS / FAIL table. **SW4 is never run**: its solutions are in
`examples/17_sw4_reference/data/`. Run it after any change to the FK core, to Stage 1 or to Stage 2 of `run_inter`.
User guide: `docs/web/guides/validation.md`; layout and metrics: `validation/README.md`.

## Entry points

| Command | What it does |
|---|---|
| `python validation/run_case.py <case> [engine]` | runs one case (all its engines when none is given) and writes `validation/_output/<case>_<engine>.npz` |
| `mpirun -n 4 python validation/run_case.py --tier fast` | the fast cases (V1-V4, V7), minutes |
| `mpirun -n 4 python validation/run_case.py --tier all` | adds the slow ones (V5, V6: finite faults and buried boxes), about an hour |
| `python validation/report.py --tier fast\|slow\|all [--csv path]` | table on screen and `_output/validation_report.csv`; exit code 1 on any `FAIL` or `NOT RUN` |
| `tools/dev/accept.sh --validation` / `--validation-full` | the fast / all cases after the acceptance run |

Every MPI rank runs the same loop; rank 0 writes the files. Run `report.py` from the repository root or from `validation/`
(it imports `compare.py` next to it).

## `cases.toml`

`[compare]` (comparison step `dt`, `max_lag_s` 0.15, `onset_fraction` 0.20, `nodal_fraction`), `[fk]` (core parameters of the
SW4 cases), `[media.*]` (layers `[thickness km, vp, vs, rho]`, Gaussian `sigma`, `tmax`, `source_depth_km`), `[engines.*]`
(`method = "run" | "run_inter"` and every other key is passed to `run_inter`; `needs_parameter` skips the engine when
`run_inter` lacks that argument), `[cases.<name>]`:

| Key | Meaning |
|---|---|
| `why` | one line: what the case checks and why it matters |
| `kind` | `"sw4"` (against a stored SW4 solution) or `"interp"` (V7, interpolation method on a small DRM box) |
| `tier` | `"fast"` or `"slow"` |
| `medium`, `source`, `data` | the reference is `<data>/sw4/<medium>_<source>.npz`, receivers `<data>/receivers_<medium>.csv` (`p1` deep point, `p2` point at 0.5 km, `f1` 256-subfault fault) |
| `reference`, `receivers` | explicit paths instead of the three above (the trimmed references of `validation/data/`) |
| `tmax`, `sigma`, `origin_km`, `fk`, `inter`, `rupture_env` | per case: window length (default the medium's), Gaussian width, offset added to the receivers file, FK and `run_inter` arguments that override the common ones, environment variable holding the path of the FFSP rupture (cluster-only V5-R4) |
| `select`, `min_dz_km` | regular expression on receiver names; receivers closer than `min_dz_km` to the source depth are listed, not scored |
| `band`, `engines`, `exact`, `skip` | band in Hz, engines to run, stored exact-engine result for the DRM layer difference, `{engine = "reason"}` |
| `thresholds`, `thresholds_engine.<engine>` | `cc_min`, `peak_min`, `peak_max`, `lag_max_samples`, `drm_layer_nrms_max`, `exact_max_rel`, `run_max_rel` (the engine table overrides) |

A case whose reference file is missing prints `SKIP <case>: reference not present`, one whose `rupture_env` variable is unset prints `SKIP <case>: <VAR> not set`; neither is run. A case that raises (or lacks a key such as `medium`) is reported `NOT RUN (<reason>)` and the loop continues. Python 3.10 reads the file with
`tomli` (in the dev environment); 3.11 and later with `tomllib`.

## What the metrics mean

Median over the scored receivers and components of: correlation with the best lag within 0.15 s, peak ratio (absolute, nothing
fitted; one ShakerMaker moment unit is 1e15 N m), first-arrival lag in samples (20 % of the band-passed peak), and the DRM layer
difference (normalised RMS of outer minus inner layer against the exact engine). V7: `max |difference| / peak` per trace after a
brick-wall low-pass at `band_hz`, maximum over traces, against `run_cut` (`run()` with the case's FK cut; `run_max_rel`) and
against `exact_reference.py` (the same Stage 2 sum with every pair placed by an exact phase shift); the difference to the uncut
`run()` is the leak of the cut and goes to the CSV as `uncut_med` / `uncut_max`, not scored.

## Gotchas

- V5 never runs `run` (256 subfaults take hours); the exact engine is the stored `sm/*_exact.npz`.
- `run()`, `stage2='time'` and `stage2='freq'` resample the source time function with one `resample_stf`; both Stage 2 paths use
  the nominal `dt` (PR93/PR94). The freq variants are skipped when `run_inter` has no `stage2` argument.
- `run_inter` carries precursor ringing of the sharp `freq_cut` (5-20 % of the peak), hence the 20 % first-arrival threshold.
- The old V7 finding (1.7 % against `run`, independent of `eps_v`, `decimate` and `dh_min`) was the leak of the cut plus the dropped
  last sample of `Discrete`: against `run_cut` every variant is at 2.5e-4 since the end-point fix (PR93) and one STF resampling
  (PR94); `run_max_rel` is 5.1e-4.
- Receivers at the depth of a source (L1) are not scored in V4; the limitations L1-L11 are summarised in `docs/web/guides/validation.md`.
- Outputs go to `validation/_output/` (git-ignored); the Green's function databases of `run_inter` too. Keep them off a RAM `/tmp`.

## Minimal runnable example (seconds)

```bash
cd <repository>
python validation/run_case.py v1_loh1_deep_source run_inter     # 24 receivers, ~3 s on 1 process
python validation/report.py --tier fast | grep v1_loh1          # PASS; the other cases print NOT RUN
```

## See also

`13_run_inter.md` (the engine under test), `11_mpi_and_hpc.md` (Linux development environment, `accept.sh`), `09_sw4_export.md`
(how the SW4 inputs are made), `examples/17_sw4_reference/README.md` and `examples/18_sw4_engines/README.md` (the stored references).
