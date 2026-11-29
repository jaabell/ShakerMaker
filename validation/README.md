# Validation suite

Runs, without SW4, the seven validation cases of the engines that stay, `run` and `run_inter(scheme='tensor')`,
against stored SW4 solutions and against the exact engine, applies the thresholds of `cases.toml` and prints a
PASS / FAIL table. The guide `docs/web/guides/validation.md` explains what each case proves.

```bash
mpirun -n 4 python validation/run_case.py --tier fast     # V1-V4 and V7: minutes
mpirun -n 4 python validation/run_case.py --tier all      # adds V5 and V6, the finite-fault cases: about an hour
python validation/report.py --tier fast                   # table on screen, _output/validation_report.csv
tools/dev/accept.sh --validation                          # the fast cases after the acceptance run
tools/dev/accept.sh --validation-full                     # all of them
```

`run_case.py <case> [engine]` runs one case; the exit code of `report.py` is 1 on any `FAIL` or `NOT RUN`.
Python 3.10 reads `cases.toml` with `tomli` (already in the dev environment); 3.11 and later use `tomllib`.

## Files

| File | Role |
|---|---|
| `cases.toml` | media, FK parameters, engines, one entry per case (reference, receivers, band, engines, thresholds, expected run time) |
| `run_case.py` | runs a case with an engine and writes `_output/<case>_<engine>.npz` (`t`, `names`, `zen`, `wall_s`) |
| `compare.py` | the metrics and the threshold check |
| `exact_reference.py` | exact-shift reference of the tensor scheme (V7) |
| `report.py` | table and CSV |
| `data/` | trimmed references that do not come from the examples (see below) |

## Media

`loh1`: layer of 1 km (Vp 4.0, Vs 2.0 km/s, 2.6 g/cm3) over a half-space (6.0, 3.464, 2.7). `layered`: four layers (thickness km, Vp, Vs km/s, density g/cm3)
0.2 (1.32, 0.75, 2.40), 0.8 (2.75, 1.57, 2.50), 14.5 (5.50, 3.14, 2.50) and a half-space (7.00, 4.00, 2.67), Q = 1000 in every layer. Sources `p1`, `p2`, `p3` of a
medium are its point-source depths in `cases.toml`.

## Metrics

Per receiver and component, in the band of the case (0.1-2 Hz), after integrating the SW4 velocity (one ShakerMaker
moment unit is 1e15 N m, nothing is fitted):

- correlation with the best lag within 0.15 s, and that lag;
- peak ratio, ShakerMaker over SW4, absolute;
- first-arrival lag in samples: first sample above 20 % of the 3-component peak of the band-passed trace;
- DRM layer difference: normalised RMS of (outer - inner layer of the box) of the engine against the same difference
  of the exact engine, low-passed at the top of the band.

The table prints the median over the scored receivers (the minimum correlation is shown too); the thresholds apply to
the medians. Components with less than 5 % of the energy of the strongest one are not scored (nodal). Receivers closer
than `min_dz_km` to the source depth are listed but not scored (limitation L1 of the guide: the error of a receiver at the
source depth is confined to separations below 25 m).

V7 prints, per variant of `run_inter`, `max |difference| / peak` per trace after a low-pass at the band, median and
maximum over the traces, against `run` and against the exact-shift reference built from the database of that variant.

## Data

`examples/17_sw4_reference/data/` holds the SW4 solutions, the receivers, the faults and the stored exact engine
(`sm/*_exact.npz`) of the six reference cases; the suite reads them by relative path and copies nothing.

The R2 references (`v2_r2_half_km_ring`, `v4_r2_source_on_interface` and their `_loh1` twins) are in `validation/data/r2/`
(`ring_half_km`, `vertical_on_interface`, `*_loh1`, 1.7 MB in all; layout of the SW4 files of the examples: `t`, `names`, `vel`
(receivers, 3, samples) in m/s, north, east, down, plus `<name>_receivers.csv` with `name`, `north_km`, `east_km`, `depth_km`,
`group`). Their medium and source are in `cases.toml` (`layered` or `loh1`, source `p2` at 0.5 km or `p3` on the interface; the
twins use `sigma = 0.1` because their SW4 deck has a 10 Hz Gaussian). `v5_r4_box_rupture` needs `validation/data/r4/*.npz` (not in
the repository) and the FFSP file of a Mw 6.7 rupture (`results_rup_bl_1.h5`, not in the repository), whose path goes in the
environment variable `SM_R4_RUPTURE`; without them it prints `SKIP <case>: reference not present` or `SKIP <case>: SM_R4_RUPTURE
not set`. Its medium is `layered`; its receivers file is relative to the box centre given in `origin_km`.

A case that cannot run (a missing key, an exception) is reported `NOT RUN (<reason>)` by `run_case.py` (rank 0 prints the traceback
once and writes `_output/<case>_<engine>.notrun.txt`, which `report.py` shows) and the loop continues with the next case.

## Adding a case

Add a table to `cases.toml` with the reference, the receivers and a `select` regular expression on the receiver names,
the engines, and the thresholds; engines that cannot run for the case go in `[cases.<case>.skip]` with the reason.
