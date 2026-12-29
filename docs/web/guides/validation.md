# Validation against SW4 and against the exact engine

The `validation/` folder runs a fixed set of cases for the two engines that stay, `run()` and
`run_inter(scheme='tensor')`, compares them with stored SW4 solutions and with the exact engine, applies the
thresholds of `validation/cases.toml` and prints a PASS / FAIL table. SW4 is never run: its results are stored in
`examples/17_sw4_reference/data/`.

```bash
mpirun -n 4 python validation/run_case.py --tier fast     # minutes
python validation/report.py --tier fast
tools/dev/accept.sh --validation                          # after the acceptance run
tools/dev/accept.sh --validation-full                     # adds the finite-fault cases: about an hour
```

## What each case proves

| Case | What it proves | Engines |
|---|---|---|
| V1 deep point source, receivers at 4 and 8 km | absolute phase and amplitude | `run`, `run_inter` |
| V2 receivers at 1 km (and 0.5 km when its reference is present) | near field: `kc`, `dh_min` | `run`, `run_inter` |
| V3 point source at 0.5 km | reflected phases, ghost sources of the wavenumber integration | `run`, `run_inter` |
| V4 verticals around the source depth and under the source | error confined to receivers within 25 m of the source depth; receivers under the source (the inverted branch) | `run`, `run_inter` |
| V5 receivers buried in a DRM box under a finite fault | coherence of the two layers of the box, amplitude and phase at depth | `run_inter` |
| V6 finite fault with real rupture times | sum of subfaults, radiation, patch size | `run_inter` |
| V7 interpolation method of `run_inter` | distance interpolation, decimated base, frequency cut and time placement | variants of `run_inter` |

V1-V4 are run in two media, a layer over a half-space and a layered crust with soft layers near the surface; V5 and V6
in both with a 4 x 4 km fault of 256 subfaults.

## How to read the table

```
case                      engine     n  cc med  cc min   peak  lag    drm  vs exact   vs run  wall s  status
```

- `cc med`, `cc min`: correlation with SW4 (best lag within 0.15 s), median and minimum over receivers and components.
- `peak`: median peak ratio ShakerMaker / SW4, absolute amplitude, nothing fitted.
- `lag`: median first-arrival lag in samples.
- `drm`: median normalised RMS of the difference between the two layers of the box against the same difference of the
  exact engine (a layer difference is what a DRM box turns into effective forces).
- `vs exact`, `vs run` (V7): maximum over the traces of `max |difference| / peak`, low-passed at the band.
- `SKIP`: the reference is not present, the engine is not run for that case, or the option does not exist yet.
- `REF`: the reference engine of V7, nothing to check.

The thresholds are in `cases.toml`, per case; `PASS` needs every one of them. Receivers within 25 m of the source depth
are listed (`n_excluded` in the CSV) but not scored in V4.

## Full-fault validation against SW4

Beyond the fixed cases, the current engine was checked on complete faults, every subfault included,
against the previous engine and against SW4 (see the [performance guide, section
13](performance.md#13-measured-at-production-scale) for the cost):

- **Two sites with a stored SW4 solution**, 131 072 subfaults each: 557 receivers, 5 Hz band, a crust of
  16 layers; and 932 receivers, 7 layers, `nfft` 8 192. The new engine against SW4 equals the previous engine
  against SW4 to the fourth decimal in every band (0.1–5 Hz median correlation 0.9994 and 0.9997); new
  against old: correlation 1.0000, peak ratios within 3e-4. The few low correlations against SW4 are the
  same in both engines and come from receivers within 25 m of a source depth (limitation L1).
- **Six faults from published inversions** (Whittier Narrows 1987, Parkfield 2004, Tottori 2000, Loma
  Prieta 1989, Hector Mine 1999, Ridgecrest 2019), five stations each, 0.1–1 Hz, on Linux and on Windows:
  correlation with the previous engine 0.996 or better, zero lag, and the simulated peak ground velocity
  against the records within 1 % of the previous engine's (two exceptions: a near-zero component, and one
  trace where the exercise's Butterworth filter passes energy above 3 Hz that the previous output carries;
  with a sharp filter its peaks agree); 3–10× faster on Linux and 4–23× on Windows.
- **Northridge 1994 with the published source** (9 925 point sources, 39 stations, 3 Hz): the three
  engines (previous, time and frequency paths) agree to three decimals and give the published agreement with
  SW4 (correlation 0.995 at 0.1–0.25 Hz, peak ratio 0.97).

## Known limitations

Summary of the limitations of `run_inter`. They explain some thresholds and the receivers that V4 does
not score.

Errors of the result:

| # | Situation | What happens |
|---|---|---|
| L1 | Receiver within about 25 m of the depth of a source or subfault, at any horizontal distance | spurious pulse before the P wave, long-period drift, peaks up to 8 times; `run_inter` warns about cells it cannot resolve; keep at least 25 m of separation |
| L2 | Coarse `dk` with shallow sources | false arrivals (ghost sources) inside the window; use `dk` 0.025 |
| L3 | Content above `freq_cut` | the core does not compute above 1.4 `freq_cut`, with a taper between the two; the default is 2.5 times `f_err` (warning below 2 times) |
| L4 | Very close pairs in the horizontal (near field) | the distance grid cannot resolve the Green's function between nodes of `dh_min`; lower `dh_min` where the warning asks |

Conventions: L5, a source within 1 mm of an interface takes the material below it (from 1 m, each source is in its real
layer and matches SW4); L6, the dispersion of Q is anchored at 1 Hz, so anchor the reference the same way when comparing.

Limits of the method: L7, no topography (flat layers); L8, no basins or lateral variations; L9, a window `nfft * dt`
shorter than `tmax` cuts or wraps the tail.

When the reference is the one that fails: L10, SW4 with thin soft layers puts the effective interface half a cell
deeper, so ShakerMaker lags by 50-140 ms that grow with distance; L11, SW4 within one or two cells of a point source
smooths the source: the shape matches, the peaks do not. SW4 is elastic and ShakerMaker uses Q = 1000. No SW4 reference
exists above 2 Hz in these cases, which is why V7 compares `run_inter` with `run` and with an exact-shift reference there.

## Thresholds that are not the default

- **V4 on the layered interface (`v4_r2_source_on_interface`) has no peak bound.** With the point source exactly on the first interface
  of the `layered` crust (rigidity 1.35 to 6.2 GPa), `run` (one exact FK call per pair) and `run_inter` give the same peak ratio
  ShakerMaker/SW4 to three digits (median 1.255 and 1.256, 105 receivers), as a step at the source depth: 0.56 to 0.59 above it and 1.19
  to 1.32 below. The engine does not set that amplitude, so only the phase is enforced: correlation 0.97 (measured 0.993) and the
  first-arrival lag (1 sample). The same geometry in `loh1` (source on the 1 km interface) keeps its peak bounds and gives 0.95 to 0.96.
- **V2 and V4 `loh1` twins use `sigma = 0.1`** because their SW4 deck has a 10 Hz Gaussian; with the 0.06 of the other `loh1` cases
  both engines fail identically (correlation 0.69).
- **Stage 1 warning in V4, V5 and V6.** The near-field cells that miss `eps_v` at `dh_min` 20 m (4 to 152 cells, largest value error 1.2 to
  176 %, the largest in the DRM-box cases under a fault) do not change the scored metrics (V5: correlation 1.000 and 0.992, DRM layer
  difference 0.009 and 0.005); a smaller `dh_min` does not remove them (5 m: 292 cells).
- **A configured threshold whose metric is missing fails** (`exact_max missing (threshold exact_max_rel)`): a check never passes by omission.
  The reference engine `run` is not compared with itself, so the comparison thresholds do not apply to it.

## V7: the exact-shift reference

`validation/exact_reference.py` reads the database written by `run_inter` and combines the same nodes, with the same
stencils and source time functions, but places every pair at its real arrival time with an exact phase shift instead of
the 4-point Lagrange interpolation of the time path. The difference between the time path and this reference is the
error of the Lagrange placement (about 1e-4 of the peak in the band); `stage2='freq'`, when it exists, must reach 1e-5.
