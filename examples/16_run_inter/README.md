# 16 - run_inter: one example per configuration

Every example uses the same small problem (except `drm_unresolved.py`): a DRM box with 2.5 m elements (531 nodes)
driven by a 2 x 2 patch of point sources at about 2 km depth in a 4-layer crust (200 m at Vs 0.75 km/s, 800 m at
1.57 km/s, 14.5 km at 3.14 km/s, half-space), 10 Hz band, the current accuracy rule (`freq_cut` = 2.5 x `f_err` and
`eps_v` 1e-3, the defaults; `dh_min` 10 m). Each prints PASS (or SKIP) and runs as is with `mpirun -n 4`; outputs go
to `out/` (ignored by git). `run_all_smoke.py` runs them all.

| Example | Configuration | 1 process | 4 ranks | Prints |
|---|---|---|---|---|
| `drm_coherence.py` | time Stage 2 against the exact `run()` | 8.5 min | 4.6 min | error of the DRM layer difference per band (below) |
| `drm_freq.py` | `stage2='freq'` against `stage2='time'`, one database | 14 s | 13 s | difference 8.2e-4 of the peak (the time path's Lagrange placement of a 50 Hz pulse sampled every 5 ms) |
| `drm_ruptures.py` | three ruptures in one Stage 2 pass (`ruptures=[(source, writer), ...]`) | 16 s | 13 s | one pass against three separate passes: 0 (complex128); the ruptures differ by 0.70 of the peak; time per rupture |
| `drm_plan.py` | `dry_run=True` on the box; `planner.plan` on 8 179 receivers x 32 768 sources, 1 792 levels | 4 s | 4 s | the `[plan]` lines and the time estimate; nothing computed |
| `drm_resume.py` | frequency Stage 2 stopped after its first source level, then `resume=True` | 14 s | 11 s | the checkpoint files; resumed against uninterrupted: 0 |
| `drm_gpu.py` | `backend='gpu'` against `backend='cpu'` (SKIP without a usable GPU on every rank) | 17 s | 10 s | on a laptop RTX 4050: 5.5e-8 of the peak; Stage 2 1.4 s on the GPU, 3.2 s on the CPU |
| `drm_unresolved.py` | 12 receivers 20-100 m from a source at 500 m depth: `on_unresolved='raise'` with `dh_min` 40 m, then `dh_min` 1 m, `eps_v` 1e-4 with `'warn'`, against `run()` | 1.5 min | 1.1 min | the ValueError (8 cells, largest value error 596 %); in 0-10 Hz 3.6e-5, 4.6e-5, 5.3e-5 of the peak at 20, 60, 100 m |

## `drm_coherence.py`

The DRM box against the exact engine:

| Run | Engine | Green's functions |
|---|---|---|
| reference | `run()`, on the 39 nodes of the middle vertical section of the box (both layers) | one per pair |
| inter | `run_inter(scheme='tensor')`, 10 Hz band, on the whole box | interpolated in distance |

`run()` costs seconds per pair here, so the reference covers one section of the box; the two engines are compared
on its nodes. The metric is what the DRM uses: the difference between every interior node and its nearest exterior
node, compared with the reference, per band (median relative error).

| Band | inter (current rule) | inter (`freq_cut` 1.25 x band, `dh_min` 40 m, previous rule) |
|---|---|---|
| 0.1-2.5 Hz | 0.26 % | 0.47 % |
| 2.5-5 Hz | 0.07 % | 0.15 % |
| 5-7.5 Hz | 0.04 % | 0.15 % |
| 7.5-10 Hz | 0.10 % | 0.24 % |

Writes `run_inter_drm_coherence.png` and prints PASS when `run_inter` stays below 5 %.
`notebooks/run_inter_drm_coherence.ipynb` runs the same two engines and shows the model and the box, the error of
the layer difference per band, the traces of one pair of nodes and the spectrum of the error.

```bash
python drm_coherence.py              # ~8.5 min on one process (the reference dominates; run_inter alone ~10 s)
mpirun -n 4 python drm_coherence.py
```

The method is described in `docs/web/background/gf_interpolation.md` and its use in `docs/web/guides/run_inter.md`
(the configurations: [several ruptures](../../docs/web/guides/run_inter.md#one-database-many-ruptures),
[which Stage 2 runs](../../docs/web/guides/run_inter.md#which-stage-2-runs),
[frequency Stage 2, checkpoints, GPU](../../docs/web/guides/run_inter.md#stage-2-in-the-frequency-domain),
[accuracy rule and the near field](../../docs/web/guides/run_inter.md#accuracy-rule)).
