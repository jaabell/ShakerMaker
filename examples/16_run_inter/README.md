# 16 - DRM box: interpolated Green's functions against the exact engine

`drm_coherence.py` drives a small DRM box (2.5 m elements, 531 nodes) with a
2 x 2 patch of point sources at about 2 km depth in a 4-layer crust (200 m at
Vs 0.75 km/s, 800 m at 1.57 km/s, 14.5 km at 3.14 km/s, half-space) and
compares the two engines:

| Run | Engine | Green's functions |
|---|---|---|
| reference | `run()`, on the 39 nodes of the middle vertical section of the box (both layers) | one per pair |
| inter | `run_inter(scheme='tensor')`, 10 Hz band, on the whole box | interpolated in distance |

`run()` costs seconds per pair here, so the reference covers one section of the
box; the two engines are compared on its nodes. The metric is what the DRM uses:
the difference between every interior node and its nearest exterior node,
compared with the reference, per band (median relative error).

| Band | inter |
|---|---|
| 0.1-2.5 Hz | 0.47 % |
| 2.5-5 Hz | 0.15 % |
| 5-7.5 Hz | 0.15 % |
| 7.5-10 Hz | 0.24 % |

```bash
python drm_coherence.py              # ~8 min on one process (the reference dominates)
mpirun -n 4 python drm_coherence.py     # three ranks compute the reference
```

Writes `run_inter_drm_coherence.png` and prints PASS when `run_inter` stays
below 5 %. `notebooks/run_inter_drm_coherence.ipynb` runs the same two engines
and shows the model and the box, the error of the layer difference per band,
the traces of one pair of nodes and the spectrum of the error. `run_inter`
alone takes a few seconds; the method is described in
`docs/web/background/gf_interpolation.md` and its use in
`docs/web/guides/run_inter.md`.
