# Running a simulation

`ShakerMaker(crust, source, receivers)` pairs every source with every
receiver and computes the motion. Two engines remain: a single `run()` call
for a few stations, and `run_inter()` (Green's functions interpolated in
distance and source depth, MPI) for DRM boxes and other dense receiver sets
whose neighbouring receivers must stay coherent.

## Input: `run()`

```python
from shakermaker.shakermaker import ShakerMaker

model = ShakerMaker(crust, fault, stations)
model.run(dt=0.005, nfft=2048, dk=0.1, tb=500)
```

### The numerical parameters

These come straight from the FK sampling theory, each one has a physical
meaning, not just a knob. Defaults cover the standard case ($f_\text{max}
\approx 10$ Hz, $r \le 50$ km). For the full derivation of every parameter,
the source-line citations, and the `check_parameters` pre-flight, see the
[**FK parameters reference**](parameters.md).

| Param | Default | Units | Meaning | Turn it ↑ when… |
|---|---|---|---|---|
| `dt` | 0.05 | s | output time step | you need higher frequencies (↓ it) |
| `nfft` | 4096 | – | FFT length → record length $T = N\cdot dt$ | the wave train is cut off (wrap-around) |
| `tb` | 1000 | samples | pre-arrival zero padding | the first arrival is clipped |
| `dk` | 0.3 | π/r | wavenumber spacing | a long oscillatory tail appears (↓ it) |
| `kc` | 15.0 | 1/h | wavenumber cutoff | high-frequency S is missing |
| `sigma` | 2 | 1/T | trace damping $e^{-\sigma t}$ (anti wrap-around) | tail looks noisy (↓ it) |
| `smth` | 1 | – | output densification factor | you want finer sampling |
| `taper` | 0.9 | – | spectral taper (0–1) | high-frequency content is lost |
| `pmin`,`pmax` | 0, 1 | 1/Vs | slowness window | rarely changed |
| `tmin`,`tmax` | 0, 100 | s | output time window |  |
| `writer` | None | – | [`StationListWriter`](outputs.md) for direct HDF5 | writing many stations |

## Result: where the motion goes

After `run()`, each `Station` holds three velocity components and a time
vector, read with `s.get_response()` (see [Receivers](receivers.md)) or pass
a `writer=` to stream to disk.

## Many receivers (`run_inter`)

`run()` computes every (source, receiver) pair independently, fine for a
handful of stations, but a DRM box or surface grid has thousands of receivers
and a finite fault has thousands of subfaults, so the naïve product explodes.

The key observation: the FK kernel depends only on the **geometry** of a pair:
the horizontal distance, the source depth, and the receiver depth. Two pairs
with the same geometry produce the **same** Green's functions; only the
azimuth and the mechanism differ afterwards. `run_inter(scheme='tensor')`
computes the Green's functions once on a tensor grid (source-depth levels ×
distances per receiver depth), keeps the receiver and source depths exact and
interpolates the horizontal distance with 4-point Lagrange weights in reduced
time, from nodes chosen by bisection; Stage 1 is streamed (constant memory)
and the database is compressed and decimated. Interpolation keeps neighbouring
receivers coherent, which a DRM box needs (see the [DRM guide](drm.md)).

### The stages

| `stage` | What it does | Writes |
|---|---|---|
| `0` or `1` | builds the Green's function database (Stages 0 and 1 run together) | `<db>_map.h5`, `<db>_gf.h5` |
| `2` | per pair: interpolate in distance, recombine mechanism + azimuth, convolve the STF, accumulate | the `writer` output |
| `'all'` | everything end-to-end (default) | all of the above |

You pass a single database root via `h5_database_name`; `run_inter` appends
`_map.h5` and `_gf.h5` itself. Running `stage=1` then `stage=2` is for
**staged HPC workflows**: build the database once, then reuse it for many
ruptures with the same subfault positions, writers or time windows.

### Calling it

```python
model = ShakerMaker(crust, fault, stations)

model.run_inter(stage="all", h5_database_name="./gf/gf", scheme="tensor",
                f_err=10.0, freq_cut=12.5, dh_min=0.040,
                dt=0.005, nfft=4096, dk=0.1, tb=20, tmin=0.0, tmax=20.0,
                writer=writer, writer_mode="progressive")
```

```bash
mpirun -n 64 python my_simulation.py    # one rank per CPU core
```

`f_err` is the band (Hz) where the interpolation error is controlled,
`freq_cut` stops the FK core above 1.4 × `freq_cut`, and `dh_min` (km) is the
finest distance spacing; values by band are in the
[run_inter guide](run_inter.md). Receiver depths stay exact by default
(`delta_v_rec` 1e-5 km). Stage 2 runs in time (`stage2='time'`) or in
frequency (`stage2='freq'`, CPU or GPU); the resource plan picks one unless
you set it.

`writer_mode='progressive'` flushes each station to disk and frees its memory
immediately, so even a huge DRM box runs in O(1) RAM. The full workflow is
walked through in
[Exercise 7](../exercises/07_receivers_pipeline.md).

MPI helpers: `enable_mpi(rank, nprocs)`, `mpi_is_master_process()`,
`mpi_rank()`, `mpi_nprocs()`.

How to use it and how not to: [run_inter guide](run_inter.md). The method and
its validation: [Interpolated Green's functions](../background/gf_interpolation.md).

!!! note "Placement with a fraction of a sample"
    Stage 2 adds each contribution at its real time, fraction of a sample
    included (4-point Lagrange taps in time, an exact phase shift in
    frequency).

## Diagnostic checklist

When the seismogram disagrees with expectation, the symptom points to the
parameter:

| Symptom | Cause | Fix |
|---|---|---|
| Long oscillatory tail from $t\sim r/V_S$ | spatial aliasing, `dk` too large | halve `dk` |
| Tail looks like noise | `sigma` too large, signal decayed | reduce `sigma` |
| Wave train ends abruptly at $t\sim T$ | wrap-around, record too short | increase `nfft` (or `sigma`) |
| High-frequency content missing | taper too aggressive | raise `taper` cutoff |
| Wrong arrival times | wrong crust or source depth | check `Vp, Vs, z` |
| Wrong polarity on Z/R/T | strike/dip/rake convention | re-check `angles` |
| `NaN` at a receiver | receiver exactly at source ($r=0$) | move it slightly |
| Saturation at high freq | `kc` too small | increase `kc` |

## Reference

[ShakerMaker engine API →](../api/shakermaker.md)
