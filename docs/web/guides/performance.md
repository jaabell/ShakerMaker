# Performance on a cluster: MPI, OpenMP and the two stages

This page records the scaling and optimisation work done on ShakerMaker in
October 2026: what was changed, what was measured, and what was not adopted.
Every number comes from runs on one cluster, so treat it as a reference for
similar hardware, not as a guarantee.

**Hardware.** A cluster of AMD Ryzen 9 5950X nodes (16 cores / 32 hardware
threads, ~64 GB), 2.5 GbE between nodes, shared NFS.
Exclusive nodes in every run. One run per configuration unless stated, so
differences below ~3 % are not conclusive.

!!! note "Two engines"
    Sections 3 and 5 were measured on the slot-reuse engine of earlier versions,
    removed together with its environment variables (see
    [Removed engines and variables](#11-removed-engines-and-variables)). They are kept for what they show
    about the FK core, the MPI scheduling and the writers, which the two
    remaining engines, `run()` and `run_inter(scheme='tensor')`, share.

## 1. Where the time goes

`run_inter` runs in two steps:

| Stage | Work | Parallelism |
|---|---|---|
| 0+1 database (`gf_database.stage01_tensor`) | FK Green's functions on a grid of source-depth levels x distances per receiver depth (`subgreen` + `subfk`) | MPI over core calls (master-worker), OpenMP inside the FK kernel |
| 2 sum (`stage2_time` / `stage2_freq`) | per pair: distance interpolation, mechanism, STF convolution, placement | MPI only (numba kernels; GPU optional in frequency) |

Stage 1 dominates in most cases; with a DRM box of thousands of receivers and
tens of thousands of sources the two stages are of the same order (section 8).
`run()` has no database: every pair is one core call, MPI over pairs.

## 2. OpenMP in the FK kernel (PR #19)

`subfk.f` parallelises the wavenumber loop and the inverse-FFT loop with
OpenMP. The question raised in the review was: one node, 32 MPI ranks without
OpenMP against 16 ranks with OpenMP, comparing results and performance.

**Results are unchanged.** Traces are bit-identical with 1 to 32 threads;
the `_gf.h5` and `.h5drm` files are identical (sha256) across 8 layouts and
1, 2 and 4 nodes; against SCEC LOH.1 the correlation stays >= 0.999 on the
three components.

**One Green's function** (LOH.1, `nfft` 4096):

| Threads | 1 | 2 | 4 | 8 | 16 | 32 (SMT) |
|---|---|---|---|---|---|---|
| Time (s) | 4.81 | 2.46 | 1.27 | 0.64 | 0.38 | 0.34 |
| Speedup | 1.0 | 1.96 | 3.79 | 7.51 | 12.5 | 14.2 |

![Single GF speedup](../assets/performance/e1_speedup.png){ width=520 }

**The requested comparison** (one node, DRM box of 7635 nodes, 1331 GFs):

| Layout per node | Stage 1 (s) | Node CPU |
|---|---|---|
| 32 ranks x 1 thread | 630 | 99 % |
| 16 ranks x 2 threads | 628 | 93 % |
| 16 ranks, OpenMP threads not set | 604 | 98 % |
| 16 ranks x 1 thread | 688 | 50 % |

32 x 1 and 16 x 2 tie. Both beat 16 x 1 by ~10 % because they also use the
SMT threads. Layouts with few ranks per node lose because, before the change
in section 3, rank 0 only received and wrote.

**Across nodes** (strike-slip fault model, 1810 GFs of ~12 s each, up to 13
nodes):

| Layout per node | 1 node | 2 | 4 | 8 | 13 |
|---|---|---|---|---|---|
| 16 x 1 | 2249 s | 1112 | 572 | 294 | 203 |
| 16 x 2 | 2077 | **1030** | 529 | 271 | 172 |
| 8 x 4 | 2152 | 1050 | **528** | 268 | **168** |

![Strike-slip model, time per stage and scaling](../assets/performance/sf_stages.png)

16 x 2 scales 12.1x on 13 nodes (93 %). The hybrid layouts win 7-10 % over
pure MPI on 1-8 nodes and 15-17 % on 13 nodes, where each rank gets only a
few GFs and longer single-thread GFs leave the last rank running alone.

**Recommended launch:** 16 x 2 per node up to 2 nodes, 8 x 4 from 4 nodes.

```bash
export OMP_NUM_THREADS=2 OMP_PLACES=threads OMP_PROC_BIND=close
mpirun -np $((16*NNODES)) --map-by ppr:16:node:PE=2 --bind-to hwthread \
       --use-hwthread-cpus python script.py

# from 4 nodes
export OMP_NUM_THREADS=4 OMP_PLACES=threads OMP_PROC_BIND=close
mpirun -np $((8*NNODES)) --map-by ppr:8:node:PE=4 --bind-to hwthread \
       --use-hwthread-cpus python script.py
```

## 3. Stage 1: dynamic scheduling

With a round-robin split of the core calls, at 10 nodes workers spent up to
454 s blocked sending to rank 0 and the slowest rank did 1.5x the work of the
fastest. A master-worker scheme fixes both, and `run_inter` Stage 1 uses it:

- rank 0 hands the next task to whichever worker finishes first;
- the longest tasks go out first;
- results are bit-identical to the round-robin loop with the same core.

| Model (GFs), 10 nodes, 8 x 4 | Round-robin | Dynamic | Dynamic + compiler flags |
|---|---|---|---|
| Strike-slip, medium (1810) | 286 s | 207 s (-27 %) | - |
| Strike-slip, large (9100) | 1327 s | 922 s (-30 %) | 810 s (-39 %) |

Blocking time fell from 83-454 s to 0.4 s and the load imbalance from 1.5 to
1.01. The gain is smaller on a real finite-fault case (4096 FFSP subfaults,
three stations, 5015 Green's functions: -15 to -20 %): this FK kernel looks
memory-bandwidth bound (throughput per node barely changes with the rank x
thread split).

### Several distances per core call

For each frequency and wavenumber the FK core evaluates a kernel (the
response of the layer stack) that does not depend on the horizontal distance;
the distance only enters through the Bessel terms. `subfk` loops over several
distances inside one kernel evaluation, so one call with many distances that
share the source and receiver depths returns, for each distance, exactly what
a call per distance returns, as long as they share the wavenumber step
(`dk*pi/max(hs, x)`, `hs` the finite thickness of the split crust, or a common
`xmaxin`). Each extra distance costs a few per cent of a call: on a case of
5015 Green's functions in 102 calls Stage 1 went from 18 150 s to 1 900 s
(9.6x), bit-identical. `run_inter` builds every source-depth level this way;
the number of distances per call is the plan's `calls_max` (section 9). The
wavenumber sums in `subfk` live on the heap; the core must be rebuilt.

### Bessel table and buffers sized to the computed band

The wavenumbers are `dk/2 + (i-1)*dk` for every frequency, but `subfk`
evaluated `J0`, `J1` and `J2` at `k*x` inside the frequency loop: the same
values once per frequency (449 times at `nfft` 4096, `dt` 0.0025 and
`freq_cut` 31.25 Hz). They are now computed once per (wavenumber, distance)
into a table before the loop, and every term uses the stored values in the
same operations and order, so the Green's functions are bit-identical. The
wavenumber sums are allocated over the computed frequencies (up to
1.4·`freq_cut`) instead of `2*nfft`, and `core.subgreen` takes an optional
`ntout`: only the leading `ntout` samples of `tdata` are returned.

One core call, `nfft` 4096, `dt` 0.0025, `freq_cut` 31.25 Hz, one thread:

| Distances per call | Before | After |
|---|---|---|
| 1 | 1.4-1.9 s | 1.17 s |
| 16 | 2.1 s | 1.36 s |
| 64 | 5.1 s | 1.98 s |
| 256 | 16.3 s | **4.57 s** |

The cost per extra distance falls from about 58 ms to 13 ms; the fixed cost
of a call (the wavenumber kernel, about 1.2 s here) does not change. With
`nfft` 32768 and 64 distances the memory a call adds falls from 214 MB to
162 MB, and to 47 MB when only the 13 200 samples a 30 s record uses are
returned.

`run_inter` (tensor scheme) asks the core for the samples it keeps and, by
default, puts as many distances in one call as fit in half the available
memory of each rank (`calls_max=None`; it was 64), so each source-depth level
pays the fixed cost once. On a DRM box of 331 nodes with 16 sources, 12.5 Hz
band, 20 levels of about 38 candidate distances, Stages 0+1 on one process
and one thread:

| | `calls_max` 8 (100 calls) | 64 (20 calls) | one call per level |
|---|---|---|---|
| Before | 84.0 s | 35.2 s | 35.2 s |
| After | 67.3 s | 18.3 s | **18.2 s** |

The database is bit-identical in every case. `run()` gets the Bessel table
too.

### Sum over wavenumber as a matrix product

With the Bessel factors in a table, the sum over wavenumber of every frequency
is a product of the kernel coefficients (frequency x wavenumber) with the Bessel
factors (wavenumber x distance). `subfk` now computes it per chunk of
`mchunk` frequencies. The product is a
plain loop that adds the wavenumbers in increasing order for every element, so
one distance gives the same result whether it is computed alone or with others,
and for any number of threads. Stage 1 batching and the distance candidates of
`run_inter` rely on that. BLAS `sgemm` and the `matmul` intrinsic do not keep
it, and MKL was only a few percent faster.

One core call, `nfft` 32 768, `dt` 0.0025, `freq_cut` 31.25 Hz, 465 distances,
one thread (CPU time): **98-102 s before, 33-34 s after (2.9-3.1x)**. At
`nfft` 4096 the same call goes from about 20 s to 5 s. What remains is mostly
the wavenumber kernel itself (about 19.5 s of the 33 s).

**The results are not bit-identical to the previous core.** The float32 sum
runs in another order:

| Comparison with the previous core | Difference |
|---|---|
| one call (`tdata`), worst trace | 0.8-1.6e-6 of its peak |
| `run_inter` motions from a database stored in float32 (DRM box, 331 nodes, 12.5 Hz band) | velocity 1.0e-6, acceleration 8e-7, displacement 4e-6 of each trace's peak |
| the same with `store='zfp20'` (the default) | about 1e-5 of the peak: the 20-bit compression re-rounds differently (its own error is 1e-4) |
| motions of a small DRM box (137 nodes, 10 Hz, float32 database) | 2-5e-7 |

Databases made after this change therefore differ by up to about 1e-5 of the
peak from databases made before it. **A campaign must not mix the two**: build
every database of a campaign with the same core, or rebuild them all.

**Memory of one core call** (`nx` distances, `nk` wavenumbers of the Bessel
table, `T` OpenMP threads), what `gf_database.core_memory` budgets for
`calls_max` and the resource plan:

| Part | Bytes | Held by |
|---|---|---|
| spectra over the computed band | `nx x 9 x jtop x 8` | the call |
| returned traces and their float32 copy in Python | `2 x nx x 9 x ntout x 4` | the call |
| Bessel table (J0, J1, J2, J1/z, 2 J2/z) | `nx x nk x 5 x 4` | the call |
| the three combined traces | `3 x 2 nfft x 4` | the call |
| chunk matrices: 22 coefficient rows per frequency x `nk`, 22 result rows x `nx` | `88 x mchunk x (nk + nx)`, at most 16 MB (`mchunk` 1 when one frequency already exceeds it) | **every** OpenMP thread |

`mchunk` is chosen so that the last row stays within 16 MB; it does not change
the result (every element adds its wavenumbers in the same order) and, between
4 and 64 MB per thread, the time of a 400-distance call at `nfft` 4096 changes
less than its run-to-run spread. The 16 MB per thread are the part that grows
with the thread count: 32 threads hold 512 MB of chunk matrices whatever `nx`.

## 4. Compiler flags

Fortran core rebuilt with different flags, everything else equal:

| Flags | Time per GF | Results |
|---|---|---|
| `-O3` (default) | reference | reference |
| `-O3 -march=znver3 -ffp-contract=off` | -7 to -12 % | **bit-identical** |
| `-O3 -march=znver3` (FMA contraction) | faster | rejected: `t0` moves 1 ulp, 10 % of `.h5drm` traces off by > 10 % |
| `-Ofast` | faster | rejected, same reason |

`-ffp-contract=off` is what keeps the results identical. The flags are not
the default because `-march` is machine specific; use `-march=native` with
`-ffp-contract=off` when building for one cluster.

## 5. Stage 2 and the writers

Measured on the Stage 2 of the removed engine; what carried over to `run_inter`:

- **sources split over all ranks** when there are few receivers: each rank
  sums its share on the output grid and an MPI `Reduce` adds the parts on
  rank 0 (4096 sources, 3 stations, one node: 42.0 s to 5.5 s; 32 768
  sources: 633 s to 251 s; differences 1e-13). The time Stage 2 of
  `run_inter` splits the sources this way;
- **split crust models cached** per (source depth, receiver depth), ~10 %,
  bit-identical;
- **block writes**: both progressive writers (`HDF5StationListWriter`,
  `DRMHDF5StationListWriter`) buffer stations and write one slice per dataset
  and one flush per block of min(256 MB, 5 % of the available RAM). They
  interpolate with `np.interp` (same end clamping as before) and copy a
  station that is already on the output grid. `/Data.attrs['n_written']`
  (`/DRM_Data` for DRM) counts the stations written;
- **chunks of whole stations of about 64 KB**. In a serial profile of the
  writer for a cube of 132 651 receivers, writing took 14.9 s with one station
  per chunk, 3.1 s with 64 KB, 4.2 s with 256 KB and 8.6 s with 1 MB; reading
  one station at random took 0.02 ms with one station per chunk, 0.019 ms
  with 64 KB and 0.72 ms with 1 MB (above HDF5's default 1 MB chunk cache).

On that cube (one point source, 250 samples, 10 ranks) Stage 2 went from
339.5 s to 18.7-19.6 s, most of it from the writers. The motions are
bit-identical to the previous code for both writers, `progressive` and
`legacy`. What remains in a large Stage 2 is the shifted add into the
receiver buffers, bound by memory bandwidth (about 42 GB/s per node with 16
ranks); reading the database from each node's local disk instead of the
shared one cut the read time from about 1 300 s to 57 s per rank on a box of
8179 receivers.

## 6. What was tried and not adopted

- **FK kernel on a GPU** (RTX 5090, PyTorch prototype): FP64 throughput on
  that card is too low; the best case was 3.4x in FP64 and the full port was
  not justified.
- **Stage 2 summed in the frequency domain** (CPU): correct (1e-7) but not
  faster than splitting the sources.
- **Stage 2 on the GPU:** 10x faster than the old loop and ~4x faster than
  splitting the sources on a 32 768-source, 3-station case, but the
  acceleration differs by up to
  1e-3 of the PGA away from the peak, with broadband content. The CPU
  reference is accurate to 1e-7, so this is not round-off: the prototype
  resamples each STF with the nominal `dt`, while `convolve` uses each pair's
  own time step. Doing the same on the CPU reproduces the error (1e-3 of the
  PGA in acceleration, centroid 45-50 Hz, maximum away from the PGA; below
  1e-4 in response spectra). Not adopted yet; its natural use is many FFSP
  realisations on one GF database, which can stay in GPU memory.
- **Coarser time step with the same unfiltered band** (Stage 1): the FK cost
  scales with the square of the Nyquist frequency, and below the start of
  the taper the spectrum does not depend on `dt`. On the 4096-source,
  3-station case, `dt` 0.005 s with
  taper 0.8 and `dt` 0.01 s with taper 0.6 (same 20 Hz unfiltered band) made
  Stage 1 4.1x and 16.4x faster, but response spectra changed by 3-14 %
  below 0.5 s: the source time functions are also discretised with the run
  `dt`. It would need separate time steps for the Green's functions and the
  sources.
- **Grouping distances beyond `hs` by distance band** (Stage 1): each group uses
  the wavenumber step of its largest distance. 7.7x on the 32 768-source,
  1-station case, but results
  change by a few per cent where `dk` is not converged; it can only be judged
  against a reference with a finer `dk`.

## 7. Correctness: the `subtrav` fix checked against SW4

`subtrav` returns the first-arrival time `t0`. It took 1-based layer indices
where its ray loop needs 0-based ones, so the ray crossed the wrong layers
whenever source and receiver were not in adjacent layers. Stage 2 places each
Green's function at the `t0` of each real pair, so a wrong `t0` puts each
subfault at the wrong time. On FF-A (4096 FFSP subfaults, three stations at
Rrup 6.7-16.1 km, five-layer crust) the fix changes `t0` in 99 % of the
Green's functions (median 0.16 s, max 1.05 s).

Check: FF-A with the crust truncated at 32.8 km, run
with the old and the fixed core (Q = 1000 in every layer) and with SW4 on
the same crust, source and stations (7 Hz, h = 33.3 m, no attenuation),
compared up to 14 s, 0.05-7 Hz:

| Station at Rrup 6.7 km (E / N / Z) | Old `subtrav` | Fixed `subtrav` |
|---|---|---|
| correlation with SW4 | 0.919 / 0.898 / 0.955 | **0.973 / 0.944 / 0.962** |
| normalised misfit | 0.40 / 0.45 / 0.30 | **0.23 / 0.33 / 0.27** |
| PGV / PGV SW4 | 1.08 / 0.93 / 0.95 | **0.98 / 1.01 / 1.02** |

![SW4 against both cores, station at Rrup 6.7 km](../assets/performance/sw4_vs_shakermaker_near_station.png)

The station closest to the fault is where the two cores differ;
the old core adds acceleration pulses that SW4 does not have. At the two
farther stations both cores tie (correlation 0.85-0.95). Runs made before
the fix can differ by up to about +-25 % in PGA and short-period PSA at
stations near the fault; long periods barely change.

With the case's own Q (Qs 118-196) ShakerMaker came out at 0.5-0.9 of SW4,
decreasing with distance; with Q = 1000 it is at 0.85-1.05. Compare against
an elastic SW4 run with Q = 1000 in ShakerMaker.

## 8. `run_inter`: interpolated Green's functions

`run_inter(scheme='tensor')` ([guide](run_inter.md),
[method](../background/gf_interpolation.md)) adds its own performance pieces:

| Piece | What it does | Measured |
|---|---|---|
| frequency cut (`freq_cut`) | the FK frequency loop stops at 1.4 × `freq_cut` | core 33 / 57 / 122 / 292 times faster for 20 / 15 / 10 / 5 Hz bands (`nfft` 65 536, `dt` 0.0025 s) |
| candidates in one call | a level computes all its candidate distances in calls that share the wavenumber kernel | each extra distance ~5 % of a call |
| streamed Stage 1 | a level is selected and written as soon as its calls are back | memory constant (~7 GB with 8 processes for 1 792 levels; the first version needed ~650 GB on rank 0) |
| reduced database | samples up to `tmax`, ZFP 20 bits, one sample every *q* with `freq_cut` | ~118 KB per Green's function instead of 2.4 MB (`nfft` 65 536) |
| Stage 2 kernel | per receiver, the 4 distance nodes are combined and projected first, then placed with 4 time taps | Stage 2 150 → 72.6 s on 787 000 pairs (1 process), same output to 1.8e-9 |

A DRM box of 8 179 nodes and 32 768 point sources (1 792 levels, `dt` 0.005 s,
10 Hz band, 64 processes): Stage 1 34 min, Stage 2 38 min. In Stage 2 the
next cost is reading and rebuilding the decimated traces that are not in the
per-rank cache.
The same box at 25 Hz is in [section 13](#13-measured-at-production-scale).

### Stage 2 in the frequency domain (`stage2='freq'`)

The same sum with every pair added to the receiver spectrum ([guide](run_inter.md#stage-2-in-the-frequency-domain)).
What disappears: the rebuild of the decimated traces (`upsample`), the
convolution with the source time function (a product per bin), the Lagrange
placement and the receiver chunks (one `Reduce` at the end). What it adds: one
spectrum per node and source depth, one per source time function and one inverse
FFT per receiver. Measured on this kind of PC (one process, numba, other jobs
running on the machine):

| Piece | Cost |
|---|---|
| kernel per pair, complex64, `nf` 7 168 / 4 480 | 148 / 62 µs (complex128: 183 / 130 µs) |
| node spectrum, truncated (production size: N 65 536, q 4, float32) | 4.8 ms per node (direct: 0.28 ms) |
| node spectrum, truncated (test box of `test_stage2_freq.py`: N 8 192) | 0.28 ms per node (direct: 0.033 ms) |
| test box (331 receivers, 16 sources, 12.5 Hz), Stage 2 after the first call | time path 0.83 s (1 rank), 0.56 s (4 ranks); frequency path 0.62 s, 0.21 s |

The kernel tabulates phase × STF per pair (complex128 recurrence restarted
every 256 bins) and then runs a branch-free loop that numba vectorises with
`fastmath`, 1.6 to 2.3 times faster than with the phase inside the loop.
The first call also compiles the kernel (~0.8 s). Memory: `n_own × 3 × nf × 8`
bytes per process for the spectra of its own receivers (complex64).

**Receiver ownership.** Each process owns `nsta / procs` receivers and sums all
sources for them: no `Reduce` of the receiver spectra (1.4 GB per process for a
production box), no second copy on rank 0, and a process that finishes sends its
receivers to rank 0 at once, so a slow node delays only its own receivers. The price
is that every process walks every source (STF spectrum, mechanism, stencils and
arrival times), which on a small box costs more than it saves: on the test box (331
receivers, 16 sources) Stage 2 after the first call took 0.66-1.16 s with 4 ranks
and 0.92-1.05 s with 5 (source split, PR84a: 0.36-0.52 s and 0.47-0.69 s; same
machine, load 10-23). The ranks of a machine compute the node spectra of a source
depth together, in one shared-memory window, and move from one depth to the next
together. A checkpoint is `n_own × 3 × nf × 8` bytes per process (1.8 MB per rank
for the test box with 4 ranks, 88 MB for 8 179 receivers, 7 168 bins and 16 processes).

**Several ruptures per pass** (`ruptures=`). Per pair the 4 distance nodes are
combined once for all ruptures, then each rupture adds its own phase × STF and
mechanism; the database, the node spectra, the stencils and the arrival times are
shared. Kernel per pair at `nf` 7 168 (complex64): 242 µs with 1 rupture, 153 µs
per rupture with 3, 104 with 8 (`nf` 4 480: 132, 85, 83). Test box (331 receivers, 16 sources), one pass, after
the first call (load 16-19):

| Ruptures | 1 rank: pass / per rupture | 4 ranks: pass / per rupture |
|---|---|---|
| 1 | 1.80 s / 1.80 s | 0.64 s / 0.64 s |
| 3 | 2.09 s / 0.70 s | 1.45 s / 0.48 s |
| 8 | 3.23 s / 0.40 s | 3.11 s / 0.39 s |

Memory grows by `U` only: `n_rup × n_own × 3 × nf × 8` bytes per process (test box,
1 rank: 7.1 MB per rupture).

**Arrival times.** `core.subtravn` computes the first arrivals of all the receivers of
one source and receiver depth in one call, bit-identical to the call per pair. It saves
only the call overhead (1.04-1.09 times faster, 34-37 µs per distance): the cost is the
float32 bisection of `findp0` for every candidate ray, which a bit-identical result has
to repeat per distance.

**GPU backend** (`backend='gpu'`, CuPy, [guide](run_inter.md#stage-2-in-the-frequency-domain)).
The same kernel as a CUDA thread per (receiver, bin), looping over the sources
of a batch, so the receiver spectra are read and written once per batch and
the node spectra are served from the L2 cache (about 45 receivers share each
node). Measured on an RTX 4050 Laptop GPU (6 GB) through the
module's kernel, 8 179 receivers, one source-depth level of 3 240 nodes on the
device:

| Quantity | `nf` 7 168 | `nf` 4 480 |
|---|---|---|
| per source (8 179 receivers), 1 / 16 / 256 sources per launch | 95.9 / 79.1 / 76.8 ms | 59.6 / 49.4 / 48.0 ms |
| per pair, 256 sources per launch | 9.4 µs | 5.9 µs |
| upload of the level's node spectra (1.49 / 0.93 GB) | 274 ms (5.4 GB/s) | 161 ms |
| upload of a 256-source batch (132 / 126 MB) | 40 ms | 15 ms |
| device memory (`U`, level, batch) | 2.9 GB | 1.8 GB |

A box of 32 768 sources is therefore about 42 min of kernel time on this card
(the CPU preparation of the pairs, `_subtrav_t0` per pair, is the limit until
it is vectorised). Test box (331 receivers, 16 sources, 12.5 Hz), Stage 2 after the first
call: 0.68 s on the GPU against 0.84 s on one CPU thread; the first call adds
about 1.5 s of kernel compilation. GPU and CPU results agree to 1.3e-7 of the
peak (both complex64), and the GPU result is bit-identical between runs.

## 9. How ShakerMaker chooses its resources

`run_inter` starts with a resource plan (`shakermaker/planner.py`). The user
fixes the physics (`dt`, band, `freq_cut`, `tmax`, sources, box, tolerances);
the planner detects what the machine or the job offers, applies an optional
policy and prints one line on rank 0 (here a DRM box of 8 179 receivers and
4 096 subfaults at 25 Hz, on one Slurm node of 16 processes and 58 GB):

```

```

**Detection** (once per run, a fraction of a second, the 256 MB copy
dominates; every value keeps its source):

| Value | How | If it fails |
|---|---|---|
| processes per machine, machines | MPI shared-memory split (`Split_type`) | 1 and 1 |
| logical and physical cores | `os.sched_getaffinity`, `/proc/cpuinfo` | `os.cpu_count()` |
| memory of the tightest machine | smallest of `SLURM_MEM_PER_NODE` (or `SLURM_MEM_PER_CPU` x `SLURM_CPUS_ON_NODE`), the cgroup limit (v2 `memory.max`, v1 `memory.limit_in_bytes`), the HTCondor slot (`_CONDOR_MACHINE_AD`), `/proc/meminfo` `MemAvailable` or `psutil`; the minimum over machines | 2 GB per process |
| memory bandwidth | one 256 MB copy per machine | 20 GB/s |
| GPU | `CuPy` device count and properties, only if the policy allows it and the job has a GPU (`SLURM_JOB_GPUS`, `CUDA_VISIBLE_DEVICES`); a Slurm job without GPUs never touches CuPy | none |
| scheduler | `SLURM_*`, `_CONDOR_*`, `PBS_*` | `none` |

**Policy**, from the highest precedence down: the `resources=` argument of
`run_inter` (a dict), `shakermaker.toml` in the working directory, then
`~/.config/shakermaker/shakermaker.toml` (a `[resources]` table in both; read
with `tomllib` or `tomli`, skipped with a warning when neither is installed),
then the environment, then the defaults (everything `auto`):

| Key | Environment | Values | Meaning |
|---|---|---|---|
| `device` | `SM_DEVICE` | `auto`, `cpu`, `gpu` | what the planner may use: `cpu` does not probe the GPU (no CuPy import in the planner); `gpu` fails if no GPU is usable. The Stage 2 backend is the `backend` argument of `run_inter` |
| `procs_per_node` | `SM_PROCS_PER_NODE` | integer | processes per machine, for the memory and thread split |
| `threads` | `SM_THREADS` | integer | OpenMP threads of Stage 1 and threads of Stage 2 per process |
| `mem_gb` | `SM_MEM_GB` | GB | memory per machine available to the job |
| `stage2` | `SM_STAGE2` | `auto`, `time`, `freq` | Stage 2 scheme |
| `precision` | - | `complex64`, `complex128` | precision of the Stage 2 spectra `U` |

```toml
# shakermaker.toml
[resources]
device = "cpu"
threads = 2
```

**Decisions** (`planner.plan`), with the memory per process = memory of the
machine / processes per machine, and half of it as the budget of each stage:

1. Stage 1: `calls_max` = all candidate distances of a level when a call of
   that many distances (the memory table of "Sum over wavenumber as a matrix
   product", chunk matrices of every thread included) fits in the budget (one
   call per level), else as many as fit; OpenMP threads = logical cores / processes per
   machine (the rule of section 2).
2. Stage 2: `backend = gpu` when a GPU is present, allowed by the policy and
   the job, and the receiver spectra `U` (receivers x 3 x `nf` x 8 B) fit in
   75 % of its memory; else `cpu`. `scheme` = the policy's when it names one;
   else `freq` when the GPU is used (its kernel is in frequency) or the spectra
   of one rupture per process (receivers per process x 3 x `nf` x 8 B) fit in the
   budget; else `time`. `complex64` unless the policy says otherwise (the GPU
   needs it).
3. Receivers are owned by process, all sources per process; one block when
   `U` per process fits in the budget, else blocks of receivers (sources are
   never repeated). The time-domain path blocks on its output buffers instead:
   2 x 3 x (`nout` + 4) x 8 B per receiver (the block buffer and its reduced
   copy on rank 0). Without a plan `stage2_tensor` falls back to 1 GiB of
   output buffers per process.
4. Writer on rank 0; partial files per machine allowed when there is more
   than one machine.
5. Ruptures per pass = min(requested, budget / `U` per process); 1 on the GPU.
6. Checkpoints of the frequency Stage 2 every 5 % of the sources.

`run_inter` runs what the plan says. Its own `stage2=`, `backend=` and
`precision=` arguments (default `None`) are the top of the precedence: an
explicit `stage2='time'` keeps the time-domain path whatever the policy says.
The plan dict goes to the frequency Stage 2 (receivers per process, checkpoint
fraction, ruptures per pass).

**Dry run.** `run_inter(..., dry_run=True)` prints the plan and a time
estimate and returns the plan dict without computing anything (same case):

```
[plan] estimate: stage1 ~ 6.79 h (1792 levels, 1 call(s) of 465 distances each) | stage2 ~ 0.06 h (3.35e+07 pairs, freq on cpu) | bandwidth 21.3 GB/s (factor 0.94)
```

The estimate uses the constants measured on one thread of the reference PC
(1.19 s per core call plus 0.056 s per distance at `nfft` 4096, `dt`
0.0025 s and `freq_cut` 31.25 Hz, linear in `nfft x dt` and quadratic in the
band; 0.33 ms per pair of 28 480 samples in the time-domain sum; 240 us per
pair of 7 168 bins in frequency on the CPU, 9.3 us on an RTX 4050), scaled
by the measured bandwidth. It is a lower bound: reading the nodes and
writing the output are not included, and in the time-domain Stage 2 they are
most of the time (this box took 13 300 s on 4 nodes in production; the pure
time-domain sum is 0.17 h on one node, the frequency sum above 0.06 h).

## 10. Open items

- With the fixed core, the station at Rrup 6.7 km shows a small pulse at
  1.0-1.7 s (5-10 % of the PGV) that neither SW4 nor the old core has. It is
  energy ahead of the first arrival inside the `tb` padding of the Green's
  functions of many subfaults (an FK precursor), not a misplaced Green's function; with
  the old core the window started about 1 s later and hid it. It does not
  move the peaks; which FK parameter controls it is still to be measured.
- `check_parameters` recommends `dk` 0.4 whatever the input, and that value
  drops the vertical correlation with LOH.1 to 0.89 (0.2: 0.9975; 0.1:
  0.9998; 0.05: 0.9999).
- Stage 2 on the GPU: its integer sample shift is the same as on the CPU.
  The difference against the CPU is broadband noise around 60 Hz that grows
  when differentiating to acceleration (<= 1e-5 at the PGA itself); it has
  to be judged after low-pass filtering to the model's band.

## 11. Removed engines and variables

ShakerMaker keeps two engines, `run()` and `run_inter(scheme='tensor')`.
The slot-reuse engine (`run_nearest`, `gen_pairs`, `compute_gf`, `run_fast`,
its `/pair_to_slot` database) and the `grid` scheme of `run_inter` were
removed, and with them these environment variables. Nothing reads them any
more; setting them has no effect.

| Variable | Was | Replacement |
|---|---|---|
| `SM_S2_SPLIT` | force or disable the source split of the removed Stage 2 | none: the time Stage 2 of `run_inter` always splits the sources; the frequency Stage 2 owns receivers |
| `SM_S2_CONV` | fast STF convolution of the removed Stage 2 | none: `run_inter` convolves once per source and virtual node |
| `SM_S2_GROUP` | grouped Stage 2 | none: `run_inter` Stage 2 (time or frequency) |
| `SM_S2_ORDER` | slot or source order of the grouped Stage 2 | none |
| `SM_S2_CHUNK` | receivers per chunk | the planner's receiver block (`shakermaker/planner.py`), or 1 GiB of output buffers per process without a plan |
| `SM_S2_CHUNK_MB` | MB of buffers per chunk | as `SM_S2_CHUNK` |
| `SM_S2_CACHE_MB` | node-trace cache of the time Stage 2 | fixed: 1024 MB per process |
| `SM_S2_FUSED` | numba fused kernel on/off | fixed: numba kernels always on when numba imports |
| `SM_S2_KERNEL` | Stage 2 kernel of the `run_inter` time path (`v2`, the default, or the per-node path) | fixed: `v2` (order 3) |
| `SM_S2_T0` | arrival time of a reused slot: its representative's depth (default) or the receiver's own (`own`) | none: no slots, every pair is placed at its own exact depth |
| `SM_S2_T0_CHECK` | check of every slot's `t0` against the `/t0` stored by Stage 1 (`strict` stopped) | none (no slots) |
| `SM_S2_BATCH` | batched messages of the removed Stage 2 | none: receiver ownership / one `Reduce` per receiver block |
| `SM_GF_STATIC` | round-robin Stage 1 | none: the master-worker Stage 1 of `run_inter` |
| `SM_GF_COSTFILE` | slot order from a previous run | none |
| `SM_GF_RANK0_COMPUTE` | rank 0 computing in Stage 1 | none |
| `SM_GF_BATCH` | several slots per core call | the planner's `calls_max` |
| `SM_GF_BATCH_MB` | memory per core call | the planner's `calls_max` (`SM_MEM_GB` to cap the memory) |
| `SM_GF_BATCH_MAX` | distances per core call | the planner's `calls_max` |
| `SM_GF_F32` | compact float32 database | moot: `run_inter` stores float32 (compressed) by design |
| `SM_S0_LEGACY` | pairs x slots Stage 0 | none (no Stage 0 grouping) |
| `SHAKERMAKER_PERF_STATS_DEBUG` | per-rank prints around the performance `Reduce` (hang B06 of `run_fast`) | `SM_PERF_JSON=<dir>` and `SM_NODE_MONITOR=<s>` |

The environment variables that remain: `SM_DEVICE`, `SM_PROCS_PER_NODE`,
`SM_THREADS`, `SM_MEM_GB`, `SM_STAGE2` (planner overrides, section 9),
`SM_PERF_JSON` and `SM_NODE_MONITOR` (performance record), and the scheduler
and GPU variables the planner reads (`SLURM_*`, `_CONDOR_*`, `PBS_JOBID`,
`CUDA_VISIBLE_DEVICES`). `OMP_NUM_THREADS` is only recorded in the
performance JSON.

## 12. Esmeralda run database (optional)

`run()` and `run_inter()` report what they cheaply know -- problem size
(stations, sources, crust layers, `dt`/`nfft`, time window, MPI ranks), the
options the call was made with, per-stage wall time (Green's function
computation, convolution/MPI comm, writer I/O), unresolved-cell counts
(`run_inter`) and output bytes written -- to the Esmeralda cluster's run
database, through `shakermaker/_runlog.py`.

This is zero cost everywhere else: `_runlog.py` tries `import
esmeralda_runlog` and falls back to a no-op stand-in when that package isn't
installed, which is every environment except an Esmeralda cluster job. Even
when the package *is* installed, it only activates inside a Slurm job with
`ESMERALDA_RUNLOG_DIR` set (its own `install()`, called by the job launcher,
decides) -- `run()`/`run_inter()` never import it conditionally and never
check for a Slurm job themselves, they just call `update()`/`add_analysis()`
and trust the package to no-op when inactive. Only rank 0 reports, and
nothing here can raise or slow a run down: both calls swallow their own
exceptions, and ShakerMaker only ever passes them values it already has in
hand.

## 13. Measured at production scale

The numbers above use the 10 Hz example box. This section records what was
measured at the scale of a production campaign, on the cluster of the
hardware note (Ryzen 9 5950X nodes, 16 cores, 58 GB usable, exclusive). One
node·h is one node for one hour (nodes × seconds / 3 600). "The previous engine"
is `run_inter` before these changes, with the time Stage 2, as the production boxes
were computed; "the frequency path" is `stage2='freq'`, `backend='cpu'`,
complex64.

### One DRM box

8 179 receivers, 32 768 subfaults, 25 Hz band, `dt` 0.0025 s, 1 792 source
depth levels, Stage 2 on an existing database (the copy of the database to
the node's local disk, 273–457 s, is not included):

| | Previous engine (time path, 4 nodes × 8 ranks) | Frequency path (1 node × 16 ranks) |
|---|---|---|
| nine boxes (three cases × three magnitudes, Mw 6.5–7.0) | 179.2 node·h | 17.5 node·h (10.2× fewer) |
| per box | 19.9 node·h | 1.9 ± 0.6 node·h |
| window of 65 536 samples (`nf` 7 170) | 14.6–15.8 node·h | 0.97–1.22 node·h (12–15×) |
| window of 131 072 samples (`nf` 14 338) | 18.5–27.2 node·h | 2.10–2.53 node·h (7.3–12×) |

The frequency path costs in proportion to `nf`, so the gain is smaller on the
longer window. Against the production boxes, over all receivers and
components (`max |difference| / peak`): velocity 8e-5 to 3e-4, acceleration
1.4e-3 to 3e-3, displacement about 1e-5; correlation 1.000 and peak ratios
0.997–1.000 in all nine; the same `.h5drm` structure and metadata. The same
input on two nodes agrees to 1e-9. The difference grows with frequency: below
2 Hz it is about 1e-5 of the Fourier amplitude, at 10–25 Hz 1.4e-3.

The same work took 2 776, 3 490 and 4 355 s on three nodes of the same model
(1.6×): compare timings on one node only.

### Scaling across nodes

| Path | Nodes × ranks | Full rupture (32 768 subfaults) |
|---|---|---|
| time (previous engine) | 2 × 16 | 27 320 s = 15.2 node·h |
| time (previous engine) | 5 × 16 | 11 842 s = 16.4 node·h |
| time (previous engine) | 10 × 16 | 6 052 s = 16.8 node·h |

The time path keeps its node·h nearly constant from 2 to 10 nodes: more nodes
buy wall time at little extra cost. The frequency path does not scale across
nodes: one box is split by receivers, and every node reads the whole
database. With 4 096 subfaults, 32 ranks on 2 nodes took 1 162 s and 16 ranks
on one node 622 s (the receive and the spectra counters grow from 27 and
169 s to 161 and 383 s). Run one box per node with 16 ranks, and several
boxes on several nodes.

### Stage 1 and Stage 2 of a full box with the current accuracy rule

The same box with the current defaults (`freq_cut` 62.5 Hz = 2.5 × the band,
`eps_v` 1e-3, `dh_min` 16 m), against the production database (old core,
`freq_cut` 31.25 Hz, `eps_v` 1e-2):

| Stage | Current defaults | Production |
|---|---|---|
| Stage 1 | 7 360 s on 4 nodes × 16 ranks = 8.2 node·h; 830 598 nodes stored (of 834 036 computed), 257 GB (zfp20) | 31.8 node·h, 62 GB |
| Stage 2, frequency path, 1 node × 16 ranks | 16 607 s = 4.6 node·h (read 302, spectra 693, core 788, add 13 869 s), `nf` 14 338 | 14.8 node·h (time path, 4 nodes) |

Stage 1 costs 3.9× fewer node·h with twice the frequencies and a ten times
smaller tolerance, because of the matrix-form wavenumber sum. Stage 2 costs
4.8× the same box on the old database (`nf` doubles and the database has
four times the nodes), still 3.2× below production. What the rule changes in
the result, and what `eps_v` 1e-3 buys at 16 m, is in the
[`run_inter` guide](run_inter.md#accuracy-rule).

### Full faults against SW4

Two sites with a stored SW4 solution, every subfault of the fault, frequency
path on one node × 16 ranks × 2 threads (the fault database was computed with
the core before the matrix-form sum); the reference is the campaign run of
the previous engine on 5 nodes:

| Case | Fault database | Sum | Total | Previous engine |
|---|---|---|---|---|
| 557 receivers, 131 072 subfaults, 5 Hz band, 16 layers | 9 808 s | 2 004 s | 3.4 node·h | 12.8 node·h (3.8×) |
| 932 receivers, 131 072 subfaults, 7 layers, `nfft` 8 192 | 39 168 s | 1 977 s | 11.4 node·h | 70 node·h (6.1×) |

In both, the new engine against SW4 equals the previous engine against SW4 to the
fourth decimal in every band (0.1–5 Hz median correlation 0.9994 and 0.9997);
new against old: correlation 1.0000, peak ratios within 3e-4, relative RMS
1e-5 to 6e-5. The fault database is 83–95 % of the time; the matrix-form sum
lowers it 3–9×.

### Speed on generated ruptures

Finite faults from a kinematic rupture generator, five stations each, one node
× 16 ranks, seconds per station, previous engine against the frequency path. Speed
only: these ruptures are not used as a physical check.

- 32 768 subfaults: 47–77× (four stations; 8 886–20 090 s against 187–260 s).
- 65 536 subfaults: 67× (one station; 29 276 s against 436 s).
- 131 072 subfaults: 3.5–103× per station (369–27 397 s against 94–267 s); the
  gain follows the cost of the old engine at that station.
## 14. The run profiler

With `SM_PROFILE=on` every run of `run()` and `run_inter()` ends with a
profile: the phase tree printed by rank 0 and one group appended to an HDF5
record next to the output, `<output>.smprof.h5` (`shakermaker/profiler.py`).
It is opt-in: without the variable nothing is reduced, printed or written. The
counters it reports are the ones the stages keep anyway around their blocks
of work (a core call, a receiver block, a write), so no clock is added inside
the kernels; the only communication is one `gather` per stage, where a barrier
already exists, and only rank 0 writes. The counters are gathered by name, so
a rank may keep counters the others do not (`upsample` on the ranks that read
a decimated slot, `kernel` on the GPU) and a counter a rank never touched
reads 0 in its row. On the small model of the engine tests (137 receivers,
12 sources) the motions are bit-identical with the profiler on and off and
the wall time differs by less than the run-to-run noise
(`tests/engine/test_profiler.py`).

What is printed, and stored, per run:

- the problem (`nsources`, `nreceivers`, `dt`, `nfft`, window), the options
  (`stage2`, `backend`, `precision`, `store`) and the accuracy settings
  (`freq_cut`, `eps_v`, `dh_min`, cells that miss `eps_v`), so that a faster
  run that relaxed a tolerance is not mistaken for an improvement;
- one line per stage (`stage1_gf`, `stage2_time` or `stage2_freq`, or `run`)
  with its wall time, its share of the total, `max/mean` over the ranks
  (1.00 is balanced; a large value and the rank named are an imbalance) and
  the cost per unit: seconds per Green's function and per core call in
  Stage 1, per pair and per receiver in Stage 2 and in `run()`;
- one line per counter of the stage (`core`, `dispatch`, `read`, `conv`,
  `add`, `kernel`, `upload`, `send`, `recv`, `wstation`, ...), with the
  maximum over the ranks, its share and `max/mean` over the ranks that kept
  the counter. Under MPI every Stage 1 worker times its own core calls and
  rank 0, which makes none, keeps `dispatch` (sending tasks, receiving
  results, selecting the distances); a counter one rank keeps (`dispatch`,
  `write`, `recv`, `wstation`) is marked `rank 0 only` instead of being read
  as an imbalance. When the ruptures need several passes of `stage2_freq`, the
  passes add up in one stage and `passes` counts them;
- the total, the peak resident memory per rank (maximum and mean; Linux,
  macOS and Windows);
- the planner's estimate of each stage next to the measured time, and their
  ratio: with many runs this calibrates the cost model of `planner.py`.

```
ShakerMaker profile  run_inter  2026-12-22 10:34:53  laptop  1 rank(s)
  problem   nsources 12  nreceivers 137  dt 0.01  nfft 256  dk 0.2  tb 40  tmin 0  tmax 2
  options   stage all  scheme tensor  stage2 time  backend cpu  precision complex64  store f32
  accuracy  freq_cut 50  f_err 20  eps_v 0.01  eps_s 0.05  dh_min 0.02  unresolved_cells 0
  phase                      wall s    share  max/mean  per unit
  stage1_gf                    1.89    44.6 %      1.00  3.77 ms / gf (500)  157 ms / core_call (12)
    core                       1.85    43.7 %      1.00
  stage2_time                  2.34    55.3 %      1.00  1.42 ms / pair (1644)  17.1 ms / receiver (137)
    read                       0.03     0.6 %      1.00
    conv                       0.04     0.8 %      1.00
    add                        1.66    39.2 %      1.00
  total                        4.23 s   peak RSS 654 MB/rank (max), 654 MB (mean)
  planner   stage1_gf estimate 1.55 s, measured 1.89 s (x1.22)  |  stage2_time estimate ...
  record    gf.smprof.h5:/runs/20261222_103453_run_inter
```

The record keeps the same tree: `/runs/<YYYYMMDD_HHMMSS>_<engine>` with the
header as attributes, `/phases/<stage>` (attributes `wall_s`, `share`,
`units`, `n_units`, `s_per_unit`) and `/phases/<stage>/<counter>`
(`wall_max`, `wall_min`, `wall_mean`, `slowest_rank`, `ranks_kept`, `share`), the table
`/ranks/<stage>` (one row per rank, one column per counter plus `wall`) and
`/peak_rss_mb`. Runs on the same output accumulate in one file, so a campaign
can be compared run by run:

```bash
python -m shakermaker profile list  box.smprof.h5                 # the runs of the record
python -m shakermaker profile show  box.smprof.h5 [run_id]        # the tree of one run (the last by default)
python -m shakermaker profile diff  a.smprof.h5 b.smprof.h5 [run_a run_b]   # stage by stage, and the settings that differ
```

Control: `SM_PROFILE=on` enables it, `SM_PROFILE=deep` also stores the write
timeline of each stage (`/series/<stage>/write_timeline`: receiver, start,
seconds) and `SM_PROFILE_FILE=<path>` sends the record elsewhere (without a
writer file the record goes to `./shakermaker.smprof.h5`). The record is
opened with `locking=False`, like the Green's function database, so it works
on Lustre and NFS. With `showProgress=False` the record is still written but
the tree is not printed. On a cluster, `export SM_PROFILE=on` in the job
script profiles every run of the job; `SM_PERF_JSON` and `SM_NODE_MONITOR`
(per-rank JSON, node sampler) keep working as before.
