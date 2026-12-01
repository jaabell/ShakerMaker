# Performance on a cluster: MPI, OpenMP and the two stages

This page records the scaling and optimisation work done on ShakerMaker in
October 2026: what was changed, what was measured, and what was not adopted.
Every number comes from runs on one cluster, so treat it as a reference for
similar hardware, not as a guarantee.

**Hardware.** A cluster of AMD Ryzen 9 5950X nodes (16 cores / 32 hardware
threads, ~64 GB), 2.5 GbE between nodes, shared NFS.
Exclusive nodes in every run. One run per configuration unless stated, so
differences below ~3 % are not conclusive.

## 1. Where the time goes

`run_nearest` / the OP pipeline runs in three stages:

| Stage | Work | Parallelism |
|---|---|---|
| 0 `gen_pairs` | source-receiver pairs and unique GF slots | rank 0 alone, seconds to minutes |
| 1 `compute_gf` | one FK Green's function per unique slot (`subgreen` + `subfk`) | MPI over slots, OpenMP inside the FK kernel |
| 2 `run_fast` | per source: `subgreen2`, STF convolution, shift and sum | MPI only |

Stage 1 dominates (90-99 % of the wall time in every case below).

### Stage 0: grouping on one process

Stage 0 visits the pairs in order and puts each one in the existing slot
that covers it (every difference within its tolerance) with the smallest L1
distance, or opens a new slot. Each decision depends on the slots opened
before it, so the grouping is sequential. The previous implementation
compared every pair with every slot (cost pairs x slots) after gathering the
geometry of all pairs on rank 0 (32 bytes per pair, ~200 bytes per pair on
the node), while the other ranks waited.

Now rank 0 builds the map alone. A slot that covers a pair can only lie in
one of the 27 cells around it when the cells are slightly larger than the
tolerances, so a hash table over those cells gives the candidates, tested
with the same coverage rule, distance and tie rule (lowest slot index). The
geometry is computed one block of stations at a time with the same NumPy
expressions, and the representative of a slot is the pair that opened it,
so the final sorts are gone. The map is the same, dataset by dataset, as the
previous path (pairs x slots), now removed.

DRM boxes of 8179 receivers with a 32768-subfault fault (2.7e8 pairs,
tolerances 40 / 5 / 200 m):

| | previous (10 nodes x 16 ranks) | now (one process) |
|---|---|---|
| 14 460 slots | 1 888 s | 173 s |
| 20 688 slots | 2 666 s | 190 s |
| 25 686 slots | 3 280 s (grouping 3 215 s, gather 31 s, sorts 31 s) | 195 s (grouping 183 s) |
| memory | ~99 bytes per pair on rank 0 | 1.7 GB in total (~6 bytes per pair) |

The previous grouping cost 0.125 s per slot at this size; the new one does
not depend on the number of slots (57 380 slots: 259 s). Eleven such boxes
ran at once on one node in 4.5 min (1.7 GB each). The three maps with a
previous reference are identical to it. Stage 0 therefore needs one process:
inside a many-node `stage='all'` job the other nodes now wait minutes instead
of up to an hour, and a separate `stage=0` job on one node is enough.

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

With the round-robin split, at 10 nodes workers spent up to 454 s blocked
sending to rank 0 and the slowest rank did 1.5x the work of the fastest.
`compute_gf` now uses a master-worker scheme when running under MPI:

- rank 0 hands the next slot to whichever worker finishes first, two slots
  in flight per worker;
- workers compress each slot (zlib level 4, the HDF5 gzip deflate) and send
  it with blocking sends; rank 0 stores it with `write_direct_chunk`;
- rank 0 also computes: a receiver thread handles MPI and the HDF5 writes.
  This needs the `threadsafe` wrappers in `core.pyf` (rebuild the core) and
  MPI initialised with `MPI_THREAD_MULTIPLE` (the mpi4py default);
- slots go out longest first, using the measured cost of a previous run
  when available.

The database layout is unchanged and the results are bit-identical to the
round-robin loop with the same core.

| Variable | Default | Effect |
|---|---|---|
| `SM_GF_STATIC=1` | off | use the original round-robin loop |
| `SM_GF_RANK0_COMPUTE=0` | on | rank 0 only receives and writes |
| `SM_GF_COSTFILE=<path>` | unset | order slots by a previous `<gf_file>.slotcost.npy` (written by every run) instead of the geometric proxy |

| Model (GFs), 10 nodes, 8 x 4 | Round-robin | Dynamic | Dynamic + compiler flags |
|---|---|---|---|
| Strike-slip, medium (1810) | 286 s | 207 s (-27 %) | - |
| Strike-slip, large (9100) | 1327 s | 922 s (-30 %) | 810 s (-39 %) |

Blocking time fell from 83-454 s to 0.4 s and the load imbalance from 1.5 to
1.01. On one node the gain comes from rank 0 computing (-6 to -10 %).

**Finite-fault case FF-A** (10 nodes). Reverse fault (strike 195, dip 40,
rake 90), plane 7.0 x 11.7 km from 3.0 to 10.4 km depth, Mw 5.9, 4096 FFSP
subfaults (mean slip 0.47 m, max 1.8 m), SRF2 slip-rate functions. Three
surface stations at Rrup 6.7, 11.4 and 16.1 km (Rjb 0.03-14.6 km). Crust:
five layers down to 57.7 km over a half-space (Vs 2.36-4.74 km/s, Qs
118-237). FK: `dt` 0.0025, `nfft` 16384, `dk` 0.083, `tb` 800, `tmax` 28.8;
5015 Green's functions. The truncated crust keeps the first three layers
and makes the fourth (Vs 3.92 km/s) a half-space below 32.8 km.

| Crust | Production launch (32 ranks, OpenMP not set) | Dynamic + flags, 8 x 4 |
|---|---|---|
| full | 20 400 s | 17 256 s (-15 %) |
| truncated at 32.79 km | 10 089 s | 8 147 s (-19 %) |
| truncated, Q = 1000 | 10 099 s | 8 119 s (-20 %) |

The gain is smaller than on the synthetic models: this FK kernel looks
memory-bandwidth bound (throughput per node barely changes with the rank x
thread split).

### Several slots per core call

For each frequency and wavenumber the FK core evaluates a kernel (the
response of the layer stack) that does not depend on the horizontal distance;
the distance only enters through the Bessel terms. `subfk` already loops over
several distances inside one kernel evaluation, so `compute_gf` groups the
slots that share the source and receiver depths into one core call.

The wavenumber step is `dk*pi/max(hs, x)`, where `hs` is the total finite
thickness of the crust split at the source and receiver depths (as the core
computes it, in float32). Distances up to `hs` share the step, so one call
with all of them returns, for each slot, exactly what a call per slot
returns; slots beyond `hs` keep a call of their own. Each extra distance
costs 3-6 % of a call. The batching is on by default and bit-identical.

| Case (Stage 1, same launch as the reference) | Slots | Core calls | One call per slot | Batched | Results |
|---|---|---|---|---|---|
| 4096 sources, 3 stations, crust with 57.7 km of finite layers, `nfft` 16384; 10 nodes x 8 x 4 | 5015 | 102 | 18 150 s | **1 900 s (9.6x)** | bit-identical database and motions |
| 32 768 sources, 1 station, crust with 15.5 km of finite layers, station farther than `hs` from the fault; 2 nodes x 16 x 2 | 2703 | 2703 | 19 948 s | 19 669 s | bit-identical (nothing to group) |

The gain depends on how many slots fall within `hs`: deep crust models and
stations near the source benefit most.

| Variable | Default | Effect |
|---|---|---|
| `SM_GF_BATCH=0` | on | one core call per slot (previous behaviour) |
| `SM_GF_BATCH_MB` | 512 | memory per call; a distance needs about `9*2*nfft*12` bytes (`tdata` plus the wavenumber sums) |
| `SM_GF_BATCH_MAX` | 64 | upper limit of distances per call |

The wavenumber sums in `subfk` live on the heap (an automatic array of
`nx*9*2*nfft` complex values would overflow the default stack); the core
must be rebuilt.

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

The database is bit-identical in every case. `compute_gf` (`run_nearest`)
gets the Bessel table too; its `SM_GF_BATCH_MB` estimate still assumes
`2*nfft` sums and is now conservative.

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
table, `T` OpenMP threads), what `run_inter_tensor.core_memory` budgets for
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

### Compact Green's function database

The core returns `tdata` in float32 and, with `smth = 1`, only the first
`smth*nfft` of its `2*nfft` samples are non-zero. `SM_GF_F32=1` stores
`/tdata` as float32 with only those samples (the attribute `nt_full` keeps
`2*nfft`); Stage 2 reads both layouts and zero-pads the compact one, so the
core receives exactly the same values. Off by default, because tools that
read `/tdata` directly expect the original layout. It applies to the MPI
(dynamic) Stage 1 path.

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

## 5. Stage 2

`run_fast` gave each station to one rank, so with 3 stations only 3 ranks
worked. Two changes:

- **sources split over all ranks** when there are fewer stations than ranks:
  each rank sums its share on the output grid with the same placement as
  `Station.add_to_response` (now at the real time, fraction of a sample included), and an MPI Reduce adds the parts on rank 0. With
  more stations than ranks (a DRM box) the one-rank-per-station loop is kept,
  since it already uses every rank and the split would add one Reduce per
  station (2067-node DRM box: 4.7 s with one rank per station, 12.9 s split).
  `SM_S2_SPLIT=1` forces the split, `SM_S2_SPLIT=0` disables it;
- **split crust models cached** per (source depth, receiver depth).
- **STF convolution** (`SM_S2_CONV=fast`, off by default): each source time
  function is resampled once per (source, pair time step) instead of once
  per component and pair, the three components are convolved in one FFT,
  and only up to the last sample that `add_to_response` keeps (the
  convolution is causal, so those samples do not change). The pair time
  step is `t[1] - t[0]` of the pair's own grid, which differs from the
  nominal `dt` in the last bits and can change the resampled STF by one
  sample, so the cache is keyed on its exact value.
- **compact database** (`SM_GF_F32=1`, see section 3): less to read and
  decompress, and no float64 to float32 conversion per pair.

Stage 2 of the 4096-source, 3-station case on one node (16 x 2), same database:

| Variant | Stage 2 | Read | `subgreen2` | Convolution | Motions |
|---|---|---|---|---|---|
| reference | 6.92 s | 2.41 s | 1.50 s | 2.61 s | - |
| compact database, gzip | 3.95 s | 0.92 s | 0.41 s | 2.29 s | bit-identical |
| compact database, uncompressed | **3.85 s** | 0.53 s | 0.46 s | 2.50 s | bit-identical |
| `SM_S2_CONV=fast` | 6.95 s | - | - | **1.43 s** (from 2.67) | 1e-7 of the peak |

The convolution gain grows with the ratio between the trace length
(`2*nfft`) and the output window: 3.1-3.5x on a small DRM box with
`nfft` 8192 and a 10 s window.

| Case | Before | Sources split | Difference |
|---|---|---|---|
| FF-A (4096 sources, 3 stations), 1 node | 42.0 s | 5.5 s (16 ranks) | 4e-14 |
| FF-B (32 768 sources, 3 stations), 1 node | 633 s | 251 s (32 ranks) | 2e-13 |

FF-B: same mechanism and crust as FF-A, plane 60 x 23.3 km from 3.0 to 17.9
km depth, Mw 7.1, 32 768 subfaults, three stations above the rupture (Rrup
4.0-6.7 km, Rjb < 0.1 km), `nfft` 32768, `dk` 0.044, `tmax` 54.2, 28 932
Green's functions.

The crust cache alone is bit-identical and saves ~10 %.

### Many receivers: batched Stage 2 and block writes

With many receivers and few sources the useful work per receiver is small and
Stage 2 was bound by writing. On a cube of 132 651 receivers every 20 m
(LOH.1, one point source, 250 samples of 0.01 s, 4 743 Green's functions)
with 10 ranks, the computation (FK core, STF convolution, database reads)
added up to about 15 s, but the stage took 339.5 s: rank 0 spent 312 s in
`write_station` and the other ranks 321 s waiting to send. Four causes:

- the progressive writer made 11 h5py writes and one file flush per station
  and built three `interp1d` objects per station;
- each station sat in its own `(3, nt)` chunk, so the chunk index grew with
  the receivers;
- the per-station loop sends in lockstep: the `Send` of station `i` waits
  until rank 0, which also computes its own share, reaches `i`;
- every receiver read and decompressed its slot again (132 651 reads for
  4 743 slots).

What changed, without new settings (sizes come from the available RAM, the
number of ranks and the record length):

- **block writes**: both progressive writers (`HDF5StationListWriter`,
  `DRMHDF5StationListWriter`) buffer stations and write one slice per dataset
  and one flush per block of min(256 MB, 5 % of the available RAM). They
  interpolate with `np.interp` (same end clamping as before) and copy a
  station that is already on the output grid. `/Data.attrs['n_written']`
  (`/DRM_Data` for DRM) counts the stations written;
- **chunks of whole stations of about 64 KB**. In a serial profile of
  the writer for that cube, writing took 14.9 s with one station per chunk,
  3.1 s with 64 KB, 4.2 s with 256 KB and 8.6 s with 1 MB; reading one
  station at random took 0.02 ms with one station per chunk, 0.019 ms with
  64 KB and 0.72 ms with 1 MB (above HDF5's default 1 MB chunk cache);
- **batched messages with a dedicated writer**: with at least 4 ranks and 8
  stations per rank, rank 0 only receives and writes, and ranks 1..P-1
  compute blocks of contiguous stations and send one message per block
  (about 4 MB, at least 4 blocks per rank, up to 4 messages in flight). Rank
  0 takes the blocks in arrival order, so a slow rank does not hold back the
  others. Below those thresholds, or with `SM_S2_BATCH=0`, the per-station
  loop is used (few stations with many sources keep every rank computing);
- **Green's function slots kept in RAM** per rank, up to 30 % of the
  available RAM split over the ranks, so receivers that share a slot read it
  once.

`psutil` gives the available RAM; without it 2 GB is assumed. The motions are
bit-identical to the previous code for both writers, `progressive` and
`legacy`, with 1, 2, 4, 5 and 10 ranks (on a station on the output grid the
values are copied; elsewhere `np.interp` and `interp1d` agree on every case
measured, though they could differ by one ulp at an exact grid node).

Stage 2 of the cube above, 10 ranks:

| Step | Stage 2 |
|---|---|
| previous code | 339.5 s |
| block writes | 52.3 s |
| + `np.interp` | 37.0 s |
| + batched messages (`SM_S2_BATCH=0`: 35.9-37.1 s) | 28.6-32.0 s |
| + slot cache and 64 KB chunks | **18.7-19.6 s** |

A fault of 400 sources and 60 stations stays on the per-station loop and
takes the same time as before (3.9 s, now 4.0 s with 10 ranks). The
existing grouped path (`SM_S2_GROUP=1`) also writes station by station and
gains from the new writer (393 s to 55 s on the cube), but in this regime it
is slower than the batched path because it reduces each chunk to rank 0.

### Grouped Stage 2 (`SM_S2_GROUP=1`)

For one source, `subfocal` combines the components of the slot's Green's
function with coefficients that depend only on the source mechanism and the
source-receiver azimuth, and the convolution with the source time function
is linear, so the two can be swapped. With `SM_S2_GROUP=1` the components
are convolved once per (source, slot, pair time step) and every receiver of
that group only applies its own coefficients and integer shift. On a DRM box
of 8179 receivers and a 32 768-subfault fault there are 6.4e5 such groups
for 2.7e8 pairs (about 400 receivers per group).

The other parts of the grouped path:

- only the samples that `add_to_response` keeps are computed (the output
  window is about a third of the `2*nfft` trace);
- `t0` comes from `core.subtrav` with the single-precision steps of
  `subgreen2`, so windows, shifts and time grids are those of the per-pair
  path; `subgreen2` is no longer called per pair;
- receivers go in chunks (`SM_S2_CHUNK`, or as many as fit in
  `SM_S2_CHUNK_MB`, default 1024 MB of buffers per rank); within a chunk
  each rank owns a set of slots balanced by pair count, reads each slot
  once, and the partial responses are summed with one Reduce per chunk
  (`SM_S2_ORDER=source` gives each rank a block of sources instead);
- groups of fewer than 3 receivers combine first and convolve 3 components;
- with Numba a compiled kernel combines and adds each group in one pass over
  the receiver buffers (`SM_S2_FUSED=0` uses a matrix product instead).

The combination is done in float64. The per-pair path combines in single
precision inside `subfocal`, and that round-off, summed over the sources, is
the only difference: recomputing every pair on its own in float64 gives the
grouped result to 2e-15. That is why the option is off by default.

| Case | Per-pair path | Grouped | Difference / peak |
|---|---|---|---|
| DRM box, 64 receivers x 32 768 subfaults, float64 gzip database, 2 nodes x 16 | 869 s (`SM_S2_CONV=fast`: 737 s) | **128 s** | 1.7e-5 |
| Same box, all 8179 receivers, 2 nodes x 16, without the kernel | previous code: 33 197 s on 10 nodes | **11 961 s** (14x fewer node-hours) | 3.2e-5 over 24 534 traces |
| Same box, float32 compact database of the current core, all receivers | 9 896 s on 10 nodes (`SM_S2_CONV=fast`) = 27.5 node-h | **3 507 s on 3 nodes** = 3.1 node-h (database copied to each node's local disk first, 171 s) | 3.5e-5; peaks within 5.4e-5; response spectra within 1.8e-4 |
| One surface receiver x 32 768 subfaults, 1 node x 16 | 38.6 / 41.8 s (`fast`: 31.0 / 33.9 s) | **12.6 / 17.7 s** | 0.8-3e-5 |
| 3 surface receivers x 4096 subfaults, 1 node x 16 | 2-9 s | 2-7 s | 4e-7 |

With few receivers the gain comes from the cropped window and from no
longer calling `subgreen2` per pair; with many it also comes from the shared
convolutions. What remains is the shifted add into the receiver buffers,
about 1 MB per pair, which is bound by memory bandwidth (about 42 GB/s per
node with 16 ranks): fewer operations per sample barely change it.
Reading the database from each node's local disk instead of the shared one
cut the read time from about 1 300 s to 57 s per rank on the whole box.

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
- **Grouping slots beyond `hs` by distance band** (Stage 1): each group uses
  the wavenumber step of its largest distance. 7.7x on the 32 768-source,
  1-station case, but results
  change by a few per cent where `dk` is not converged; it can only be judged
  against a reference with a finer `dk`.

## 7. Correctness: the `subtrav` fix checked against SW4

`subtrav` returns the first-arrival time `t0`. It took 1-based layer indices
where its ray loop needs 0-based ones, so the ray crossed the wrong layers
whenever source and receiver were not in adjacent layers. With OP, Stage 2
places the GF of a slot at the `t0` of each real pair, so a wrong `t0` puts
each subfault at the wrong time. On FF-A the fix changes `t0` in
99 % of the slots (median 0.16 s, max 1.05 s).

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
   copy on rank 0). This replaces the fixed 1 GiB rule of `stage2_tensor`;
   `SM_S2_CHUNK` still overrides the block.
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
  functions of many subfaults (an FK precursor), not a misplaced slot; with
  the old core the window started about 1 s later and hid it. It does not
  move the peaks; which FK parameter controls it is still to be measured.
- `check_parameters` recommends `dk` 0.4 whatever the input, and that value
  drops the vertical correlation with LOH.1 to 0.89 (0.2: 0.9975; 0.1:
  0.9998; 0.05: 0.9999).
- Stage 2 on the GPU: its integer sample shift is the same as on the CPU.
  The difference against the CPU is broadband noise around 60 Hz that grows
  when differentiating to acceleration (<= 1e-5 at the PGA itself); it has
  to be judged after low-pass filtering to the model's band.
