"""Stage 2 of run_inter (scheme='tensor') in the frequency domain.

Same database, same pairs and the same stencils as stage2_tensor, but every pair is
added to the receiver spectrum instead of the receiver trace:

    U[m](f) += exp(-i w (tt + t0 - tmin)) S(f) P_m(sum_k W_k G_k(f))

with G_k the spectra of the 8 components of the 4 distance nodes of the pair (source
depth levels already combined), S the spectrum of the source time function and P_m the
mechanism and azimuth projection of stage2_tensor. The placement at the pair's first
arrival is an exact phase shift (no 4-tap Lagrange interpolation), and one inverse FFT
per receiver gives the motion on the output grid tmin + k dt.

The FFT length N covers tmax - tmin + the stored samples + the longest source time
function, so no contribution wraps around. Only the bins up to 1.4 freq_cut are kept
(the core leaves nothing above it), or all bins up to the Nyquist of the decimated
database with bins='all'.

Node spectrum (node_spectrum='truncated', default): the stored trace (every q dt) is
rebuilt at dt by ideal band-limited interpolation, its head overwritten with the dt
samples of thead and cut at nkeep, which is exactly what the time path combines, and
only then transformed. node_spectrum='direct' takes q * rfft of the stored trace as is:
cheaper, but the stored trace does not start at zero and its band-limited periodic
extension rings back from the first sample into the record (~1e-4 of the peak before
the first arrival); for speed tests only.

Processes: every rank owns a fixed share of the receivers (dealt in turn by receiver
level) and sums all sources for them, so there is no Reduce. Sources are taken by
source depth level; the ranks of one machine compute the node spectra of a level once,
together, into a shared-memory window. A finished receiver is transformed back and sent
to rank 0, which writes it on arrival, between its own sums: a slow machine only delays
its own receivers. Every 5 % of the sources (plan: stage2.checkpoint_fraction) each rank
saves its spectra to <output>.ckpt/rank<NNNN>.npz; resume=True continues from there and
the folder is removed when the run ends.

backend='gpu' (optional, CuPy): the same sum on the device. The spectra of the owned
receivers live on the GPU, the node spectra of a source-depth level are uploaded once per
level, the per-pair arrays of up to GPU_BATCH sources go up in one transfer and one
kernel launch (a thread per receiver and bin, loop over the sources of the batch,
double-precision phase reduction), the checkpoints are taken from the device, and the
inverse FFT of the finished receivers runs on the device before they are written or sent
to rank 0 as on the CPU. complex64 only. cupy is imported inside stage2_freq, never at
module import; a missing cupy, no visible device or not enough free device memory raise
RuntimeError with the reason.

Several ruptures with the same point-source positions (ruptures=) share one pass:
the node spectra, stencils and arrival times are built once, each pair combines its 4
nodes once, and every rupture adds its own phase, STF and mechanism to its own U.
"""

import copy
import math
from collections import namedtuple
import os
import shutil
from time import perf_counter

import h5py
import numpy as np

from shakermaker.run_inter_tensor import COMPS, check_database, stencil, stencil4, _require_hdf5plugin

_KERNEL = [None]
Rupture = namedtuple("Rupture", "source writer")    # a FaultSource and its writer (see stage2_freq)
CHECKPOINT_FRACTION = 0.05          # default: a checkpoint every 5 % of the sources
MAX_IN_FLIGHT = 64                  # finished receivers a rank may have in flight to rank 0


_NUMBA_AVAILABLE = [None]


def numba_available():
    """Cheap, cached check: stage2='freq' on the CPU needs numba's compiled kernel
    (there is no NumPy fallback for it, unlike the matrix-product fallbacks used by
    the Stage 2 time-domain path). Callers that auto-select 'freq' should fall back
    to 'time' instead when this is False; a caller that was asked for 'freq'
    explicitly should raise instead of silently switching schemes."""
    if _NUMBA_AVAILABLE[0] is None:
        try:
            import numba  # noqa: F401
            _NUMBA_AVAILABLE[0] = True
        except ImportError:
            _NUMBA_AVAILABLE[0] = False
    return _NUMBA_AVAILABLE[0]


def _kernel():
    """Numba kernel: all the pairs of one source and one receiver level, for every rupture.

    U: (rupture, receiver, 3, nf) spectra; G: (node, 8, nf) node spectra of the grid; S:
    (rupture, nf) STF spectra (complex128); mm, kf: receiver and first node of each pair;
    W: distance weights; R: (rupture, pair, 7) Z2 Z1 A0 T2 T1 cos sin; tau: (rupture, pair)
    placement time; use: (rupture, pair) the pair adds to that rupture; dw: bin step
    (rad/s). Per pair the 4 nodes are combined once for all ruptures; per rupture the
    phase times S is tabulated (complex128 recurrence restarted every 256 bins, stored in
    the precision of U), so the loops over bins have no branch and vectorise (fastmath)."""
    if _KERNEL[0] is None:
        try:
            from numba import njit
        except ImportError as exc:
            raise ImportError(
                "stage2='freq' on the CPU needs the optional 'numba' package "
                "(pip install numba); use stage2='time' to avoid this dependency."
            ) from exc

        @njit(nogil=True, cache=False, fastmath=True)
        def kernel(U, G, S, mm, kf, W, R, tau, use, dw):
            n_rup, nf = U.shape[0], U.shape[3]
            e = np.empty(nf, U.dtype)
            g = np.empty((8, nf), U.dtype)
            for p in range(mm.shape[0]):
                m, n0 = mm[p], kf[p]
                w0, w1, w2, w3 = W[p, 0], W[p, 1], W[p, 2], W[p, 3]
                for f in range(nf):
                    g[0, f] = w0 * G[n0, 0, f] + w1 * G[n0 + 1, 0, f] + w2 * G[n0 + 2, 0, f] + w3 * G[n0 + 3, 0, f]
                    g[1, f] = w0 * G[n0, 1, f] + w1 * G[n0 + 1, 1, f] + w2 * G[n0 + 2, 1, f] + w3 * G[n0 + 3, 1, f]
                    g[2, f] = w0 * G[n0, 2, f] + w1 * G[n0 + 1, 2, f] + w2 * G[n0 + 2, 2, f] + w3 * G[n0 + 3, 2, f]
                    g[3, f] = w0 * G[n0, 3, f] + w1 * G[n0 + 1, 3, f] + w2 * G[n0 + 2, 3, f] + w3 * G[n0 + 3, 3, f]
                    g[4, f] = w0 * G[n0, 4, f] + w1 * G[n0 + 1, 4, f] + w2 * G[n0 + 2, 4, f] + w3 * G[n0 + 3, 4, f]
                    g[5, f] = w0 * G[n0, 5, f] + w1 * G[n0 + 1, 5, f] + w2 * G[n0 + 2, 5, f] + w3 * G[n0 + 3, 5, f]
                    g[6, f] = w0 * G[n0, 6, f] + w1 * G[n0 + 1, 6, f] + w2 * G[n0 + 2, 6, f] + w3 * G[n0 + 3, 6, f]
                    g[7, f] = w0 * G[n0, 7, f] + w1 * G[n0 + 1, 7, f] + w2 * G[n0 + 2, 7, f] + w3 * G[n0 + 3, 7, f]
                for r in range(n_rup):
                    if not use[r, p]:
                        continue
                    z2, z1, a0, t2, t1 = R[r, p, 0], R[r, p, 1], R[r, p, 2], R[r, p, 3], R[r, p, 4]
                    cc, ss, ta = R[r, p, 5], R[r, p, 6], tau[r, p]
                    step = complex(math.cos(dw * ta), -math.sin(dw * ta))
                    ph = complex(1.0, 0.0)
                    for f in range(nf):
                        if f % 256 == 0:
                            ph = complex(math.cos(f * dw * ta), -math.sin(f * dw * ta))
                        e[f] = ph * S[r, f]
                        ph = ph * step
                    for f in range(nf):
                        zv = e[f] * (z2 * g[5, f] + z1 * g[2, f] - a0 * g[0, f])
                        rv = e[f] * (z2 * g[6, f] + z1 * g[3, f] - a0 * g[1, f])
                        tv = e[f] * (t2 * g[7, f] + t1 * g[4, f])
                        U[r, m, 0, f] += zv
                        U[r, m, 1, f] += -ss * rv - cc * tv
                        U[r, m, 2, f] += -cc * rv + ss * tv
        _KERNEL[0] = kernel
    return _KERNEL[0]


def subtrav_t0(crust_for, z_src, z_rec, x, tbdt, cache):
    """shakermaker._subtrav_t0 for an array of float32 distances in one core call
    (core.subtravn; the same float32 values as the call per distance)."""
    from shakermaker import shakermaker as smod
    key = (float(z_src), float(z_rec))
    if key not in cache:
        smod._subtrav_t0(crust_for, z_src, z_rec, x[0], tbdt, cache)          # fills cache[key]
    mb, a, d, src, rcv = cache[key]
    return np.asarray(smod.core.subtravn(mb, a, d, src, rcv, x), dtype=np.float32) - tbdt


def owned_receivers(r_lev, rank, nprocs):
    """Receivers of a rank: dealt in turn after sorting by receiver level, so every rank
    gets its share of every level."""
    return np.sort(np.lexsort((np.arange(len(r_lev)), r_lev))[rank::nprocs])


def _machine_comm(comm):
    """The ranks of comm that share this machine's memory."""
    from mpi4py import MPI
    return comm.Split_type(MPI.COMM_TYPE_SHARED)


def _after_level(rank, level):
    """Called by every rank after each source depth level (a hook for tests)."""


def run_fingerprint(srcs, stations, crust, gt, ds, options):
    """SHA-256 of everything the accumulated spectra of a checkpoint depend on.

    The sources (position, mechanism, rupture time, STF samples), the receiver coordinates, the crust, the
    database (every attribute of the map's tensor group, the stored source and receiver levels and distances,
    the shape of the Green's functions) and the numerical options (dt, nfft, tb, tmin, tmax, precision,
    spectrum mode, bins, FFT size, number of ranks). The same on every rank."""
    import hashlib
    h = hashlib.sha256()

    def add(*arrays):
        for a in arrays:
            a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
            h.update(repr(a.shape).encode()); h.update(a.tobytes())

    for ps in srcs:
        add(ps.x, ps.angles, [ps.tt], ps.stf.t, ps.stf.data)
    add(np.array([st.x for st in stations], dtype=np.float64))
    add(crust._d, crust._a, crust._b, crust._rho, crust._qa, crust._qb)
    for key in sorted(gt.attrs):
        h.update(key.encode()); h.update(np.asarray(gt.attrs[key]).tobytes())
    for gi in range(int(gt.attrs["ngrids"])):
        add(gt[f"g{gi}"]["zs"][:], gt[f"g{gi}"]["dh"][:])
    add(gt["zr_lev"][:])
    h.update(repr(tuple(ds.shape)).encode())
    h.update(repr(options).encode())
    return h.hexdigest()


def resume_level(states, ckpt_dir):
    """The level every rank resumes from, given every rank's (state, next_level) of its checkpoint.

    state 'missing' (no file), 'other' (another run: inputs, database or options differ) or 'ok'. All
    missing: 0. All 'ok' at one level: that level. Anything else raises ValueError on every rank alike
    (the decision is taken on the gathered states), so no rank enters the collectives of the level loop
    with a different source depth."""
    kinds = {s for s, _ in states}
    if kinds == {"missing"}:
        return 0
    if "other" in kinds:
        raise ValueError(f"the checkpoint in {ckpt_dir} is from another run (sources, receivers, crust, database or "
                         "Stage 2 options differ): remove it or run with resume=False")
    levels = sorted({lv for s, lv in states if s == "ok"})
    if kinds != {"ok"} or len(levels) != 1:
        found = ", ".join(f"rank {r}: {s if s != 'ok' else lv}" for r, (s, lv) in enumerate(states))
        raise ValueError(f"the checkpoints in {ckpt_dir} are of different generations ({found}): an earlier run "
                         "stopped while they were written; remove the folder and run with resume=False")
    return levels[0]


GPU_BATCH = 256            # sources per upload and kernel launch
GPU_BLOCK = (32, 8)        # threads per block: bins x receivers
GPU_IRFFT_BYTES = 256 * 2**20   # device work area of one inverse FFT chunk
_GPU_KERNEL = [None]
_GPU_SRC = r"""
#include <cuComplex.h>
extern "C" __global__
void kfreq(cuFloatComplex* u, const cuFloatComplex* g, const cuFloatComplex* s, const int* kf,
           const float* w, const float* r, const double* tau, double dw, int nsrc, int nsta, int nf)
{
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= nsta || f >= nf) return;
    cuFloatComplex u0 = u[(m * 3 + 0) * nf + f], u1 = u[(m * 3 + 1) * nf + f], u2 = u[(m * 3 + 2) * nf + f];
    for (int b = 0; b < nsrc; b++) {
        int row = b * nsta + m;
        int n0 = kf[row];
        if (n0 < 0) continue;
        float w0 = w[row * 4], w1 = w[row * 4 + 1], w2 = w[row * 4 + 2], w3 = w[row * 4 + 3];
        cuFloatComplex gc[8];
        for (int c = 0; c < 8; c++) {
            cuFloatComplex ga = g[(n0 * 8 + c) * nf + f], gb = g[((n0 + 1) * 8 + c) * nf + f],
                           gd = g[((n0 + 2) * 8 + c) * nf + f], ge = g[((n0 + 3) * 8 + c) * nf + f];
            gc[c] = make_cuFloatComplex(w0 * ga.x + w1 * gb.x + w2 * gd.x + w3 * ge.x,
                                        w0 * ga.y + w1 * gb.y + w2 * gd.y + w3 * ge.y);
        }
        float z2 = r[row * 7], z1 = r[row * 7 + 1], a0 = r[row * 7 + 2], t2 = r[row * 7 + 3],
              t1 = r[row * 7 + 4], cc = r[row * 7 + 5], ss = r[row * 7 + 6];
        cuFloatComplex zv = make_cuFloatComplex(z2 * gc[5].x + z1 * gc[2].x - a0 * gc[0].x,
                                                z2 * gc[5].y + z1 * gc[2].y - a0 * gc[0].y);
        cuFloatComplex rv = make_cuFloatComplex(z2 * gc[6].x + z1 * gc[3].x - a0 * gc[1].x,
                                                z2 * gc[6].y + z1 * gc[3].y - a0 * gc[1].y);
        cuFloatComplex tv = make_cuFloatComplex(t2 * gc[7].x + t1 * gc[4].x, t2 * gc[7].y + t1 * gc[4].y);
        cuFloatComplex ev = make_cuFloatComplex(-ss * rv.x - cc * tv.x, -ss * rv.y - cc * tv.y);
        cuFloatComplex nv = make_cuFloatComplex(-cc * rv.x + ss * tv.x, -cc * rv.y + ss * tv.y);
        double ang = fmod(-(double)f * dw * tau[row], 6.283185307179586);   /* phase reduced in double */
        float sn, cs;
        sincosf((float)ang, &sn, &cs);
        cuFloatComplex e = cuCmulf(make_cuFloatComplex(cs, sn), s[b * nf + f]);
        u0 = cuCaddf(u0, cuCmulf(e, zv));
        u1 = cuCaddf(u1, cuCmulf(e, ev));
        u2 = cuCaddf(u2, cuCmulf(e, nv));
    }
    u[(m * 3 + 0) * nf + f] = u0; u[(m * 3 + 1) * nf + f] = u1; u[(m * 3 + 2) * nf + f] = u2;
}
"""


def _gpu_kernel(cupy):
    """CuPy RawKernel of the sum (compiled once per process)."""
    if _GPU_KERNEL[0] is None:
        _GPU_KERNEL[0] = cupy.RawKernel(_GPU_SRC, "kfreq")
    return _GPU_KERNEL[0]


def gpu_device(need_bytes):
    """Import cupy and check the device: returns (cupy, device name) or raises RuntimeError
    naming the reason (no cupy, no visible device, not enough free memory for need_bytes)."""
    try:
        import cupy
    except ImportError:
        raise RuntimeError("backend='gpu' needs cupy (pip install cupy-cuda12x or cupy-cuda13x)") from None
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        raise RuntimeError(f"backend='gpu': no CUDA device visible ({type(exc).__name__}: {exc})") from None
    if count == 0:
        raise RuntimeError("backend='gpu': no CUDA device visible")
    props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)
    name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    free = cupy.cuda.runtime.memGetInfo()[0]
    if need_bytes > free:
        raise RuntimeError(f"backend='gpu': {need_bytes / 1e9:.2f} GB needed on the device, "
                           f"{free / 1e9:.2f} GB free on {name}")
    return cupy, name


def check_ruptures(model, ruptures):
    """Raise ValueError before anything is computed or opened when a list of ruptures cannot run.

    Every rupture needs the point sources of the model, in number and in order, at the same positions (the
    database was built for them). With several ruptures every one needs its own writer (writer=None would leave
    only the last rupture's responses on the stations), distinct writer objects and distinct output files."""
    positions = np.array([model._source.get_source_by_id(i).x for i in range(model._source.nsources)])
    for k, r in enumerate(ruptures):
        n = r.source.nsources
        if n != len(positions) or not np.array_equal(
                np.array([r.source.get_source_by_id(i).x for i in range(n)]), positions):
            raise ValueError(f"rupture {k}: its point sources are not those of the model (count and positions, "
                             "in order): the database was built for the model's sources")
    if len(ruptures) > 1:
        missing = [k for k, r in enumerate(ruptures) if r.writer is None]
        if missing:
            raise ValueError(f"several ruptures need one writer each (rupture {missing[0]} has writer=None): "
                             "the responses of a rupture without a writer would be overwritten by the next one")
        if len({id(r.writer) for r in ruptures}) < len(ruptures):
            raise ValueError("several ruptures share one writer object: give every rupture its own writer")
        names = [getattr(r.writer, "filename", None) for r in ruptures]
        named = [n for n in names if isinstance(n, str) and n]
        if len(set(named)) < len(named):
            raise ValueError("several ruptures write to the same output file: give every rupture its own file")


def fft_size(dt, tmin, tmax, nkeep, nstored, q, stf_duration):
    """FFT length N (a multiple of q, N / q a power of two) with N dt >= tmax - tmin +
    nkeep dt + stf_duration, and at least the nstored samples of the database."""
    need = int(np.ceil((tmax - tmin) / dt + nkeep + stf_duration / dt)) + 1
    nc = max(-(-need // q), nstored)
    return q * (1 << int(np.ceil(np.log2(nc))))


def stage2_freq(model, h5_database_name, dt=0.05, nfft=4096, tb=1000, tmin=0., tmax=100.,
                writer=None, writer_mode='progressive', precision='complex64', node_spectrum='truncated',
                bins='band', plan=None, resume=False, ruptures=None, backend='cpu', showProgress=True):
    """Stage 2 of the tensor scheme in the frequency domain (see the module docstring).

    precision: 'complex64' or 'complex128' (node spectra and receiver accumulation);
    node_spectrum: 'truncated' or 'direct'; bins: 'band' (up to 1.4 freq_cut) or 'all'
    (up to the Nyquist of the decimated database); plan: the resource plan of run_inter
    (receivers per process, checkpoint interval, ruptures per pass), defaults without it;
    resume: continue from the checkpoints of an interrupted run; ruptures: a list of
    (FaultSource, writer) with the point sources of model._source (same number, same
    positions) and their own mechanism, rupture time and STF, summed in one pass over the
    database instead of model._source and writer; backend: 'cpu' (numba) or 'gpu'
    (CuPy, complex64 and one rupture per pass only; RuntimeError when the device is not
    usable)."""
    from scipy import fft as sfft
    from shakermaker import shakermaker as smod
    from shakermaker.stationlistwriter import StationListWriter
    if precision not in ('complex64', 'complex128'):
        raise ValueError(f"precision must be 'complex64' or 'complex128', not {precision!r}")
    if node_spectrum not in ('truncated', 'direct'):
        raise ValueError(f"node_spectrum must be 'truncated' or 'direct', not {node_spectrum!r}")
    if bins not in ('band', 'all'):
        raise ValueError(f"bins must be 'band' or 'all', not {bins!r}")
    if backend not in ('cpu', 'gpu'):
        raise ValueError(f"backend must be 'cpu' or 'gpu', not {backend!r}")
    if backend == 'gpu' and precision != 'complex64':
        raise ValueError("backend='gpu' needs precision='complex64'")
    if ruptures is None:
        ruptures = [Rupture(model._source, writer)]
    else:
        ruptures = [Rupture(*r) for r in ruptures]
        check_ruptures(model, ruptures)                # every rank alike, before any pass or output
    stage2_plan = (plan or {}).get("stage2", {})
    per_pass = stage2_plan.get("ruptures_per_pass") or len(ruptures)
    if len(ruptures) > per_pass:                    # U of all of them does not fit: several passes
        for k in range(0, len(ruptures), per_pass):
            c = stage2_freq(model, h5_database_name, dt=dt, nfft=nfft, tb=tb, tmin=tmin, tmax=tmax,
                            writer_mode=writer_mode, precision=precision, node_spectrum=node_spectrum,
                            bins=bins, plan=plan, resume=resume, ruptures=ruptures[k:k + per_pass],
                            backend=backend, showProgress=showProgress)
        return c
    if backend == 'gpu' and len(ruptures) > 1:
        raise ValueError("backend='gpu' sums one rupture per pass (plan ruptures_per_pass=1)")
    cdtype = np.dtype(precision)
    rdtype = np.float32 if cdtype == np.complex64 else np.float64
    comm, rank, nprocs, use_mpi = getattr(smod, "comm", None), smod.rank, smod.nprocs, smod.use_mpi
    t_begin = perf_counter()
    c = {k: 0.0 for k in ("read", "spectra", "core", "add", "upload", "send", "recv", "final", "wstation", "ckpt")}
    hm = h5py.File(h5_database_name.replace('.h5', '') + '_map.h5', 'r', locking=False)
    # checked eagerly, on every rank, before opening the filtered dataset below -- same
    # reasoning as run_inter_tensor._require_hdf5plugin (an ImportError only on rank 0,
    # discovered lazily while reading tdata, would leave every other rank hanging).
    _require_hdf5plugin(hm["tensor"].attrs.get("store", "zstd"))
    hg = h5py.File(h5_database_name.replace('.h5', '') + '_gf.h5', 'r', locking=False)
    gt = hm["tensor"]; order = int(gt.attrs["order"]); nkeep = int(gt.attrs["nkeep"])
    try:
        check_database(gt, dt, nfft, tb, tmax)
    except ValueError:
        hm.close(); hg.close()
        raise
    if order != 3:
        hm.close(); hg.close()
        raise ValueError("stage2='freq' needs order=3")
    q = int(gt.attrs.get("decim", 1))
    freq_cut = float(gt.attrs.get("freq_cut", 0.0))
    grids = []
    for gi in range(int(gt.attrs["ngrids"])):
        gg = gt[f"g{gi}"]
        grids.append(dict(zs=gg["zs"][:], dh=gg["dh"][:], zr=float(gg.attrs["zr"]), off=int(gg.attrs["offset"]),
                          zmin=float(gg.attrs["zmin"]), zmax=float(gg.attrs["zmax"])))
    zr_lev = gt["zr_lev"][:]
    ds = hg["tdata"]
    dsh = hg["thead"] if "thead" in hg else None
    nsrc, nsta, n_rup = ruptures[0].source.nsources, model._receivers.nstations, len(ruptures)
    rup_srcs = [[r.source.get_source_by_id(i) for i in range(r.source.nsources)] for r in ruptures]
    srcs = rup_srcs[0]                              # positions, the same in every rupture (check_ruptures)
    stations = [model._receivers.get_station_by_id(i) for i in range(nsta)]
    rx = np.array([s.x for s in stations], dtype=np.float64)
    r_lev = np.array([int(np.argmin(np.abs(zr_lev - z))) for z in rx[:, 2]])
    lev_ids = [np.flatnonzero(r_lev == j) for j in range(len(zr_lev))]
    for sta in stations:
        sta.clear_response()
    for ps in (ps for rs in rup_srcs for ps in rs):
        ps.stf.dt = dt
    writers = [r.writer if rank == 0 else None for r in ruptures]
    for w in writers:
        if w:
            assert isinstance(w, StationListWriter)
            w.initialize(model._receivers, 2 * nfft, tmin=tmin, tmax=tmax, dt=dt, writer_mode=writer_mode)
            w.write_metadata(model._receivers.metadata)

    by_level = {(round(g["zr"], 9), round(g["zmin"], 9)): gi for gi, g in enumerate(grids)
                if abs(g["zmax"] - g["zmin"]) < 1e-12}

    def grid_of(j, zs):
        gi = by_level.get((round(float(zr_lev[j]), 9), round(float(zs), 9)))
        if gi is not None:
            return gi
        for gi, g in enumerate(grids):
            if abs(g["zr"] - zr_lev[j]) < 1e-9 and g["zmin"] - 1e-9 <= zs <= g["zmax"] + 1e-9:
                return gi
        raise ValueError(f"source depth {zs} outside the tensor grid of z_r {zr_lev[j]}")

    nout = len(np.arange(tmin, tmax, dt))
    stf_duration = max((ps.stf.t[-1] - ps.stf.t[0] + dt) if len(ps.stf.data) > 1 else 0.0
                       for rs in rup_srcs for ps in rs)
    n_fft = fft_size(dt, tmin, tmax, nkeep, ds.shape[-1], q, stf_duration)
    nc = n_fft // q
    nf = nc // 2 + 1
    if bins == 'band' and freq_cut > 0.0:
        nf = min(nf, int(np.floor(1.4 * freq_cut * n_fft * dt)) + 2)
    dw = 2.0 * np.pi / (n_fft * dt)

    def spectrum(s_):
        """Spectrum (8, nf) of the stored node s_."""
        t1 = perf_counter()
        g = np.asarray(ds[s_][COMPS], dtype=rdtype)
        head = np.asarray(dsh[s_][COMPS], dtype=rdtype) if (dsh is not None and q > 1) else None
        c['read'] += perf_counter() - t1
        t1 = perf_counter()
        if q == 1:
            sp = sfft.rfft(g[:, :nkeep], n=n_fft, axis=-1)[:, :nf]
        elif node_spectrum == 'direct':
            sp = q * sfft.rfft(g, n=nc, axis=-1)[:, :nf]
        else:
            u = sfft.irfft(q * sfft.rfft(g, n=nc, axis=-1), n=n_fft, axis=-1)[:, :nkeep]
            if head is not None:
                u[:, :head.shape[-1]] = head
            sp = sfft.rfft(u, n=n_fft, axis=-1)[:, :nf]
        c['spectra'] += perf_counter() - t1
        return sp

    # receivers interleaved by level among the ranks; every rank sums all sources for its own
    own = owned_receivers(r_lev, rank, nprocs)
    n_own = len(own)
    if min(stage2_plan.get("receivers_per_proc", nsta), stage2_plan.get("receiver_block", nsta)) < -(-nsta // nprocs):
        raise ValueError("the plan splits the receivers of a process in blocks; stage2='freq' holds all of them")
    ckpt_every = int(np.ceil(stage2_plan.get("checkpoint_fraction", CHECKPOINT_FRACTION) * nsrc))
    # plan["writer"]["partial_files"] is not used yet: rank 0 writes every receiver
    own_lev = [np.flatnonzero(r_lev[own] == j) for j in range(len(zr_lev))]       # positions in own
    tbdt = np.float32(np.float32(tb) * np.float32(dt))
    stf_cache = smod._STFCache()
    big_u = np.zeros((n_rup, n_own, 3, nf), cdtype)
    if rank == 0 and showProgress and n_rup > 1:
        print(f"[Stage 2 freq] {n_rup} ruptures in one pass: U {big_u.nbytes / 2**30:.2f} GB per process", flush=True)

    # source depth levels, every source in depth order
    by_depth = {}
    for i in sorted(range(nsrc), key=lambda i: (round(float(srcs[i].x[2]), 9), i)):
        by_depth.setdefault(round(float(srcs[i].x[2]), 9), []).append(i)
    levels = list(by_depth.values())

    gpu_name = None
    if backend == 'gpu':
        level_rows = max(sum(len(grids[gi]["dh"]) + 3 for gi in {grid_of(j, srcs[lv[0]].x[2])
                                                                   for j in range(len(zr_lev)) if len(lev_ids[j])})
                         for lv in levels)
        batch_bytes = GPU_BATCH * (n_own * 56 + nf * 8)
        need = n_own * 3 * nf * 8 + level_rows * 8 * nf * 8 + batch_bytes + 3 * GPU_IRFFT_BYTES
        # every rank sets up its device, then all agree: one rank without a usable device stops all of them alike
        try:
            cupy, gpu_name = gpu_device(need)
            failure = None
        except RuntimeError as exc:
            failure = str(exc)
        every = comm.allgather(failure) if use_mpi and nprocs > 1 else [failure]
        failures = [(r, f) for r, f in enumerate(every) if f]
        if failures:
            hm.close(); hg.close()
            raise RuntimeError("backend='gpu' is not usable on every rank: "
                               + "; ".join(f"rank {r}: {f}" for r, f in failures))
        gpu_kernel = _gpu_kernel(cupy)
        # node spectra of the current level: one buffer of the largest level, allocated once (the preflight
        # counts one level, so two must never be on the device at the same time); none without own receivers.
        # gpu_device(need)'s preflight above reads free memory before any rank has allocated anything, so two
        # ranks sharing one card can each see enough free memory and both pass, then race for it here: agree
        # again after the actual allocation, the same way as the preflight, instead of letting one rank's
        # cupy.cuda.memory.OutOfMemoryError diverge the ranks into a hang at the next collective call.
        try:
            d_level = cupy.empty((level_rows, 8, nf), np.complex64) if n_own else None
            failure = None
        except Exception as exc:
            d_level, failure = None, str(exc)
        every = comm.allgather(failure) if use_mpi and nprocs > 1 else [failure]
        failures = [(r, f) for r, f in enumerate(every) if f]
        if failures:
            hm.close(); hg.close()
            raise RuntimeError("backend='gpu' ran out of device memory on allocation: "
                               + "; ".join(f"rank {r}: {f}" for r, f in failures))
        b_kf = np.full((GPU_BATCH, n_own), -1, np.int32)
        b_w = np.zeros((GPU_BATCH, n_own, 4), np.float32)
        b_coef = np.zeros((GPU_BATCH, n_own, 7), np.float32)
        b_tau = np.zeros((GPU_BATCH, n_own), np.float64)
        b_s = np.zeros((GPU_BATCH, nf), np.complex64)
        n_batch, events = 0, []
        grid_dim = ((nf + GPU_BLOCK[0] - 1) // GPU_BLOCK[0], (n_own + GPU_BLOCK[1] - 1) // GPU_BLOCK[1])

        def launch():
            """Upload the batch and add its sources to U (asynchronous; events time the kernel)."""
            nonlocal n_batch
            if n_batch == 0 or n_own == 0:                 # no own receivers: nothing to add on the device
                n_batch = 0
                return
            t1 = perf_counter()
            args = [cupy.asarray(arr_[:n_batch]) for arr_ in (b_kf, b_w, b_coef, b_tau, b_s)]
            c['upload'] += perf_counter() - t1
            t1 = perf_counter()
            start, stop = cupy.cuda.Event(), cupy.cuda.Event()
            start.record()
            gpu_kernel(grid_dim, GPU_BLOCK, (d_u, d_level, args[4], args[0], args[1], args[2], args[3],
                                             np.float64(dw), np.int32(n_batch), np.int32(n_own), np.int32(nf)))
            stop.record()
            events.append((start, stop))
            b_kf[:n_batch] = -1
            b_w[:n_batch] = 0.0
            n_batch = 0
            c['add'] += perf_counter() - t1
    else:
        kernel = _kernel()
    mpi = use_mpi and nprocs > 1
    comm2 = comm.Dup() if mpi else None
    local = _machine_comm(comm2) if mpi else None
    local_rank, local_size = (local.Get_rank(), local.Get_size()) if local is not None else (0, 1)

    # checkpoints: one file per rank, written atomically, read back with resume=True
    if rank == 0:
        name = getattr(writers[0], "filename", None) if writers[0] else None
        ckpt_dir = (name if isinstance(name, str) and name else h5_database_name.replace('.h5', '') + "_stage2") + ".ckpt"
    ckpt_dir = comm2.bcast(ckpt_dir if rank == 0 else None, root=0) if mpi else ckpt_dir
    ckpt_file = os.path.join(ckpt_dir, f"rank{rank:04d}.npz")
    meta = np.array([nsta, nsrc, nprocs, nf, n_fft, cdtype.itemsize, n_rup])
    # every rupture's sources, in the order of the list: a reordered list of the same ruptures is another run
    fingerprint = run_fingerprint([ps for rs in rup_srcs for ps in rs], stations, model._crust, gt, ds,
                                  (dt, nfft, tb, tmin, tmax, precision, node_spectrum, bins, nf, n_fft, nprocs, n_rup))
    first = 0
    if resume:
        state, level, saved = "missing", -1, None
        if os.path.exists(ckpt_file):
            state = "other"
            with np.load(ckpt_file) as z:
                if ("fingerprint" in z.files and str(z["fingerprint"]) == fingerprint
                        and np.array_equal(z["own"], own) and z["u"].shape == big_u.shape):
                    state, level, saved = "ok", int(z["next_level"]), z["u"]
        states = comm2.allgather((state, level)) if mpi else [(state, level)]
        try:
            first = resume_level(states, ckpt_dir)
        except ValueError:
            hm.close(); hg.close()
            raise
        if first > 0:
            big_u[:] = saved
        elif rank == 0:
            print(f"[Stage 2 freq] no checkpoint in {ckpt_dir}: starting from the first source", flush=True)
    if ckpt_every > 0 and first < len(levels):
        os.makedirs(ckpt_dir, exist_ok=True)
    if backend == 'gpu':
        # same race as d_level above: agree after allocating, not just at the earlier preflight.
        try:
            d_u = cupy.asarray(big_u[0])                    # zeros, or the checkpoint (one rupture)
            failure = None
        except Exception as exc:
            d_u, failure = None, str(exc)
        every = comm2.allgather(failure) if mpi else [failure]
        failures = [(r, f) for r, f in enumerate(every) if f]
        if failures:
            hm.close(); hg.close()
            raise RuntimeError("backend='gpu' ran out of device memory on allocation: "
                               + "; ".join(f"rank {r}: {f}" for r, f in failures))
        del big_u

    crust_cache, trav = {}, {}

    def crust_for(z_src, z_rec):
        key = (float(z_src), float(z_rec))
        aux = crust_cache.get(key)
        if aux is None:
            aux = copy.deepcopy(model._crust); aux.split_at_depth(z_src); aux.split_at_depth(z_rec)
            crust_cache[key] = aux
        return aux

    errors = []                     # this rank's first exception in the level loop or in a write

    def agree():
        """Every rank's error so far, gathered: [(rank, message), ...], empty when no rank failed."""
        mine = f"{type(errors[0]).__name__}: {errors[0]}" if errors else None
        every = comm2.allgather(mine) if mpi else [mine]
        return [(r, m) for r, m in enumerate(every) if m]

    def abort(failed, opened):
        """The same RuntimeError on every rank, after the shared objects and files are released."""
        if opened and local is not None:
            local.Free()
        if opened:
            hm.close(); hg.close()
        if comm2 is not None:
            comm2.Free()
        raise RuntimeError("stage2_freq failed on " + "; ".join(f"rank {r}: {m}" for r, m in failed)) \
            from (errors[0] if errors else None)

    def level_spectra(zs):
        """Node spectra of every grid of source depth zs, computed once per machine.

        Returns the grid -> rows map (3 zero rows after the last node of each grid), the
        array and its shared-memory window (None without MPI)."""
        gis = sorted({grid_of(j, zs) for j in range(len(zr_lev)) if len(lev_ids[j])})
        start, total = {}, 0
        for gi in gis:
            start[gi] = total; total += len(grids[gi]["dh"]) + 3
        shape = (total, 8, nf)
        if local is None:
            win, arr = None, np.zeros(shape, cdtype)
        else:
            size = int(np.prod(shape)) * cdtype.itemsize if local_rank == 0 else 0
            win = smod.MPI.Win.Allocate_shared(size, cdtype.itemsize, comm=local)
            buf, _ = win.Shared_query(0)
            arr = np.ndarray(buffer=buf, dtype=cdtype, shape=shape)
        rows = [(gi, k) for gi in gis for k in range(len(grids[gi]["dh"]))]
        try:                        # a failed read must not keep this rank from the Barrier below
            for gi, k in rows[local_rank::local_size]:
                g = grids[gi]; nd = len(g["dh"])
                zi, wz = stencil(zs, g["zs"], order)
                arr[start[gi] + k] = sum(wz[i] * spectrum(g["off"] + int(zi[i]) * nd + k) for i in range(len(zi)))
        except Exception as exc:
            errors.append(exc)
        if local_rank == 0 and win is not None:
            for gi in gis:
                arr[start[gi] + len(grids[gi]["dh"]):start[gi] + len(grids[gi]["dh"]) + 3] = 0.0
        if local is not None:
            local.Barrier()
        return {gi: arr[start[gi]:start[gi] + len(grids[gi]["dh"]) + 3] for gi in gis}, arr, win, start

    nout_dt = nout * dt
    t_out = tmin + np.arange(nout) * dt
    n_remote = n_rup * (nsta - n_own) if (mpi and rank == 0) else 0
    received = [0]
    status = smod.MPI.Status() if mpi else None

    def write(r, i, u):
        """Rank 0: one finished receiver to the writer; after a failure nothing more is written, but the
        receivers of the other ranks are still received (drain), so no rank waits on its sends."""
        if errors:
            return
        try:
            st, w = stations[i], writers[r]
            st.clear_response()
            st.add_to_response(u[0], u[1], u[2], t_out, tmin, tmax)
            if w:
                smod._timed_write(w, st, int(i), c, t_begin)
            if writer_mode == 'progressive' and w:
                st.clear_response()
        except Exception as exc:
            errors.append(exc)

    def drain(wait):
        """Rank 0: receive and write the receivers finished by the other ranks, in arrival order."""
        t1 = perf_counter()
        while received[0] < n_remote:
            if not comm2.Iprobe(source=smod.MPI.ANY_SOURCE, tag=smod.MPI.ANY_TAG, status=status):
                if not wait:
                    break
                comm2.Probe(source=smod.MPI.ANY_SOURCE, tag=smod.MPI.ANY_TAG, status=status)
            tag, src = status.Get_tag(), status.Get_source()
            u = np.empty((3, nout))
            comm2.Recv(u, source=src, tag=tag)
            write(*divmod(tag, nsta), u)
            received[0] += 1
        c['recv'] += perf_counter() - t1

    if mpi and n_rup * nsta > comm2.Get_attr(smod.MPI.TAG_UB):
        raise ValueError("more receivers than MPI tags")
    since_ckpt = 0
    for li in range(first, len(levels)):
        zs = srcs[levels[li][0]].x[2]
        blocks, arr, win, start = level_spectra(zs)
        try:                        # rank-local errors are gathered below, never raised alone mid-level
            if errors:
                raise errors[0]
            if backend == 'gpu' and n_own:
                t1 = perf_counter()
                d_level[:len(arr)].set(np.ascontiguousarray(arr))   # the whole level once; the batches index into it
                c['upload'] += perf_counter() - t1
            for j_s in levels[li]:
                ps = srcs[j_s]
                t1 = perf_counter()
                s_spec = np.empty((n_rup, nf), np.complex128)
                for r in range(n_rup):
                    stf_r, scale = stf_cache.get(rup_srcs[r][j_s].stf, dt)
                    s_spec[r] = scale if stf_r is None else sfft.rfft(stf_r, n=n_fft)[:nf] * dt
                az = np.arctan2(rx[own, 1] - ps.x[1], rx[own, 0] - ps.x[0])
                c1, s1, c2, s2 = np.cos(az), np.sin(az), np.cos(2*az), np.sin(2*az)
                coef = np.empty((n_rup, n_own, 7), rdtype)
                for r in range(n_rup):
                    pf, df, lf = rup_srcs[r][j_s].angles
                    f1 = np.cos(lf)*np.cos(pf) + np.sin(lf)*np.cos(df)*np.sin(pf)
                    f2 = np.cos(lf)*np.sin(pf) - np.sin(lf)*np.cos(df)*np.cos(pf)
                    f3 = -np.sin(lf)*np.sin(df)
                    n1 = -np.sin(pf)*np.sin(df); n2 = np.cos(pf)*np.sin(df); n3 = -np.cos(df)
                    a2c, a2s = f1*n1 - f2*n2, f1*n2 + f2*n1
                    a1c, a1s = f1*n3 + f3*n1, f2*n3 + f3*n2
                    a0 = f3*n3
                    coef[r] = np.stack([a2c*c2 + a2s*s2, a1c*c1 + a1s*s1, np.full(n_own, a0), a2c*s2 - a2s*c2,
                                        a1c*s1 - a1s*c1, c1, s1], axis=1)
                tt = np.array([0.0 + rup_srcs[r][j_s].tt for r in range(n_rup)])
                x = np.hypot(ps.x[0] - rx[own, 0], ps.x[1] - rx[own, 1])
                c['core'] += perf_counter() - t1
                for j, pos in enumerate(own_lev):
                    if len(pos) == 0:
                        continue
                    t1 = perf_counter()
                    gi = grid_of(j, zs)
                    kf, w = stencil4(x[pos], grids[gi]["dh"])
                    t0 = subtrav_t0(crust_for, zs, zr_lev[j], x[pos].astype(np.float32), tbdt, trav)
                    tau = (tt[:, None] + t0.astype(np.float64)[None, :]) - tmin
                    use = (tau < nout_dt) & (tau + nkeep * dt > 0.0)
                    ok = use.any(axis=0)
                    c['core'] += perf_counter() - t1
                    if not ok.any():
                        continue
                    if backend == 'gpu':
                        b_kf[n_batch, pos[ok]] = start[gi] + kf[ok]
                        b_w[n_batch, pos[ok]] = w[ok]
                        b_tau[n_batch, pos[ok]] = tau[0, ok]
                        continue
                    t1 = perf_counter()
                    kernel(big_u, blocks[gi], s_spec, pos[ok], kf[ok], w[ok].astype(rdtype),
                           np.ascontiguousarray(coef[:, pos[ok]]), np.ascontiguousarray(tau[:, ok]),
                           np.ascontiguousarray(use[:, ok]), dw)
                    c['add'] += perf_counter() - t1
                if backend == 'gpu':
                    b_coef[n_batch] = coef[0]
                    b_s[n_batch] = s_spec[0]
                    n_batch += 1
                    if n_batch == GPU_BATCH:
                        launch()
                if n_remote:
                    drain(False)
            if backend == 'gpu':
                launch()                                       # a batch never spans two levels
            since_ckpt += len(levels[li])
            if 0 < ckpt_every <= since_ckpt and li + 1 < len(levels):
                t1 = perf_counter()
                tmp = os.path.join(ckpt_dir, f"rank{rank:04d}.tmp.npz")
                np.savez(tmp, u=d_u.get()[None] if backend == 'gpu' else big_u, own=own, meta=meta,
                         fingerprint=fingerprint, next_level=li + 1)
                os.replace(tmp, ckpt_file)
                since_ckpt = 0
                c['ckpt'] += perf_counter() - t1
        except Exception as exc:
            if not errors:
                errors.append(exc)
        del blocks, arr
        failed = agree()            # every level, before the shared-memory collectives
        if win is not None:
            local.Barrier()
            win.Free()
        if failed:
            abort(failed, opened=True)
        _after_level(rank, li)
    if local is not None:
        local.Free()
    hm.close(); hg.close()

    if backend == 'gpu':
        t1 = perf_counter()
        cupy.cuda.Device().synchronize()
        c['add'] += perf_counter() - t1
        c['kernel'] = sum(cupy.cuda.get_elapsed_time(a, b) for a, b in events) / 1e3
        c['device_mb'] = cupy.get_default_memory_pool().used_bytes() / 2**20
    # finished receivers: rank 0 writes its own and the ones that arrive; the others send theirs
    pending = []
    chunk = n_own if backend == 'cpu' else max(1, GPU_IRFFT_BYTES // (3 * n_fft * 16))
    for r, (p, i) in ((r, pi) for r in range(n_rup) for pi in enumerate(own)):
        t1 = perf_counter()
        try:                        # a failed receiver is still sent (zeros): rank 0 receives every one of them
            if backend == 'gpu':
                if p % chunk == 0:
                    u_all = cupy.fft.irfft(d_u[p:p + chunk].astype(np.complex128), n=n_fft, axis=-1)[..., :nout].get()
                u = u_all[p % chunk]
            else:
                u = sfft.irfft(big_u[r, p].astype(np.complex128), n=n_fft, axis=-1)[:, :nout]
        except Exception as exc:
            errors.append(exc)
            u = np.zeros((3, nout))
        c['final'] += perf_counter() - t1
        if rank == 0:
            write(r, i, u)
            if n_remote:
                drain(False)
        else:
            t1 = perf_counter()
            u = np.ascontiguousarray(u)
            pending.append((comm2.Isend(u, dest=0, tag=r * nsta + int(i)), u))
            if len(pending) >= MAX_IN_FLIGHT:
                pending.pop(0)[0].Wait()
            c['send'] += perf_counter() - t1
    t1 = perf_counter()
    for req, _ in pending:
        req.Wait()
    c['send'] += perf_counter() - t1
    if n_remote:
        drain(True)
    failed = agree()                # a writer error of rank 0 on the last receivers
    if failed:
        abort(failed, opened=False)
    for w in writers:
        if w:
            w.close()
    if rank == 0 and os.path.isdir(ckpt_dir):
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    if comm2 is not None:
        comm2.Free()
    total = perf_counter() - t_begin
    if rank == 0 and showProgress:
        device = f", {gpu_name}, kernel {c['kernel']:.1f} s, {c['device_mb']:.0f} MB" if gpu_name else ""
        print(f"[Stage 2 freq] {nsta} stations x {nsrc} sources x {n_rup} ruptures, N {n_fft}, nf {nf} ({precision}, "
              f"{node_spectrum}, {backend}{device}), {nprocs} ranks: {total:.1f} s (read {c['read']:.1f}, "
              f"spectra {c['spectra']:.1f}, core {c['core']:.1f}, add {c['add']:.1f}, upload {c['upload']:.1f}, "
              f"recv {c['recv']:.1f})", flush=True)
    smod._perf_dump("stage2_freq", {k: [v] for k, v in c.items()}, total)
    return c
