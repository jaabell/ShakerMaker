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
"""

import copy
import math
from time import perf_counter

import h5py
import numpy as np

from shakermaker.run_inter_tensor import COMPS, stencil, stencil4, _require_hdf5plugin

_KERNEL = [None]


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
    """Numba kernel: all the pairs of one source and one receiver level.

    U: (receiver, 3, nf) spectra; G: (node, 8, nf) node spectra of the grid; S: STF
    spectrum (complex128); mm, kf: receiver and first node of each pair; W: distance
    weights; R: Z2 Z1 A0 T2 T1 cos sin; tau: placement time; dw: bin step (rad/s).
    Per pair, the phase times S is tabulated first (complex128 recurrence restarted
    every 256 bins, stored in the precision of U), so the main loop has no branch and
    vectorises (fastmath: 1.6 to 2.3 times faster than with the phase inside it)."""
    if _KERNEL[0] is None:
        try:
            from numba import njit
        except ImportError as exc:
            raise ImportError(
                "stage2='freq' on the CPU needs the optional 'numba' package "
                "(pip install numba); use stage2='time' to avoid this dependency."
            ) from exc

        @njit(nogil=True, cache=False, fastmath=True)
        def kernel(U, G, S, mm, kf, W, R, tau, dw):
            nf = U.shape[2]
            e = np.empty(nf, U.dtype)
            for p in range(mm.shape[0]):
                m, n0 = mm[p], kf[p]
                w0, w1, w2, w3 = W[p, 0], W[p, 1], W[p, 2], W[p, 3]
                z2, z1, a0, t2, t1, cc, ss = R[p, 0], R[p, 1], R[p, 2], R[p, 3], R[p, 4], R[p, 5], R[p, 6]
                step = complex(math.cos(dw * tau[p]), -math.sin(dw * tau[p]))
                ph = complex(1.0, 0.0)
                for f in range(nf):
                    if f % 256 == 0:
                        ph = complex(math.cos(f * dw * tau[p]), -math.sin(f * dw * tau[p]))
                    e[f] = ph * S[f]
                    ph = ph * step
                for f in range(nf):
                    g0 = w0 * G[n0, 0, f] + w1 * G[n0 + 1, 0, f] + w2 * G[n0 + 2, 0, f] + w3 * G[n0 + 3, 0, f]
                    g1 = w0 * G[n0, 1, f] + w1 * G[n0 + 1, 1, f] + w2 * G[n0 + 2, 1, f] + w3 * G[n0 + 3, 1, f]
                    g2 = w0 * G[n0, 2, f] + w1 * G[n0 + 1, 2, f] + w2 * G[n0 + 2, 2, f] + w3 * G[n0 + 3, 2, f]
                    g3 = w0 * G[n0, 3, f] + w1 * G[n0 + 1, 3, f] + w2 * G[n0 + 2, 3, f] + w3 * G[n0 + 3, 3, f]
                    g4 = w0 * G[n0, 4, f] + w1 * G[n0 + 1, 4, f] + w2 * G[n0 + 2, 4, f] + w3 * G[n0 + 3, 4, f]
                    g5 = w0 * G[n0, 5, f] + w1 * G[n0 + 1, 5, f] + w2 * G[n0 + 2, 5, f] + w3 * G[n0 + 3, 5, f]
                    g6 = w0 * G[n0, 6, f] + w1 * G[n0 + 1, 6, f] + w2 * G[n0 + 2, 6, f] + w3 * G[n0 + 3, 6, f]
                    g7 = w0 * G[n0, 7, f] + w1 * G[n0 + 1, 7, f] + w2 * G[n0 + 2, 7, f] + w3 * G[n0 + 3, 7, f]
                    zv = e[f] * (z2 * g5 + z1 * g2 - a0 * g0)
                    rv = e[f] * (z2 * g6 + z1 * g3 - a0 * g1)
                    tv = e[f] * (t2 * g7 + t1 * g4)
                    U[m, 0, f] += zv
                    U[m, 1, f] += -ss * rv - cc * tv
                    U[m, 2, f] += -cc * rv + ss * tv
        _KERNEL[0] = kernel
    return _KERNEL[0]


def fft_size(dt, tmin, tmax, nkeep, nstored, q, stf_duration):
    """FFT length N (a multiple of q, N / q a power of two) with N dt >= tmax - tmin +
    nkeep dt + stf_duration, and at least the nstored samples of the database."""
    need = int(np.ceil((tmax - tmin) / dt + nkeep + stf_duration / dt)) + 1
    nc = max(-(-need // q), nstored)
    return q * (1 << int(np.ceil(np.log2(nc))))


def stage2_freq(model, h5_database_name, dt=0.05, nfft=4096, tb=1000, tmin=0., tmax=100.,
                writer=None, writer_mode='progressive', precision='complex64', node_spectrum='truncated',
                bins='band', showProgress=True):
    """Stage 2 of the tensor scheme in the frequency domain (see the module docstring).

    precision: 'complex64' or 'complex128' (node spectra and receiver accumulation);
    node_spectrum: 'truncated' or 'direct'; bins: 'band' (up to 1.4 freq_cut) or 'all'
    (up to the Nyquist of the decimated database)."""
    from scipy import fft as sfft
    from shakermaker import shakermaker as smod
    from shakermaker.stationlistwriter import StationListWriter
    if precision not in ('complex64', 'complex128'):
        raise ValueError(f"precision must be 'complex64' or 'complex128', not {precision!r}")
    if node_spectrum not in ('truncated', 'direct'):
        raise ValueError(f"node_spectrum must be 'truncated' or 'direct', not {node_spectrum!r}")
    if bins not in ('band', 'all'):
        raise ValueError(f"bins must be 'band' or 'all', not {bins!r}")
    cdtype = np.dtype(precision)
    rdtype = np.float32 if cdtype == np.complex64 else np.float64
    comm, rank, nprocs, use_mpi = getattr(smod, "comm", None), smod.rank, smod.nprocs, smod.use_mpi
    t_begin = perf_counter()
    c = {k: 0.0 for k in ("read", "spectra", "core", "add", "send", "final", "wstation")}
    hm = h5py.File(h5_database_name.replace('.h5', '') + '_map.h5', 'r', locking=False)
    # checked eagerly, on every rank, before opening the filtered dataset below -- same
    # reasoning as run_inter_tensor._require_hdf5plugin (an ImportError only on rank 0,
    # discovered lazily while reading tdata, would leave every other rank hanging).
    _require_hdf5plugin(hm["tensor"].attrs.get("store", "zstd"))
    hg = h5py.File(h5_database_name.replace('.h5', '') + '_gf.h5', 'r', locking=False)
    gt = hm["tensor"]; order = int(gt.attrs["order"]); nkeep = int(gt.attrs["nkeep"])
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
    nsrc, nsta = model._source.nsources, model._receivers.nstations
    srcs = [model._source.get_source_by_id(i) for i in range(nsrc)]
    stations = [model._receivers.get_station_by_id(i) for i in range(nsta)]
    rx = np.array([s.x for s in stations], dtype=np.float64)
    r_lev = np.array([int(np.argmin(np.abs(zr_lev - z))) for z in rx[:, 2]])
    lev_ids = [np.flatnonzero(r_lev == j) for j in range(len(zr_lev))]
    for sta in stations:
        sta.clear_response()
    for ps in srcs:
        ps.stf.dt = dt
    if rank > 0:
        writer = None
    if writer and rank == 0:
        assert isinstance(writer, StationListWriter)
        writer.initialize(model._receivers, 2 * nfft, tmin=tmin, tmax=tmax, dt=dt, writer_mode=writer_mode)
        writer.write_metadata(model._receivers.metadata)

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
    stf_duration = max((ps.stf.t[-1] - ps.stf.t[0] + dt) if len(ps.stf.data) > 1 else 0.0 for ps in srcs)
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

    blocks = {}                      # grid -> (node spectra with 3 zero rows after the last, computed rows)

    def node_rows(gi, zs, rows):
        """Spectra of the virtual nodes (source depth levels combined at zs) of grid gi."""
        g = grids[gi]; nd = len(g["dh"])
        if gi not in blocks:
            blocks[gi] = (np.zeros((nd + 3, 8, nf), cdtype), np.zeros(nd, dtype=bool))
        block, done = blocks[gi]
        todo = rows[~done[rows]]
        if len(todo):
            zi, wz = stencil(zs, g["zs"], order)
            for k in todo:
                block[k] = sum(wz[i] * spectrum(g["off"] + int(zi[i]) * nd + int(k)) for i in range(len(zi)))
            done[todo] = True
        return block

    crust_cache, trav = {}, {}

    def crust_for(z_src, z_rec):
        key = (float(z_src), float(z_rec))
        aux = crust_cache.get(key)
        if aux is None:
            aux = copy.deepcopy(model._crust); aux.split_at_depth(z_src); aux.split_at_depth(z_rec)
            crust_cache[key] = aux
        return aux

    tbdt = np.float32(np.float32(tb) * np.float32(dt))
    stf_cache = smod._STFCache()
    kernel = _kernel()
    big_u = np.zeros((nsta, 3, nf), cdtype)
    lo, hi = (rank * nsrc) // nprocs, ((rank + 1) * nsrc) // nprocs
    level = None
    # sources ordered by depth: the node spectra of one depth level are computed once
    for j_s in sorted(range(lo, hi), key=lambda i: (round(float(srcs[i].x[2]), 9), i)):
        ps = srcs[j_s]
        zs = ps.x[2]
        if round(float(zs), 9) != level:
            level = round(float(zs), 9)
            blocks.clear()
        t1 = perf_counter()
        stf_r, scale = stf_cache.get(ps.stf, dt)
        if stf_r is None:
            s_spec = np.full(nf, scale, dtype=np.complex128)
        else:
            s_spec = sfft.rfft(stf_r, n=n_fft)[:nf] * dt
        pf, df, lf = ps.angles
        f1 = np.cos(lf)*np.cos(pf) + np.sin(lf)*np.cos(df)*np.sin(pf)
        f2 = np.cos(lf)*np.sin(pf) - np.sin(lf)*np.cos(df)*np.cos(pf)
        f3 = -np.sin(lf)*np.sin(df)
        n1 = -np.sin(pf)*np.sin(df); n2 = np.cos(pf)*np.sin(df); n3 = -np.cos(df)
        a2c, a2s = f1*n1 - f2*n2, f1*n2 + f2*n1
        a1c, a1s = f1*n3 + f3*n1, f2*n3 + f3*n2
        a0 = f3*n3
        az = np.arctan2(rx[:, 1] - ps.x[1], rx[:, 0] - ps.x[0])
        c1, s1, c2, s2 = np.cos(az), np.sin(az), np.cos(2*az), np.sin(2*az)
        coef = np.stack([a2c*c2 + a2s*s2, a1c*c1 + a1s*s1, np.full(nsta, a0), a2c*s2 - a2s*c2,
                         a1c*s1 - a1s*c1, c1, s1], axis=1).astype(rdtype)
        x = np.hypot(ps.x[0] - rx[:, 0], ps.x[1] - rx[:, 1])
        c['core'] += perf_counter() - t1
        for j, sel in enumerate(lev_ids):
            if len(sel) == 0:
                continue
            t1 = perf_counter()
            gi = grid_of(j, zs)
            kf, w = stencil4(x[sel], grids[gi]["dh"])
            tau = np.array([(0.0 + ps.tt) + np.float64(smod._subtrav_t0(crust_for, zs, zr_lev[j], np.float32(x[m]),
                                                                       tbdt, trav)) for m in sel]) - tmin
            ok = (tau < nout * dt) & (tau + nkeep * dt > 0.0)
            c['core'] += perf_counter() - t1
            if not ok.any():
                continue
            kf, w = kf[ok], w[ok]
            rows = np.unique((kf[:, None] + np.arange(4)[None, :])[w != 0.0])
            block = node_rows(gi, zs, rows)
            t1 = perf_counter()
            kernel(big_u, block, s_spec, sel[ok], kf, w.astype(rdtype), coef[sel[ok]], tau[ok], dw)
            c['add'] += perf_counter() - t1
    blocks.clear()
    t1 = perf_counter()
    if use_mpi and nprocs > 1:
        flat = big_u.view(rdtype)
        comm.Reduce(smod.MPI.IN_PLACE if rank == 0 else flat, flat if rank == 0 else None, op=smod.MPI.SUM, root=0)
    c['send'] += perf_counter() - t1
    if rank == 0:
        t_out = tmin + np.arange(nout) * dt
        for i, st in enumerate(stations):
            t1 = perf_counter()
            u = sfft.irfft(big_u[i].astype(np.complex128), n=n_fft, axis=-1)[:, :nout]
            st.add_to_response(u[0], u[1], u[2], t_out, tmin, tmax)
            c['final'] += perf_counter() - t1
            if writer:
                smod._timed_write(writer, st, i, c, t_begin)
            if writer_mode == 'progressive' and writer:
                st.clear_response()
    hm.close(); hg.close()
    if rank == 0 and writer:
        writer.close()
    total = perf_counter() - t_begin
    if rank == 0 and showProgress:
        print(f"[Stage 2 freq] {nsta} stations x {nsrc} sources, N {n_fft}, nf {nf} ({precision}, "
              f"{node_spectrum}): {total:.1f} s (read {c['read']:.1f}, spectra {c['spectra']:.1f}, "
              f"core {c['core']:.1f}, add {c['add']:.1f}, send {c['send']:.1f})", flush=True)
    smod._perf_dump("stage2_freq", {k: [v] for k, v in c.items()}, total)
    return c
