"""Stage 2 of run_inter (scheme 'tensor') in the time domain.

The source depth level weights are the same for all receivers of a source, so for
every source and every distance node its receivers need, the levels are combined
first (a virtual node at the source's exact depth), convolved once with the source
time function, and every receiver interpolates in distance over those virtual nodes
with a compiled kernel (_kernel2 for order 3, _fused otherwise), placed at its own
first arrival. A decimated database (shakermaker/gf_database.py) is rebuilt at dt
by upsample before use.
"""

import copy
from time import perf_counter

import h5py
import numpy as np

from shakermaker.core_calls import _STFCache, _subtrav_t0
from shakermaker.gf_database import COMPS, check_database, decimation, stencil, stencil4
from shakermaker.perf import _perf_dump, _timed_write

_FUSED = [None]


def _fused():
    """Numba kernel: every receiver node added on its own, with the weight folded into K."""
    if _FUSED[0] is None:
        try:
            from numba import njit

            @njit(nogil=True, cache=False)
            def fused(buf, K, cg, mem, H):
                keep = cg.shape[1]
                for q in range(mem.shape[0]):
                    m, m0, k0, nk = mem[q, 0], mem[q, 1], mem[q, 2], mem[q, 3]
                    Z2, Z1, A0, T2, T1, cc, ss = K[q, 0], K[q, 1], K[q, 2], K[q, 3], K[q, 4], K[q, 5], K[q, 6]
                    for t in range(nk):
                        k = k0 + t
                        zv = 0.0; rv = 0.0; tv = 0.0
                        for j in range(4):
                            s = k - j
                            if s < 0 or s >= keep:
                                continue
                            w = H[q, j]
                            zv += w * (Z2 * cg[5, s] + Z1 * cg[2, s] - A0 * cg[0, s])
                            rv += w * (Z2 * cg[6, s] + Z1 * cg[3, s] - A0 * cg[1, s])
                            tv += w * (T2 * cg[7, s] + T1 * cg[4, s])
                        buf[m, 0, m0 + k] += zv
                        buf[m, 1, m0 + k] += -ss * rv - cc * tv
                        buf[m, 2, m0 + k] += -cc * rv + ss * tv
            _FUSED[0] = fused
        except ImportError:
            _FUSED[0] = False
    return _FUSED[0]


def upsample(g, q, h, n):
    """dt samples (first n) of traces stored every q dt (last axis).

    The trace need not start at zero (it starts tb samples before the first arrival),
    so it is extended before its first sample by odd reflection (value and slope
    continuous) instead of the zeros resample_poly assumes; after the last stored
    sample there is the filter half-length of real samples (stage01_tensor).
    """
    from scipy.signal import resample_poly
    p = min(g.shape[-1] - 1, len(h) // (2 * q) + 2)
    ext = np.concatenate([2.0 * g[..., :1] - g[..., p:0:-1], g], axis=-1)
    return resample_poly(ext, q, 1, axis=-1, window=h)[..., p * q:p * q + n]


_KERNEL2 = [None]


def _kernel2():
    """Numba kernel of Stage 2: per receiver, its 4 distance nodes are combined and
    projected on z, r, t first, then placed with its 4 time taps (64 operations per output
    sample instead of 208 when every node is added on its own with the taps inside).
    CGt: (node, sample, component) convolved node traces; kf: first node of each receiver;
    W: distance weights; R: Z2 Z1 A0 T2 T1 cos sin; mem: receiver, m0, k0, nk; H: time taps."""
    if _KERNEL2[0] is None:
        try:
            from numba import njit

            @njit(nogil=True, cache=False)
            def k2(buf, CGt, kf, W, R, mem, H, scr):
                keep = CGt.shape[1]
                for m in range(mem.shape[0]):
                    mm, m0_, k0_, nk_ = mem[m, 0], mem[m, 1], mem[m, 2], mem[m, 3]
                    Z2, Z1, A0, T2, T1, cc, ss = R[m, 0], R[m, 1], R[m, 2], R[m, 3], R[m, 4], R[m, 5], R[m, 6]
                    n0 = kf[m]
                    w0, w1, w2, w3 = W[m, 0], W[m, 1], W[m, 2], W[m, 3]
                    for s in range(keep):
                        a = CGt[n0, s]; b = CGt[n0 + 1, s]; c = CGt[n0 + 2, s]; d = CGt[n0 + 3, s]
                        g0 = w0 * a[0] + w1 * b[0] + w2 * c[0] + w3 * d[0]
                        g1 = w0 * a[1] + w1 * b[1] + w2 * c[1] + w3 * d[1]
                        g2 = w0 * a[2] + w1 * b[2] + w2 * c[2] + w3 * d[2]
                        g3 = w0 * a[3] + w1 * b[3] + w2 * c[3] + w3 * d[3]
                        g4 = w0 * a[4] + w1 * b[4] + w2 * c[4] + w3 * d[4]
                        g5 = w0 * a[5] + w1 * b[5] + w2 * c[5] + w3 * d[5]
                        g6 = w0 * a[6] + w1 * b[6] + w2 * c[6] + w3 * d[6]
                        g7 = w0 * a[7] + w1 * b[7] + w2 * c[7] + w3 * d[7]
                        scr[s, 0] = Z2 * g5 + Z1 * g2 - A0 * g0
                        scr[s, 1] = Z2 * g6 + Z1 * g3 - A0 * g1
                        scr[s, 2] = T2 * g7 + T1 * g4
                    h0, h1, h2, h3 = H[m, 0], H[m, 1], H[m, 2], H[m, 3]
                    for t in range(nk_):
                        k = k0_ + t
                        zv = 0.0; rv = 0.0; tv = 0.0
                        if k < keep:
                            zv += h0 * scr[k, 0]; rv += h0 * scr[k, 1]; tv += h0 * scr[k, 2]
                        if 1 <= k and k - 1 < keep:
                            zv += h1 * scr[k - 1, 0]; rv += h1 * scr[k - 1, 1]; tv += h1 * scr[k - 1, 2]
                        if 2 <= k and k - 2 < keep:
                            zv += h2 * scr[k - 2, 0]; rv += h2 * scr[k - 2, 1]; tv += h2 * scr[k - 2, 2]
                        if 3 <= k and k - 3 < keep:
                            zv += h3 * scr[k - 3, 0]; rv += h3 * scr[k - 3, 1]; tv += h3 * scr[k - 3, 2]
                        buf[mm, 0, m0_ + k] += zv
                        buf[mm, 1, m0_ + k] += -ss * rv - cc * tv
                        buf[mm, 2, m0_ + k] += -cc * rv + ss * tv
            _KERNEL2[0] = k2
        except ImportError:
            _KERNEL2[0] = False
    return _KERNEL2[0]


def stage2_tensor(model, h5_database_name, dt=0.05, nfft=4096, tb=1000, tmin=0., tmax=100.,
                  writer=None, writer_mode='progressive', showProgress=True, receiver_block=None):
    """Stage 2 of the tensor scheme (virtual source-depth nodes, then distance per receiver).

    receiver_block: receivers per block, from the resource plan (shakermaker/planner.py);
    None keeps 1 GiB of output buffers per process.
    """
    from scipy.signal import fftconvolve
    from shakermaker import shakermaker as smod
    from shakermaker.station import lagrange4_taps
    from shakermaker.stationlistwriter import StationListWriter
    try:
        import hdf5plugin  # noqa: F401  (filters for zstd / zfp databases)
    except ImportError:
        pass
    comm, rank, nprocs, use_mpi = getattr(smod, "comm", None), smod.rank, smod.nprocs, smod.use_mpi
    t_begin = perf_counter()
    c = {k: 0.0 for k in ("read", "combine", "conv", "add", "send", "recv", "wstation", "core")}
    hm = h5py.File(h5_database_name.replace('.h5', '') + '_map.h5', 'r', locking=False)
    hg = h5py.File(h5_database_name.replace('.h5', '') + '_gf.h5', 'r', locking=False)
    gt = hm["tensor"]; order = int(gt.attrs["order"]); nkeep = int(gt.attrs["nkeep"])
    try:
        check_database(gt, dt, nfft, tb, tmax)
    except ValueError:
        hm.close(); hg.close()
        raise
    q_dec = int(gt.attrs.get("decim", 1))
    fir = decimation(float(gt.attrs["dt"]), float(gt.attrs["freq_cut"]))[1] if q_dec > 1 else None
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

    cache, corder, cbytes = {}, [], [0]
    cap = 1024 * 2**20                    # bytes of node traces kept per process

    def slot(s_):
        g = cache.get(s_)
        if g is None:
            t1 = perf_counter()
            g = np.ascontiguousarray(ds[s_][COMPS], dtype=np.float64)        # (8, nkeep) or every q
            c['read'] += perf_counter() - t1
            if q_dec > 1:
                t1 = perf_counter()
                g = np.ascontiguousarray(upsample(g, q_dec, fir, nkeep))
                nh = dsh.shape[-1]
                g[:, :nh] = dsh[s_][COMPS]
                c['upsample'] = c.get('upsample', 0.0) + perf_counter() - t1
            cache[s_] = g; corder.append(s_); cbytes[0] += g.nbytes
            while cbytes[0] > cap and len(corder) > 1:
                old = corder.pop(0); cbytes[0] -= cache.pop(old).nbytes
        return g

    crust_cache, trav = {}, {}

    def crust_for(z_src, z_rec):
        key = (float(z_src), float(z_rec))
        aux = crust_cache.get(key)
        if aux is None:
            aux = copy.deepcopy(model._crust); aux.split_at_depth(z_src); aux.split_at_depth(z_rec)
            crust_cache[key] = aux
        return aux

    tbdt = np.float32(np.float32(tb) * np.float32(dt))
    L2 = nkeep

    def place(ps, t0, nout):
        # tt + t0 only places the pair; the STF and the output grid use dt itself (a step taken as
        # (dt + tt + t0) - (tt + t0) differs from dt in the last bits and moves the last STF sample in or out)
        a0 = (0.0 + ps.tt) + np.float64(t0)
        m0, h = lagrange4_taps((a0 - tmin) / dt)
        if h is None:
            h = np.array([1.0, 0.0, 0.0, 0.0])
        k0 = max(0, -m0); kend = min(L2 + 3, nout - m0)
        return dt, m0, k0, kend - k0, min(L2, kend), h

    stf_cache = _STFCache()
    fused = _fused()
    kernel2 = _kernel2()

    def _stage2_source_v2(ps, ids, x, Z2, Z1, a0, T2, T1, c1, s1):
        """One source, kernel v2: receivers grouped by (level, station step); per group the
        distance nodes it needs are read once, convolved once, and the kernel does the rest."""
        t1 = perf_counter()
        recs = {}
        jr = r_lev[ids]
        for j in np.unique(jr):
            sel_m = np.flatnonzero(jr == j)
            gi = grid_of(int(j), ps.x[2]); g = grids[gi]
            kf, W = stencil4(x[sel_m], g["dh"])
            for mi, m in enumerate(sel_m):
                t0 = _subtrav_t0(crust_for, ps.x[2], zr_lev[j], np.float32(x[m]), tbdt, trav)
                dti, m0, k0, nk, kp, h = place(ps, t0, int(nout[m]))
                if nk <= 0 or kp <= 0:
                    continue
                recs.setdefault((gi, dti), []).append(
                    (m, m0, k0, nk, kp, int(kf[mi]), W[mi], h,
                     (Z2[m], Z1[m], a0, T2[m], T1[m], c1[m], s1[m])))
        c['core'] += perf_counter() - t1
        for (gi, dti), rr in recs.items():
            g = grids[gi]
            zi, wz = stencil(ps.x[2], g["zs"], order)
            nd = len(g["dh"])
            kmin = min(r_[5] for r_ in rr); kmax = max(r_[5] for r_ in rr) + 3
            kmax = min(kmax, nd - 1)
            keep = max(r_[4] for r_ in rr)
            stf_r, scale = stf_cache.get(ps.stf, dti)
            CGt = np.zeros((kmax - kmin + 1 + 3, keep, 8))
            for k in range(kmin, kmax + 1):
                t1 = perf_counter()
                if len(zi) == 1 and wz[0] == 1.0:
                    gv = slot(g["off"] + int(zi[0]) * nd + k)                              # no copy
                else:
                    gv = sum(wz[q] * slot(g["off"] + int(zi[q]) * nd + k) for q in range(len(zi)))
                c['combine'] += perf_counter() - t1
                t1 = perf_counter()
                cg = gv[:, :keep] * scale if stf_r is None else \
                    fftconvolve(gv[:, :keep], stf_r[None, :], mode="full", axes=-1)[:, :keep] * dti
                CGt[k - kmin] = cg.T
                c['conv'] += perf_counter() - t1
            t1 = perf_counter()
            mem = np.array([r_[:4] for r_ in rr], dtype=np.int64)
            kf = np.array([r_[5] - kmin for r_ in rr], dtype=np.int64)
            W = np.array([r_[6] for r_ in rr], dtype=np.float64)
            H = np.array([r_[7] for r_ in rr], dtype=np.float64)
            R = np.array([r_[8] for r_ in rr], dtype=np.float64)
            kernel2(buf_ref[0], CGt, kf, W, R, mem, H, np.zeros((keep, 3)))
            c['add'] += perf_counter() - t1
    buf_ref = [None]
    nout0 = len(np.arange(tmin, tmax, dt))
    chunk = receiver_block or \
        max(1, int(1024 * 2**20 // (3 * (nout0 + 2) * 8)))
    chunk = min(chunk, nsta)
    lo, hi = (rank * nsrc) // nprocs, ((rank + 1) * nsrc) // nprocs
    for c0 in range(0, nsta, chunk):
        ids = np.arange(c0, min(c0 + chunk, nsta))
        # station grids: step of the pair with source 0, as the other Stage 2 paths
        dt_sta = np.empty(len(ids)); nout = np.empty(len(ids), dtype=np.int64)
        ps0 = srcs[0]
        for m, i in enumerate(ids):
            j = r_lev[i]
            x0 = np.hypot(ps0.x[0] - rx[i, 0], ps0.x[1] - rx[i, 1])
            t00 = _subtrav_t0(crust_for, ps0.x[2], zr_lev[j], np.float32(x0), tbdt, trav)
            dt_sta[m] = place(ps0, t00, 0)[0]
            nout[m] = len(np.arange(tmin, tmax, dt_sta[m]))
        buf = np.zeros((len(ids), 3, int(nout.max()) + 4))
        buf_ref[0] = buf
        for j_s in range(lo, hi):
            ps = srcs[j_s]
            pf, df, lf = ps.angles
            f1 = np.cos(lf)*np.cos(pf) + np.sin(lf)*np.cos(df)*np.sin(pf)
            f2 = np.cos(lf)*np.sin(pf) - np.sin(lf)*np.cos(df)*np.cos(pf)
            f3 = -np.sin(lf)*np.sin(df)
            n1 = -np.sin(pf)*np.sin(df); n2 = np.cos(pf)*np.sin(df); n3 = -np.cos(df)
            a2c, a2s = f1*n1 - f2*n2, f1*n2 + f2*n1
            a1c, a1s = f1*n3 + f3*n1, f2*n3 + f3*n2
            a0 = f3*n3
            az = np.arctan2(rx[ids, 1] - ps.x[1], rx[ids, 0] - ps.x[0])
            c1, s1, c2, s2 = np.cos(az), np.sin(az), np.cos(2*az), np.sin(2*az)
            Z2 = a2c*c2 + a2s*s2; Z1 = a1c*c1 + a1s*s1; T2 = a2c*s2 - a2s*c2; T1 = a1c*s1 - a1s*c1
            x = np.hypot(ps.x[0] - rx[ids, 0], ps.x[1] - rx[ids, 1])
            if kernel2 and order == 3:
                _stage2_source_v2(ps, ids, x, Z2, Z1, a0, T2, T1, c1, s1)
                continue
            groups = {}
            t1 = perf_counter()
            for m in range(len(ids)):
                j = r_lev[ids[m]]
                gi = grid_of(j, ps.x[2]); g = grids[gi]
                kidx, wd = stencil(x[m], g["dh"], order)
                t0 = _subtrav_t0(crust_for, ps.x[2], zr_lev[j], np.float32(x[m]), tbdt, trav)
                dti, m0, k0, nk, kp, h = place(ps, t0, int(nout[m]))
                if nk <= 0 or kp <= 0:
                    continue
                for q, k in enumerate(kidx):
                    if wd[q] == 0.0:
                        continue
                    groups.setdefault((gi, int(k), dti), []).append(
                        (m, m0, k0, nk, kp, h, wd[q] * Z2[m], wd[q] * Z1[m], wd[q] * a0,
                         wd[q] * T2[m], wd[q] * T1[m], c1[m], s1[m]))
            c['core'] += perf_counter() - t1
            zidx_cache = {}
            for (gi, k, dti), mem_ in groups.items():
                g = grids[gi]
                if gi not in zidx_cache:
                    zidx_cache[gi] = stencil(ps.x[2], g["zs"], order)
                zi, wz = zidx_cache[gi]
                t1 = perf_counter()
                nd = len(g["dh"])
                gv = sum(wz[q] * slot(g["off"] + int(zi[q]) * nd + k) for q in range(len(zi)))   # virtual node
                c['combine'] += perf_counter() - t1
                keep = max(mb_[4] for mb_ in mem_)
                stf_r, scale = stf_cache.get(ps.stf, dti)
                t1 = perf_counter()
                cg = gv[:, :keep] * scale if stf_r is None else \
                    fftconvolve(gv[:, :keep], stf_r[None, :], mode="full", axes=-1)[:, :keep] * dti
                c['conv'] += perf_counter() - t1
                t1 = perf_counter()
                mem = np.array([mb_[:4] for mb_ in mem_], dtype=np.int64)
                H = np.array([mb_[5] for mb_ in mem_], dtype=np.float64)
                K = np.array([mb_[6:13] for mb_ in mem_], dtype=np.float64)
                if fused:
                    fused(buf, K, np.ascontiguousarray(cg), mem, H)
                else:
                    for q, mb_ in enumerate(mem_):
                        Z2q, Z1q, A0q, T2q, T1q, cq, sq = mb_[6:13]
                        zv = Z2q * cg[5] + Z1q * cg[2] - A0q * cg[0]
                        rv = Z2q * cg[6] + Z1q * cg[3] - A0q * cg[1]
                        tv = T2q * cg[7] + T1q * cg[4]
                        for cc_, comp in enumerate((zv, -sq * rv - cq * tv, -cq * rv + sq * tv)):
                            zz = np.convolve(comp[:keep], mb_[5])
                            buf[mb_[0], cc_, mb_[1] + mb_[2]:mb_[1] + mb_[2] + mb_[3]] += zz[mb_[2]:mb_[2] + mb_[3]]
                c['add'] += perf_counter() - t1
        tot = np.zeros_like(buf) if rank == 0 else None
        t1 = perf_counter()
        if use_mpi and nprocs > 1:
            comm.Reduce(buf, tot, op=smod.MPI.SUM, root=0)
        else:
            tot = buf
        c['send'] += perf_counter() - t1
        if rank == 0:
            t1 = perf_counter()
            for m, i in enumerate(ids):
                st = stations[i]; n_ = int(nout[m])
                st.add_to_response(tot[m, 0, :n_], tot[m, 1, :n_], tot[m, 2, :n_],
                                   tmin + np.arange(n_) * dt_sta[m], tmin, tmax)
                if writer:
                    _timed_write(writer, st, int(i), c, t_begin)
                if writer_mode == 'progressive' and writer:
                    st.clear_response()
            c['recv'] += perf_counter() - t1
    hm.close(); hg.close()
    if rank == 0 and writer:
        writer.close()
    total = perf_counter() - t_begin
    if rank == 0 and showProgress:
        print(f"[Stage 2 tensor] {nsta} stations x {nsrc} sources: {total:.1f} s (read {c['read']:.1f}, "
              f"combine {c['combine']:.1f}, conv {c['conv']:.1f}, add {c['add']:.1f})", flush=True)
    _perf_dump("stage2_tensor", {k: [v] for k, v in c.items()}, total)
    return c
