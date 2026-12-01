# Exact-shift reference for the tensor scheme of run_inter.
#
# Same arithmetic as Stage 2 (nodes rebuilt at dt, combined in reduced time with the distance stencil, source time
# function convolved) but every pair is placed at its real arrival time with an exact FFT phase shift instead of the
# 4-tap Lagrange interpolation. Reading the Green's function database of the run being checked, it isolates the
# error of the time placement: the Lagrange taps of the time path leave ~2e-4 of the peak in velocity, a placement
# that is exact in band leaves ~1e-6.
#
#   exact_reference(model, db, dt, tb, tmin, nout, pair_step=True) -> (nstations, 3, nout) in z, e, n
#
# pair_step: the time path resamples the source time function with the pair's own step, which differs from dt in the
# last bits and moves the last sample of the function in or out; True reproduces it (isolates the time placement),
# False resamples with dt as the frequency path does (the exact reference of that path).

import copy

import h5py
import numpy as np
from scipy import fft as sfft
from scipy.signal import fftconvolve

from shakermaker import shakermaker as smod
from shakermaker.run_inter_tensor import COMPS, stencil, stencil4

try:
    import hdf5plugin  # noqa: F401  (filters of zstd and zfp databases)
except ImportError:
    pass


DEPTH_TOL = 1e-6                             # km, the run_inter default


def place_exact(trace, t_first, tmin, dt, nout):
    """trace (..., nt) whose sample k is at t_first + k dt, on the grid tmin + n dt (n < nout): exact shift."""
    out = np.zeros(trace.shape[:-1] + (nout,))
    mu = (t_first - tmin) / dt
    start = int(np.floor(mu))
    frac = mu - start
    if frac < 1e-9:
        shifted = trace
    elif frac > 1.0 - 1e-9:
        shifted, start = trace, start + 1
    else:
        n_fft = sfft.next_fast_len(trace.shape[-1] + 2 * nout)
        omega = 2 * np.pi * sfft.rfftfreq(n_fft, 1.0)
        shifted = sfft.irfft(sfft.rfft(trace, n=n_fft, axis=-1) * np.exp(-1j * omega * frac), n=n_fft, axis=-1)
    first = max(0, -start)
    count = min(shifted.shape[-1] - first, nout - (start + first))
    if count > 0:
        out[..., start + first:start + first + count] = shifted[..., first:first + count]
    return out


def exact_reference(model, db, dt, tb, tmin, nout, pair_step=True):
    hm = h5py.File(db + "_map.h5", "r", locking=False)
    hg = h5py.File(db + "_gf.h5", "r", locking=False)
    gt = hm["tensor"]
    nkeep, q, nhead, order = int(gt.attrs["nkeep"]), int(gt.attrs["decim"]), int(gt.attrs["nhead"]), int(gt.attrs["order"])
    grids = [dict(zs=gt[f"g{gi}"]["zs"][:], dh=gt[f"g{gi}"]["dh"][:], zr=float(gt[f"g{gi}"].attrs["zr"]),
                  off=int(gt[f"g{gi}"].attrs["offset"]), zmin=float(gt[f"g{gi}"].attrs["zmin"]),
                  zmax=float(gt[f"g{gi}"].attrs["zmax"])) for gi in range(int(gt.attrs["ngrids"]))]
    zr_lev = gt["zr_lev"][:]
    tdata, thead = hg["tdata"], (hg["thead"] if "thead" in hg else None)
    nsrc, nsta = model._source.nsources, model._receivers.nstations
    sources = [model._source.get_source_by_id(i) for i in range(nsrc)]
    rx = np.array([model._receivers.get_station_by_id(i).x for i in range(nsta)])
    r_lev = np.array([int(np.argmin(np.abs(zr_lev - z))) for z in rx[:, 2]])
    by_level = {(round(g["zr"], 9), round(g["zmin"], 9)): gi for gi, g in enumerate(grids) if abs(g["zmax"] - g["zmin"]) < 1e-12}

    def grid_of(j, zs):
        gi = by_level.get((round(float(zr_lev[j]), 9), round(float(zs), 9)))
        if gi is not None:
            return grids[gi]
        for g in grids:
            if abs(g["zr"] - zr_lev[j]) < 1e-9 and g["zmin"] - 1e-9 <= zs <= g["zmax"] + 1e-9:
                return g
        raise ValueError(f"source depth {zs} outside the tensor grid of z_r {zr_lev[j]}")

    n_fft = sfft.next_fast_len(4 * (nkeep + nout))
    node_cache = {}

    def node(slot):
        # nodes rebuilt at dt: ideal (band-limited) reconstruction of the decimated trace, head overwritten
        if slot not in node_cache:
            g = np.asarray(tdata[slot][COMPS], dtype=np.float64)
            if q > 1:
                spec = sfft.rfft(g, n=n_fft // q, axis=-1)
                full = np.zeros((8, n_fft // 2 + 1), np.complex128)
                full[:, :spec.shape[1]] = q * spec
                g = sfft.irfft(full, n=n_fft, axis=-1)[:, :nkeep]
                g[:, :nhead] = thead[slot][COMPS]
            node_cache[slot] = g
        return node_cache[slot]

    crust_cache, trav = {}, {}

    def crust_for(z_src, z_rec):
        key = (float(z_src), float(z_rec))
        if key not in crust_cache:
            aux = copy.deepcopy(model._crust)
            aux.depth_tol = DEPTH_TOL                  # run_inter sets it while it runs: 5 m receivers must split the layer
            aux.split_at_depth(z_src)
            aux.split_at_depth(z_rec)
            crust_cache[key] = aux
        return crust_cache[key]

    stf_cache = smod._STFCache()
    tbdt = np.float32(np.float32(tb) * np.float32(dt))
    out = np.zeros((nsta, 3, nout))
    for ps in sources:
        ps.stf.dt = dt
        phi, delta, lam = ps.angles
        f1 = np.cos(lam) * np.cos(phi) + np.sin(lam) * np.cos(delta) * np.sin(phi)
        f2 = np.cos(lam) * np.sin(phi) - np.sin(lam) * np.cos(delta) * np.cos(phi)
        f3 = -np.sin(lam) * np.sin(delta)
        n1, n2, n3 = -np.sin(phi) * np.sin(delta), np.cos(phi) * np.sin(delta), -np.cos(delta)
        a2c, a2s = f1 * n1 - f2 * n2, f1 * n2 + f2 * n1
        a1c, a1s = f1 * n3 + f3 * n1, f2 * n3 + f3 * n2
        a0 = f3 * n3
        az = np.arctan2(rx[:, 1] - ps.x[1], rx[:, 0] - ps.x[0])
        c1, s1, c2, s2 = np.cos(az), np.sin(az), np.cos(2 * az), np.sin(2 * az)
        z2, z1 = a2c * c2 + a2s * s2, a1c * c1 + a1s * s1
        t2, t1 = a2c * s2 - a2s * c2, a1c * s1 - a1s * c1
        dist = np.hypot(ps.x[0] - rx[:, 0], ps.x[1] - rx[:, 1])
        for m in range(nsta):
            j = r_lev[m]
            g = grid_of(j, ps.x[2])
            first, w = stencil4(dist[m:m + 1], g["dh"])
            first, w = int(first[0]), w[0]
            t0 = smod._subtrav_t0(crust_for, ps.x[2], zr_lev[j], np.float32(dist[m]), tbdt, trav)
            arrival = (0.0 + ps.tt) + np.float64(t0)
            step = ((dt + ps.tt) + np.float64(t0)) - arrival if pair_step else dt
            stf_r, scale = stf_cache.get(ps.stf, step)
            zi, wz = stencil(ps.x[2], g["zs"], order)             # virtual source-depth nodes, then distance
            nd = len(g["dh"])
            reduced = sum(wq * w[k] * node(g["off"] + int(iq) * nd + first + k)
                          for iq, wq in zip(zi, wz) for k in range(4) if w[k] != 0.0)
            c = reduced * scale if stf_r is None else fftconvolve(reduced, stf_r[None, :], mode="full", axes=-1)[:, :nkeep] * step
            zv = z2[m] * c[5] + z1[m] * c[2] - a0 * c[0]
            rv = z2[m] * c[6] + z1[m] * c[3] - a0 * c[1]
            tv = t2[m] * c[7] + t1[m] * c[4]
            trace = np.vstack([zv, -s1[m] * rv - c1[m] * tv, -c1[m] * rv + s1[m] * tv])
            out[m] += place_exact(trace, arrival, tmin, dt, nout)
    hm.close()
    hg.close()
    return out
