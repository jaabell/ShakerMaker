"""Calls into the FK core (shakermaker/core) shared by run() and run_inter.

call_core      one core.subgreen call for one (source, receiver) pair (run()).
_subtrav_t0    the t0 that subgreen returns for one pair, without computing it (Stage 2).
_STFCache      source time functions resampled onto the Stage 2 grid.
_win_run       relaunch a callable in a 64 MB stack thread on Windows.
"""

import logging
import sys
import threading

import numpy as np

from shakermaker import core

_logger = logging.getLogger(__name__)

# Windows change: the default Windows thread stack is ~1 MB, which is not
# enough for the Fortran FK core with large nfft (e.g. 16384 needs ~4 MB).
# _win_run() relaunches a callable in a 64 MB thread on Windows only.
# On Linux/macOS it is a transparent no-op (calls fn directly).
_WIN_STACK_SIZE = 64 * 1024 * 1024  # 64 MB


def _win_run(fn, *args, **kwargs):
    """Call fn(*args, **kwargs) in a 64 MB stack thread on Windows only."""
    if sys.platform != 'win32':
        return fn(*args, **kwargs)
    result = [None]
    error  = [None]
    def _target():
        threading.current_thread()._sm_large_stack = True
        try:
            result[0] = fn(*args, **kwargs)
        except Exception as exc:
            error[0] = exc
    old_size = threading.stack_size()
    try:
        threading.stack_size(_WIN_STACK_SIZE)
        t = threading.Thread(target=_target)
        t.start()
        t.join()
    finally:
        threading.stack_size(old_size)
    if error[0] is not None:
        raise error[0]
    return result[0]


class _STFCache:
    """Source time functions resampled onto the Stage 2 grid, one per (STF, dt).

    dt is the pair's own t[1] - t[0], which differs from the nominal dt in the last
    bits and can change the length of the resampled STF by one sample; keying on the
    exact value reproduces stf.convolve exactly (a handful of distinct values per run).
    """

    def __init__(self):
        self._c = {}

    def get(self, stf, dt):
        hit = self._c.get((id(stf), dt))
        if hit is not None and hit[0] is stf:
            return hit[1]
        if len(stf.data) == 1:
            r = (None, stf.data[0])
        else:
            from scipy.interpolate import interp1d
            t_r = np.arange(stf.t[0], stf.t[-1] + dt, dt)
            r = (interp1d(stf.t, stf.data, bounds_error=False, fill_value=0.0)(t_r), None)
        self._c[(id(stf), dt)] = (stf, r)
        return r


def _subtrav_t0(crust_for, z_src, z_rec, x, tbdt, cache):
    """t0 that subgreen / subgreen2 return for one pair (same float32 casts and flip).

    crust_for(z_src, z_rec) gives the model split at both depths; cache keeps the
    core arguments of each depth pair.
    """
    key = (float(z_src), float(z_rec))
    args = cache.get(key)
    if args is None:
        aux = crust_for(z_src, z_rec)
        mb = aux.nlayers
        src = aux.get_layer(z_src) + 1
        rcv = aux.get_layer(z_rec) + 1
        a = np.asarray(aux.a, dtype=np.float32); d = np.asarray(aux.d, dtype=np.float32)
        if rcv > src:
            src, rcv = mb - src + 2, mb - rcv + 2
            a, d = a[::-1].copy(), d[::-1].copy()
        args = cache[key] = (mb, a, d, src, rcv)
    mb, a, d, src, rcv = args
    tt0 = core.subtrav(mb, a, d, src, rcv, np.float32(x))
    return np.float32(np.float32(tt0) - tbdt)


def call_core(dt, nfft, tb, nx, sigma, smth, wc1, wc2, pmin, pmax, dk, kc, taper, crust, psource, station,
              verbose=False, xmax=0.0, fcut=None):
    """core.subgreen for one (source, receiver) pair; returns tdata, z, e, n, t0.

    crust is the model already split at the source and receiver depths.
    xmax > 0 sets the wavenumber step dk*pi/xmax when larger than x and hs
    (a common k grid for every distance of one (zs, zr)); 0 keeps the
    step of this call alone.
    fcut (Hz): frequencies above 1.4*fcut are not computed, cosine taper from
    fcut; None or 0 = up to Nyquist.
    """
    mb = crust.nlayers

    if verbose:
        print("call_core")
        print(f"        psource.x = {psource.x}")
        print(f"        station.x = {station.x}")

    src = crust.get_layer(psource.x[2]) + 1   # fortran starts in 1, not 0
    rcv = crust.get_layer(station.x[2]) + 1   # fortran starts in 1, not 0

    stype = 2  # Source type double-couple, compute up and down going wave
    updn = 0
    d = crust.d
    a = crust.a
    b = crust.b
    rho = crust.rho
    qa = crust.qa
    qb = crust.qb

    pf = psource.angles[0]
    df = psource.angles[1]
    lf = psource.angles[2]
    sx = psource.x[0]
    sy = psource.x[1]
    rx = station.x[0]
    ry = station.x[1]
    x = np.sqrt((sx-rx)**2 + (sy - ry)**2)

    message = ('call_core - calling core.subgreen\n\tmb: {}\n\tsrc: {}\n\trcv: {}\n'
               '\tstype: {}\n\tupdn: {}\n\td: {}\n\ta: {}\n\tb: {}\n\trho: {}\n\tqa: {}\n\tqb: {}\n'
               '\tdt: {}\n\tnfft: {}\n\ttb: {}\n\tnx: {}\n\tsigma: {}\n\tsmth: {}\n\twc1: {}\n\twc2: {}\n'
               '\tpmin: {}\n\tpmax: {}\n\tdk: {}\n\tkc: {}\n\ttaper: {}\n\tx: {}\n\tpf: {}\n\tdf: {}\n'
               '\tlf: {}\n\tsx: {}\n\tsy: {}\n\trx: {}\n\try: {}\n\t'
               .format(mb, src, rcv, stype, updn, d, a, b, rho, qa, qb, dt, nfft, tb, nx, sigma, smth, wc1,
                       wc2, pmin, pmax, dk, kc, taper, x, pf, df, lf, sx, sy, rx, ry))
    _logger.debug(message)
    if verbose:
        print(message)

    tdata, z, e, n, t0 = core.subgreen(mb, src, rcv, stype, updn, d, a, b, rho, qa, qb, dt, nfft, tb, nx, sigma,
                                       smth, wc1, wc2, pmin, pmax, dk, kc, taper, x, pf, df, lf, sx, sy, rx, ry,
                                       float(xmax), float(fcut or 0.0))

    _logger.debug(f'call_core - core.subgreen returned: z_size {len(z)}')

    return tdata, z, e, n, t0
