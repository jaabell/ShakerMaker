"""Contracts for the compiled FK core (shakermaker.core).

Each test pins a bug that was fixed or a property the engine relies on:

- subtrav must trace the first-arrival ray through the layers between source
  and receiver (it used to be off by one layer when they were not adjacent);
- subgreen must not return NaN at zero epicentral distance (0/0 in the
  Bessel terms);
- the OpenMP wavenumber loop must give bit-identical results for any number
  of threads;
- one call with several distances that share the wavenumber step returns,
  for each distance, exactly what a call with that distance alone returns
  (Stage 1 batches slots on this property);
- the frequency cut leaks at most 5.3e-3 of the peak into the band (5e-4
  from 20 samples after the first arrival) on a reference pair, sigma 2 and
  freq_cut 1.25 x band: a guard against changes of the cut taper;
- the Green's functions stay within 2e-5 of the reference written by the
  core of fork master 6db339a (data/subgreen_reference.npz, gfortran 16.2 on
  Linux, python -m tests.engine.test_core_contracts run with that core); ntout
  returns the leading samples of the full trace and is rejected outside
  1..2*nfft.

Since the sum over wavenumber is a matrix product (subfk.f) the float32
accumulation runs in another order than in the reference core: tdata differs
from it by up to 1.6e-6 of the peak of each trace on these calls (8e-7 at nfft
32768), which is why the comparison has a tolerance, 2e-5 of the peak of each
trace (of the peak of the call for traces below 1e-3 of it, components that
are zero by symmetry). The reference holds the values of 9 of the 12 calls
(with the three 7-distance calls at nfft 2048 the file would exceed 1 MB).
SHA-256 of every output of the reference core are kept in the file as
provenance. The three 7-distance calls at nfft 2048 (their distances reach past
xmaxin, so no stored call shares their wavenumber step) are compared with
data/subgreen_reference_nx7.npz instead, written by the matrix-sum core itself
(python -m tests.engine.test_core_contracts nx7, gfortran on Linux): their
first 1024 samples, within 1e-6 of the peak of each trace on Linux and 4e-5
with other compilers (ifx orders the float32 operations differently).
"""

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

core = pytest.importorskip("shakermaker.core")

from shakermaker.crustmodel import CrustModel

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Three layers over a half-space, velocity increasing with depth (km, km/s).
THICK = [1.0, 1.0, 1.0, 0.0]
VP = [3.0, 4.0, 5.0, 6.0]


def _direct_ray_time(x, layers):
    """First-arrival time of the direct ray through ``layers`` = [(h, v), ...].

    Solves for the ray parameter p with bisection; exact for x = 0.
    """
    hs = np.array([h for h, _ in layers])
    vs = np.array([v for _, v in layers])
    if x == 0.0:
        return float(np.sum(hs / vs))

    def offset(p):
        s = p * vs
        return np.sum(hs * s / np.sqrt(1.0 - s * s))

    lo, hi = 0.0, (1.0 / vs.max()) * (1.0 - 1e-12)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if offset(mid) < x:
            lo = mid
        else:
            hi = mid
    p = 0.5 * (lo + hi)
    s = p * vs
    return float(np.sum(hs / (vs * np.sqrt(1.0 - s * s))))


@pytest.mark.parametrize("src_layer, x", [(2, 0.0), (3, 0.0), (4, 0.0), (4, 1.0)])
def test_subtrav_crosses_the_right_layers(src_layer, x):
    # Receiver at the surface (layer 1, 1-based); source at the top of
    # src_layer. The ray crosses layers 1 .. src_layer-1.
    tt0 = core.subtrav(len(THICK), VP, THICK, src_layer, 1, x)
    layers = list(zip(THICK[:src_layer - 1], VP[:src_layer - 1]))
    expected = _direct_ray_time(x, layers)
    assert tt0 == pytest.approx(expected, rel=1e-4), (
        f"subtrav={tt0:.6f} s, direct ray through layers 1..{src_layer - 1} "
        f"= {expected:.6f} s")


def _subgreen_loh1(x):
    # SCEC LOH.1 (elastic), source at 2 km (top of layer 3 after the split).
    d = [1.0, 1.0, 0.0]
    a = [4.0, 6.0, 6.0]
    b = [2.0, 3.464, 3.464]
    rho = [2.6, 2.7, 2.7]
    q = [10000.0, 10000.0, 10000.0]
    return core.subgreen(
        3, 3, 1, 2, 0, d, a, b, rho, q, q, 0.02, 512, 50, 1,
        2, 1, 1, 2, 0, 1, 0.1, 15.0, 0.9, x,
        0.0, 0.7853981633974483, 1.5707963267948966,
        0.0, 0.0, 0.0, x)


def test_subgreen_has_no_nan_at_zero_distance():
    tdata, z, e, n, t0 = _subgreen_loh1(0.0)
    for name, arr in (("tdata", tdata), ("z", z), ("e", e), ("n", n), ("t0", t0)):
        assert np.all(np.isfinite(arr)), f"non-finite values in {name} at x = 0"


_OMP_SNIPPET = (
    "import hashlib, sys;"
    "sys.path.insert(0, {root!r});"
    "from tests.engine.test_core_contracts import _subgreen_loh1;"
    "tdata, z, e, n, t0 = _subgreen_loh1(7.0);"
    "print(hashlib.sha256(tdata.tobytes() + t0.tobytes()).hexdigest())"
)


def _hash_with_threads(n):
    env = dict(os.environ, OMP_NUM_THREADS=str(n))
    out = subprocess.run([sys.executable, "-c", _OMP_SNIPPET.format(root=REPO_ROOT)],
                         env=env, capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[-1]


def test_openmp_thread_count_does_not_change_results():
    assert _hash_with_threads(1) == _hash_with_threads(4)


def _subgreen_loh1_multi(xs):
    # Same model as _subgreen_loh1, several distances in one call.
    d = [1.0, 1.0, 0.0]
    a = [4.0, 6.0, 6.0]
    b = [2.0, 3.464, 3.464]
    rho = [2.6, 2.7, 2.7]
    q = [10000.0, 10000.0, 10000.0]
    xs = np.asarray(xs, dtype=np.float64)
    return core.subgreen(
        3, 3, 1, 2, 0, d, a, b, rho, q, q, 0.02, 512, 50, len(xs),
        2, 1, 1, 2, 0, 1, 0.1, 15.0, 0.9, xs,
        0.0, 0.7853981633974483, 1.5707963267948966,
        0.0, 0.0, 0.0, float(xs[0]))


def test_several_distances_per_call_match_one_call_each():
    # The wavenumber step is dk*pi/max(hs, x), with hs the finite thickness of
    # the model (2 km here). Distances up to hs share it, so the kernel is
    # evaluated once for all of them and only the Bessel terms differ.
    xs = [0.0, 0.3, 0.9, 1.4, 1.95]
    tdata, _, _, _, t0 = _subgreen_loh1_multi(xs)
    for i, x in enumerate(xs):
        one, _, _, _, t0_one = _subgreen_loh1_multi([x])
        assert np.array_equal(tdata[i], one[0]), f"tdata differs at x = {x}"
        assert t0[i] == t0_one[0], f"t0 differs at x = {x}"


# ---------------------------------------------------------------------------
# Reference Green's functions: crust of tests/engine/test_run_inter.py (two
# layers over a half-space); a surface receiver and a receiver below the source
# (flipped model) with fcut 10 Hz, and the surface receiver without fcut; 1 and
# 7 distances (x = 0 among the 7: the removable singularities of J1/z and
# J2/z); nfft 512 and 2048.
REF_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "subgreen_reference.npz")
REF_XS = np.array([0.0, 0.35, 1.2, 3.7])
REF_CASES = {
    "surface_fcut10": dict(zs=1.5, zr=0.0, fcut=10.0),
    "below_fcut10": dict(zs=0.1, zr=0.6, fcut=10.0),
    "surface_nofcut": dict(zs=1.5, zr=0.0, fcut=0.0),
}
REF_NFFT, REF_DT = 1024, 0.01
REF_SETS = {1: np.array([1.2]), 7: np.array([0.0, 0.05, 0.35, 1.2, 2.2, 3.7, 4.4])}
REF_NFFTS = (512, 2048)
REF_OUTPUTS = ("tdata", "zz", "ee", "nn", "t0")
# 4e-5 off Linux: the Windows build (ifx) rounds differently from gfortran, 2.5e-5 measured on 2026-11-29
REF_TOL = 2e-5 if sys.platform.startswith("linux") else 4e-5
NX7_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "subgreen_reference_nx7.npz")
NX7_SAMPLES = 1024
NX7_TOL = 1e-6 if sys.platform.startswith("linux") else 4e-5


def _ref_crust():
    c = CrustModel(3)
    c.add_layer(0.2, 1.32, 0.75, 2.4, 1000.0, 1000.0)
    c.add_layer(0.8, 2.75, 1.57, 2.5, 1000.0, 1000.0)
    c.add_layer(0.0, 5.50, 3.14, 2.5, 1000.0, 1000.0)
    return c


def _ref_call(zs, zr, fcut, xs=REF_XS, nfft=REF_NFFT, **kw):
    c = _ref_crust()
    c.split_at_depth(zs)
    c.split_at_depth(zr)
    return core.subgreen(
        c.nlayers, c.get_layer(zs) + 1, c.get_layer(zr) + 1, 2, 0, c.d, c.a, c.b, c.rho, c.qa, c.qb,
        REF_DT, nfft, 50, len(xs), 2.0, 1, 1, 2, 0.0, 1.0, 0.3, 15.0, 0.9, xs,
        0.3, 1.1, 0.7, 0.0, 0.0, 1.0, 0.5, 4.0, fcut, **kw)


def _ref_key(name, nx, nfft):
    return f"{name}/nx{nx}/nfft{nfft}"


def _ref_stored(nx, nfft):
    """Calls whose values are in the reference file (all of them have hashes)."""
    return nx == 1 or nfft == REF_NFFTS[0]


def _within(val, ref):
    """Worst difference of every trace (last axis) over its peak, or over the peak
    of the whole array for traces below 1e-3 of it."""
    val, ref = np.asarray(val, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    peak = np.abs(ref).max(axis=-1)
    scale = np.maximum(peak, 1e-3 * peak.max())
    return float((np.abs(val - ref).max(axis=-1) / scale).max())


@pytest.mark.parametrize("nfft", REF_NFFTS)
@pytest.mark.parametrize("nx", list(REF_SETS))
@pytest.mark.parametrize("name", list(REF_CASES))
def test_subgreen_matches_reference(name, nx, nfft):
    ref = np.load(REF_DATA)
    key = _ref_key(name, nx, nfft)
    out = dict(zip(REF_OUTPUTS, _ref_call(**REF_CASES[name], xs=REF_SETS[nx], nfft=nfft)))
    for k, val in out.items():
        assert np.all(np.isfinite(val)), f"{key}: {k} has NaN"
    if _ref_stored(nx, nfft):
        for k, val in out.items():
            r = ref[f"{key}/{k}"]
            assert val.shape == r.shape and val.dtype == r.dtype, f"{key}: {k}"
            if k == "t0":
                assert np.array_equal(val, r), f"{key}: t0 differs"     # travel times: no wavenumber sum
            else:
                assert _within(val, r) <= REF_TOL, f"{key}: {k} differs by {_within(val, r):.1e} of the peak"
    else:
        nx7 = np.load(NX7_DATA)
        for k, val in out.items():
            r = nx7[f"{name}/{k}"]
            if k == "t0":
                assert np.array_equal(val, r), f"{key}: t0 differs"
            else:
                assert val.dtype == r.dtype, f"{key}: {k}"
                v = val[..., :NX7_SAMPLES]
                assert v.shape == r.shape and _within(v, r) <= NX7_TOL, \
                    f"{key}: {k} differs by {_within(v, r):.1e} of the peak"


@pytest.mark.parametrize("name", list(REF_CASES))
@pytest.mark.parametrize("ntout", [1, 333, 1024, 2047])
def test_subgreen_ntout_is_leading_samples(name, ntout):
    full, z, e, n, t0 = _ref_call(**REF_CASES[name])
    cut, zc, ec, nc, t0c = _ref_call(**REF_CASES[name], ntout=ntout)
    assert cut.shape == (len(REF_XS), 9, ntout)
    assert np.array_equal(cut, full[:, :, :ntout])
    assert np.array_equal(t0c, t0)
    # the combined traces keep their 2*nfft length: the leading samples, zeros after
    for a, b in ((zc, z), (ec, e), (nc, n)):
        assert a.shape == b.shape
        assert np.array_equal(a[:ntout], b[:ntout]) and not a[ntout:].any()


@pytest.mark.parametrize("ntout", [0, 2 * REF_NFFT + 1])
def test_subgreen_rejects_ntout_out_of_range(ntout):
    with pytest.raises(Exception):
        _ref_call(**REF_CASES["surface_fcut10"], ntout=ntout)


def test_frequency_cut_leak():
    # One pair of the V7 validation case (two layers over a half-space, source at
    # 1.5 km, surface receiver at 1.93 km; dt 0.005, nfft 1024, dk 0.05, sigma 2,
    # tb 80): freq_cut 12.5 Hz against no cut, after a brick-wall at the 10 Hz band,
    # in the first 480 samples (the motions of V7). Measured 5.2e-3 overall, in the
    # samples before the arrival (the start transient of the cut, see subfk.f), and
    # 2.1e-4 from 20 samples after it.
    c = _ref_crust()
    c.split_at_depth(1.5)
    c.split_at_depth(0.0)
    dt, nfft, tb, x = 0.005, 1024, 80, np.array([1.93])

    def call(fcut):
        td, *_ = core.subgreen(
            c.nlayers, c.get_layer(1.5) + 1, c.get_layer(0.0) + 1, 2, 0, c.d, c.a, c.b, c.rho, c.qa, c.qb,
            dt, nfft, tb, 1, 2.0, 1, 1, 2, 0.0, 1.0, 0.05, 15.0, 0.9, x,
            0.0, np.pi / 2, 0.0, 0.0, 0.0, 1.93, 0.0, 0.0, fcut)
        s = np.fft.rfft(td[0, :, :nfft].astype(np.float64), axis=-1)
        s[..., np.fft.rfftfreq(nfft, dt) > 10.0] = 0
        return np.fft.irfft(s, n=nfft, axis=-1)[:, :480]

    cut, ref = call(12.5), call(0.0)
    peak = np.abs(ref).max(axis=-1)
    ok = peak > 1e-3 * peak.max()
    d = np.abs(cut - ref)
    assert (d.max(axis=-1)[ok] / peak[ok]).max() <= 5.3e-3
    assert (d[:, tb + 20:].max(axis=-1)[ok] / peak[ok]).max() <= 5e-4


def _write_nx7():
    """data/subgreen_reference_nx7.npz from the core that is imported now: the first
    NX7_SAMPLES samples of the three 7-distance calls at nfft 2048 (t0 whole)."""
    out = {}
    for name, case in REF_CASES.items():
        for k, val in zip(REF_OUTPUTS, _ref_call(**case, xs=REF_SETS[7], nfft=REF_NFFTS[1])):
            out[f"{name}/{k}"] = val if k == "t0" else val[..., :NX7_SAMPLES]
    np.savez_compressed(NX7_DATA, **out)
    print(NX7_DATA, os.path.getsize(NX7_DATA), "bytes", "core:", core.__file__, file=sys.stderr)


if __name__ == "__main__" and sys.argv[1:] == ["nx7"]:
    _write_nx7()
elif __name__ == "__main__":
    # Write the reference with the core that is imported now: hashes of every call,
    # values of the calls _ref_stored selects.
    out = {}
    for name, case in REF_CASES.items():
        for nx, xs in REF_SETS.items():
            for nfft in REF_NFFTS:
                key = _ref_key(name, nx, nfft)
                for k, val in zip(REF_OUTPUTS, _ref_call(**case, xs=xs, nfft=nfft)):
                    assert np.all(np.isfinite(val)), key
                    out[f"{key}/{k}/sha256"] = np.array(hashlib.sha256(val.tobytes()).hexdigest())
                    if _ref_stored(nx, nfft):
                        out[f"{key}/{k}"] = val
    os.makedirs(os.path.dirname(REF_DATA), exist_ok=True)
    np.savez_compressed(REF_DATA, **out)
    print(REF_DATA, os.path.getsize(REF_DATA), "bytes", "core:", core.__file__, file=sys.stderr)
