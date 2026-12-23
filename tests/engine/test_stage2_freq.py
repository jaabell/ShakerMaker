"""run_inter scheme='tensor', stage2='freq' against an exact reference and the time path.

The model: a four-layer crust, DRM box of 331 nodes at 5 m, 16 point sources in
layer 3 with discrete STFs of 0.4-0.8 s and rupture times 0-2 s, band 12.5 Hz at
dt 0.005 (freq_cut 15.625: decimated database, q = 4, as production at 25 Hz), zfp20.

The exact reference is the time path with ideal node reconstruction, head overwritten,
the STF convolution of stage2_tensor (not cut at nkeep: the step of a cut trace would
ring back into the record once shifted) and every pair placed with an exact FFT phase
shift instead of the 4-tap Lagrange interpolation. The frequency path must match it to
round-off; the time path differs from both by the Lagrange placement error (~3e-4).
Metric: worst max |dif| / peak per trace (traces above 1e-3 of the global peak), after
a brick-wall low-pass at 1.4 freq_cut (the band the core computes).
"""

import copy
import os

import h5py
import numpy as np
from scipy.integrate import trapezoid
import pytest

import shakermaker.shakermaker as sm
from shakermaker.crustmodel import CrustModel
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.gf_database import COMPS, stencil4
from shakermaker.sl_extensions import DRMBox
from shakermaker.stage2_freq import fft_size
from tests.engine.run_inter_common import _Capture

FMAX, DT, TMAX = 12.5, 0.005, 10.0
FREQ_CUT = 1.25 * FMAX
FK = dict(dt=DT, nfft=4096, tb=200, dk=0.1, taper=0.9, smth=1, sigma=2, pmax=1, kc=30)
RUN = dict(scheme='tensor', f_err=FMAX, freq_cut=FREQ_CUT, dh_min=0.020 * 20.0 / FMAX, dh0=0.064, eps_v=0.01,
           eps_s=0.05, store='zfp20', decimate=True, tmin=0.0, tmax=TMAX, showProgress=False, **FK)


def _fault(seed=7, tt_shift=0.0):
    """16 point sources on fixed positions; mechanisms, STFs and rupture times drawn from seed."""
    from shakermaker.stf_extensions import Discrete
    rng = np.random.default_rng(seed)
    src = []
    for i in range(4):
        for j in range(4):
            tr = 0.4 + 0.4 * rng.random()
            t = np.linspace(0, tr, max(int(tr / 0.005), 2))
            svf = np.sin(np.pi * t / tr) ** 2
            svf /= trapezoid(svf, dx=t[1] - t[0])
            src.append(PointSource([4.0 + 0.3 * i, -0.5 + 0.3 * j, 3.0 + 0.2 * j],
                                   [10 + 20 * rng.random(), 60 + 20 * rng.random(), 90 + 30 * rng.random()],
                                   tt=0.5 * i + 0.1 * j + tt_shift, stf=Discrete(svf * (0.5 + rng.random()), t)))
    return FaultSource(src, {"name": f"f{seed}"})


def _crust():
    crust = CrustModel(4)
    crust.add_layer(0.200, 1.32, 0.75, 2.40, 1000.0, 1000.0)
    crust.add_layer(0.800, 2.75, 1.57, 2.50, 1000.0, 1000.0)
    crust.add_layer(14.50, 5.50, 3.14, 2.50, 1000.0, 1000.0)
    crust.add_layer(0.000, 7.00, 4.00, 2.67, 1000.0, 1000.0)
    return crust


def _model(fault=None):
    box = DRMBox([0.0, 0.0, 0.0], [6, 6, 3], [0.005] * 3, {"name": "box"})
    return sm.ShakerMaker(_crust(), fault or _fault(), box)


# three ruptures on the positions of the model: other mechanisms, STFs and rupture times
RUPTURES = ((21, 0.0), (22, 0.4), (23, 0.9))


def _traces(data):
    return {i: np.vstack(v[:3]) for i, v in data.items()}


def _reference(m, db):
    """Exact reference: time path with ideal reconstruction and exact placement."""
    from scipy import fft as sfft
    from scipy.interpolate import interp1d
    from scipy.signal import fftconvolve
    import hdf5plugin  # noqa: F401
    hm = h5py.File(db + "_map.h5", "r"); hg = h5py.File(db + "_gf.h5", "r")
    gt = hm["tensor"]; nkeep = int(gt.attrs["nkeep"]); q = int(gt.attrs["decim"])
    grids = [dict(zs=gt[f"g{gi}"]["zs"][:], dh=gt[f"g{gi}"]["dh"][:], zr=float(gt[f"g{gi}"].attrs["zr"]),
                  off=int(gt[f"g{gi}"].attrs["offset"])) for gi in range(int(gt.attrs["ngrids"]))]
    zr_lev = gt["zr_lev"][:]
    by_level = {(round(g["zr"], 9), round(float(g["zs"][0]), 9)): gi for gi, g in enumerate(grids)}
    ds, dsh = hg["tdata"], hg["thead"]
    srcs = [m._source.get_source_by_id(i) for i in range(m._source.nsources)]
    nsta = m._receivers.nstations
    rx = np.array([m._receivers.get_station_by_id(i).x for i in range(nsta)])
    r_lev = np.array([int(np.argmin(np.abs(zr_lev - z))) for z in rx[:, 2]])
    nout = len(np.arange(0.0, TMAX, DT))
    for ps in srcs:
        ps.stf.dt = DT
    dur = max(ps.stf.t[-1] - ps.stf.t[0] + DT for ps in srcs)
    n_fft = fft_size(DT, 0.0, TMAX, nkeep, ds.shape[-1], q, dur)
    nodes = {}

    def node(s_):
        if s_ not in nodes:
            g = np.asarray(ds[s_][COMPS], dtype=np.float64)
            u = sfft.irfft(q * sfft.rfft(g, n=n_fft // q, axis=-1), n=n_fft, axis=-1)[:, :nkeep]
            u[:, :dsh.shape[-1]] = dsh[s_][COMPS]
            nodes[s_] = u
        return nodes[s_]

    crusts, trav = {}, {}

    def crust_for(z_src, z_rec):
        key = (float(z_src), float(z_rec))
        if key not in crusts:
            aux = copy.deepcopy(m._crust); aux.depth_tol = 1e-6
            aux.split_at_depth(z_src); aux.split_at_depth(z_rec); crusts[key] = aux
        return crusts[key]

    tbdt = np.float32(np.float32(FK["tb"]) * np.float32(DT))
    w = 2 * np.pi * sfft.rfftfreq(n_fft, 1.0)
    out = {i: np.zeros((3, nout)) for i in range(nsta)}
    for ps in srcs:
        stf = ps.stf
        t_r = np.arange(stf.t[0], stf.t[-1] + DT, DT)
        stf_r = interp1d(stf.t, stf.data, bounds_error=False, fill_value=0.0)(t_r)
        pf, df, lf = ps.angles
        f1 = np.cos(lf)*np.cos(pf) + np.sin(lf)*np.cos(df)*np.sin(pf)
        f2 = np.cos(lf)*np.sin(pf) - np.sin(lf)*np.cos(df)*np.cos(pf)
        f3 = -np.sin(lf)*np.sin(df); n1 = -np.sin(pf)*np.sin(df); n2 = np.cos(pf)*np.sin(df); n3 = -np.cos(df)
        a2c, a2s = f1*n1 - f2*n2, f1*n2 + f2*n1
        a1c, a1s = f1*n3 + f3*n1, f2*n3 + f3*n2
        a0 = f3*n3
        az = np.arctan2(rx[:, 1] - ps.x[1], rx[:, 0] - ps.x[0])
        c1, s1, c2, s2 = np.cos(az), np.sin(az), np.cos(2*az), np.sin(2*az)
        z2 = a2c*c2 + a2s*s2; z1 = a1c*c1 + a1s*s1; t2 = a2c*s2 - a2s*c2; t1 = a1c*s1 - a1s*c1
        x = np.hypot(ps.x[0] - rx[:, 0], ps.x[1] - rx[:, 1])
        for i in range(nsta):
            j = r_lev[i]
            g = grids[by_level[(round(float(zr_lev[j]), 9), round(float(ps.x[2]), 9))]]
            kf, wd = stencil4(x[i:i + 1], g["dh"])
            gv = sum(wd[0, k] * node(g["off"] + int(kf[0]) + k) for k in range(4) if wd[0, k] != 0.0)
            cg = fftconvolve(gv, stf_r[None, :], mode="full", axes=-1) * DT
            zv = z2[i]*cg[5] + z1[i]*cg[2] - a0*cg[0]
            rv = z2[i]*cg[6] + z1[i]*cg[3] - a0*cg[1]
            tv = t2[i]*cg[7] + t1[i]*cg[4]
            tr3 = np.vstack([zv, -s1[i]*rv - c1[i]*tv, -c1[i]*rv + s1[i]*tv])
            t0 = sm._subtrav_t0(crust_for, ps.x[2], zr_lev[j], np.float32(x[i]), tbdt, trav)
            mu = (ps.tt + np.float64(t0)) / DT
            m0 = int(np.floor(mu))
            sh = sfft.irfft(sfft.rfft(tr3, n=n_fft, axis=-1) * np.exp(-1j * w * (mu - m0)), n=n_fft, axis=-1)
            k0 = max(0, -m0); nw = min(n_fft - k0, nout - (m0 + k0))
            if nw > 0:
                out[i][:, m0 + k0:m0 + k0 + nw] += sh[:, k0:k0 + nw]
    hm.close(); hg.close()
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    db = str(tmp_path_factory.mktemp("box") / "gf")
    out = {}
    w = _Capture(db + "_out")
    _model().run_inter(stage='all', h5_database_name=db, writer=w, stage2='time', **RUN)
    out["time"] = _traces(w.data)
    for name, kw in {"freq": {}, "c128": dict(precision='complex128'), "direct": dict(node_spectrum='direct')}.items():
        w = _Capture(db + "_out")
        _model().run_inter(stage=2, h5_database_name=db, writer=w, stage2='freq', backend='cpu', **kw, **RUN)
        out[name] = _traces(w.data)
        out[name + "_t"] = {i: v[3] for i, v in w.data.items()}
    out["ref"] = _reference(_model(), db)
    out["db"] = db
    return out


def _dif(a, b, acc=False):
    """Worst max |a - b| / peak per trace, brick-wall low-passed at 1.4 freq_cut."""
    worst = peak_all = 0.0
    peaks, difs = [], []
    for i in b:
        x, y = a[i], b[i]
        if acc:
            x, y = np.diff(x, axis=-1) / DT, np.diff(y, axis=-1) / DT
        n = x.shape[-1]
        keep = int(np.floor(1.4 * FREQ_CUT * n * DT)) + 1
        x = np.fft.irfft(np.fft.rfft(x, axis=-1)[:, :keep], n=n, axis=-1)
        y = np.fft.irfft(np.fft.rfft(y, axis=-1)[:, :keep], n=n, axis=-1)
        peaks.append(np.abs(y).max()); difs.append(np.abs(x - y).max())
        peak_all = max(peak_all, peaks[-1])
    for p, d in zip(peaks, difs):
        if p > 1e-3 * peak_all:
            worst = max(worst, d / p)
    return worst


def test_output_grid(runs):
    for i, t in runs["freq_t"].items():
        assert np.array_equal(t, np.arange(len(t)) * DT)


def test_freq_matches_exact_reference(runs):
    assert _dif(runs["freq"], runs["ref"]) <= 1e-5
    assert _dif(runs["freq"], runs["ref"], acc=True) <= 1e-5


def test_time_path_differs_by_lagrange_placement(runs):
    # the 4-tap Lagrange placement only (2e-5 measured); before the STF was sampled with dt it was 3e-4
    d = _dif(runs["time"], runs["freq"])
    assert 2e-6 <= d <= 5e-5                   # 2.2e-5 measured


def test_complex64_as_complex128(runs):
    assert _dif(runs["freq"], runs["c128"]) <= 1e-6


def test_direct_node_spectrum(runs):
    d = _dif(runs["direct"], runs["freq"])
    assert 3e-5 <= d <= 1e-3


def test_freq_needs_tensor_scheme(tmp_path):
    with pytest.raises(ValueError):
        _model().run_inter(stage=2, h5_database_name=str(tmp_path / "gf"), scheme='grid', stage2='freq')


def test_plan_without_checkpoints(runs, tmp_path):
    from shakermaker.stage2_freq import stage2_freq
    m = _model()
    m._crust.depth_tol = 1e-6
    w = _Capture(str(tmp_path / "out"))
    stage2_freq(m, runs["db"], dt=DT, nfft=FK["nfft"], tb=FK["tb"], tmin=0.0, tmax=TMAX, writer=w,
                plan={"stage2": {"checkpoint_fraction": 0.0}}, showProgress=False)
    assert not os.path.exists(str(tmp_path / "out") + ".ckpt")
    got = _traces(w.data)
    assert all(np.array_equal(got[i], runs["freq"][i]) for i in got)


def test_plan_with_receiver_blocks_is_refused(runs):
    from shakermaker.stage2_freq import stage2_freq
    with pytest.raises(ValueError):
        stage2_freq(_model(), runs["db"], dt=DT, nfft=FK["nfft"], tb=FK["tb"], tmin=0.0, tmax=TMAX,
                    plan={"stage2": {"receivers_per_proc": 1}}, showProgress=False)


def test_resume_level_decisions():
    from shakermaker.stage2_freq import resume_level
    assert resume_level([("missing", -1)] * 3, "d") == 0
    assert resume_level([("ok", 4)] * 3, "d") == 4
    with pytest.raises(ValueError, match="different generations"):
        resume_level([("ok", 4), ("ok", 2), ("ok", 4)], "d")           # one rank an older generation
    with pytest.raises(ValueError, match="different generations"):
        resume_level([("ok", 4), ("missing", -1)], "d")                 # one file missing
    with pytest.raises(ValueError, match="another run"):
        resume_level([("ok", 4), ("other", -1)], "d")


class _StopAtFirstLevel(Exception):
    pass


def _interrupted(db, out, plan=None, model=None):
    """stage2_freq stopped after its first source depth level: the checkpoint stays in <out>.ckpt."""
    import shakermaker.stage2_freq as s2
    m = model or _model()
    m._crust.depth_tol = 1e-6
    saved = s2._after_level
    s2._after_level = lambda r, li: (_ for _ in ()).throw(_StopAtFirstLevel())
    try:
        with pytest.raises(_StopAtFirstLevel):
            s2.stage2_freq(m, db, dt=DT, nfft=FK["nfft"], tb=FK["tb"], tmin=0.0, tmax=TMAX, writer=_Capture(out),
                           plan=plan, showProgress=False)
    finally:
        s2._after_level = saved


def test_resume_refuses_a_checkpoint_of_another_run(runs, tmp_path):
    from shakermaker.stage2_freq import stage2_freq
    out = str(tmp_path / "out")
    _interrupted(runs["db"], out)
    assert os.path.exists(out + ".ckpt")
    m = _model()
    m._crust.depth_tol = 1e-6
    ps = m._source.get_source_by_id(5)
    ps.angles[0] += 1.0                                       # same counts and shapes, another mechanism
    with pytest.raises(ValueError, match="another run"):
        stage2_freq(m, runs["db"], dt=DT, nfft=FK["nfft"], tb=FK["tb"], tmin=0.0, tmax=TMAX, writer=_Capture(out),
                    resume=True, showProgress=False)
    w = _Capture(out)                                         # the same run resumes and matches the clean one
    m = _model()
    m._crust.depth_tol = 1e-6
    stage2_freq(m, runs["db"], dt=DT, nfft=FK["nfft"], tb=FK["tb"], tmin=0.0, tmax=TMAX, writer=w, resume=True,
                showProgress=False)
    got = _traces(w.data)
    assert all(np.array_equal(got[i], runs["freq"][i]) for i in got)


def _with_plan(monkeypatch, **stage2):
    """run_inter with the planner's plan changed in its stage2 entries."""
    from shakermaker import planner
    real = planner.plan_run_inter

    def plan(*args, **kw):
        p = real(*args, **kw)
        p["stage2"].update(stage2)
        return p
    monkeypatch.setattr(planner, "plan_run_inter", plan)


def test_run_inter_passes_the_plan_checkpoints(runs, tmp_path, monkeypatch):
    import shakermaker.stage2_freq as s2
    for fraction, kept in ((0.0, False), (0.05, True)):
        _with_plan(monkeypatch, checkpoint_fraction=fraction)
        out = str(tmp_path / f"out{fraction}")
        monkeypatch.setattr(s2, "_after_level", lambda r, li: (_ for _ in ()).throw(_StopAtFirstLevel()))
        with pytest.raises(_StopAtFirstLevel):
            _model().run_inter(stage=2, h5_database_name=runs["db"], writer=_Capture(out), stage2='freq', **RUN)
        assert os.path.exists(out + ".ckpt") == kept
        monkeypatch.undo()


def test_run_inter_passes_the_plan_capacity(runs, monkeypatch):
    _with_plan(monkeypatch, receiver_block=1)
    with pytest.raises(ValueError, match="blocks"):
        _model().run_inter(stage=2, h5_database_name=runs["db"], writer=_Capture(runs["db"] + "_out"), stage2='freq', **RUN)


def _one_pass(db, tmp_path, **kw):
    ws = [_Capture(str(tmp_path / f"rup{k}")) for k in range(len(RUPTURES))]
    _model().run_inter(stage=2, h5_database_name=db, stage2='freq',
                       ruptures=[(_fault(*r), w) for r, w in zip(RUPTURES, ws)], **dict(RUN, **kw))
    return [_traces(w.data) for w in ws]


def _separate(db, **kw):
    out = []
    for r in RUPTURES:
        w = _Capture(db + "_out")
        _model(_fault(*r)).run_inter(stage=2, h5_database_name=db, writer=w, stage2='freq', **dict(RUN, **kw))
        out.append(_traces(w.data))
    return out


def _worst(a, b):
    return max(np.abs(x[i] - y[i]).max() / np.abs(y[i]).max() for x, y in zip(a, b) for i in y)


@pytest.mark.parametrize("precision, tol", [("complex128", 1e-12), ("complex64", 1e-6)])
def test_ruptures_in_one_pass(runs, tmp_path, precision, tol):
    one = _one_pass(runs["db"], tmp_path, precision=precision)
    sep = _separate(runs["db"], precision=precision)
    assert _worst(one, sep) <= tol
    assert _worst(one[1:], one[:1]) > 0.1                 # the ruptures do differ


def test_ruptures_in_several_passes(runs, tmp_path):
    from shakermaker.stage2_freq import stage2_freq
    m = _model()
    m._crust.depth_tol = 1e-6
    ws = [_Capture(str(tmp_path / f"p{k}")) for k in range(len(RUPTURES))]
    stage2_freq(m, runs["db"], dt=DT, nfft=FK["nfft"], tb=FK["tb"], tmin=0.0, tmax=TMAX,
                ruptures=[(_fault(*r), w) for r, w in zip(RUPTURES, ws)],
                plan={"stage2": {"ruptures_per_pass": 2}}, showProgress=False)
    assert _worst([_traces(w.data) for w in ws], _one_pass(runs["db"], tmp_path)) <= 1e-6


def test_rupture_errors(runs, tmp_path):
    db, w = runs["db"], _Capture(str(tmp_path / "e"))
    base = [_fault(21).get_source_by_id(i) for i in range(16)]
    moved = FaultSource([PointSource(np.array(ps.x) + (0.001 if i == 5 else 0.0), ps.angles, tt=ps.tt, stf=ps.stf)
                         for i, ps in enumerate(base)], {"name": "moved"})
    fewer = FaultSource([_fault(22).get_source_by_id(i) for i in range(15)], {"name": "fewer"})
    for bad in ([(_fault(21), w), (moved, w)], [(_fault(21), w), (fewer, w)]):
        with pytest.raises(ValueError):
            _model().run_inter(stage=2, h5_database_name=db, stage2='freq', ruptures=bad, **RUN)
    good = [(_fault(21), w)]
    for kw in (dict(writer=w), dict(stage2='time'), dict(stage='all')):
        args = dict(dict(RUN, stage=2, stage2='freq', ruptures=good), **kw)
        with pytest.raises(ValueError):
            _model().run_inter(h5_database_name=db, **args)
    with pytest.raises(ValueError):
        _model().run_inter(stage=2, h5_database_name=db, stage2='freq', ruptures=[], **RUN)


def _shifted(fault, dx):
    """The fault's point sources moved by dx km in x (every one of them)."""
    pts = [fault.get_source_by_id(i) for i in range(fault.nsources)]
    return FaultSource([PointSource(np.array(ps.x) + np.array([dx, 0.0, 0.0]), ps.angles, tt=ps.tt, stf=ps.stf)
                        for ps in pts], {"name": "shifted"})


def test_ruptures_checked_against_the_model(runs, tmp_path):
    db = runs["db"]
    with pytest.raises(ValueError, match="not those of the model"):             # one rupture, moved
        _model().run_inter(stage=2, h5_database_name=db, stage2='freq',
                           ruptures=[(_shifted(_fault(21), 0.002), _Capture(str(tmp_path / "a")))], **RUN)
    moved = [(_shifted(_fault(seed), 0.002), _Capture(str(tmp_path / f"b{seed}"))) for seed in (21, 22)]
    with pytest.raises(ValueError, match="not those of the model"):             # all moved alike
        _model().run_inter(stage=2, h5_database_name=db, stage2='freq', ruptures=moved, **RUN)


def test_several_ruptures_need_their_own_writers(runs, tmp_path):
    db = runs["db"]
    w1, w2 = _Capture(str(tmp_path / "w1")), _Capture(str(tmp_path / "w2"))
    cases = (([(_fault(21), w1), (_fault(22), None)], "writer=None"),
             ([(_fault(21), w1), (_fault(22), w1)], "one writer object"),
             ([(_fault(21), w1), (_fault(22), _Capture(str(tmp_path / "w1")))], "same output file"))
    for ruptures, match in cases:
        with pytest.raises(ValueError, match=match):
            _model().run_inter(stage=2, h5_database_name=db, stage2='freq', ruptures=ruptures, **RUN)
    _model().run_inter(stage=2, h5_database_name=db, stage2='freq', ruptures=[(_fault(21), None)], **RUN)
    _model().run_inter(stage=2, h5_database_name=db, stage2='freq', ruptures=[(_fault(21), w2)], **RUN)


def test_run_inter_plans_the_ruptures(runs, tmp_path, monkeypatch):
    import shakermaker.stage2_freq as s2
    ruptures = [(_fault(*r), _Capture(str(tmp_path / f"r{k}"))) for k, r in enumerate(RUPTURES)]
    plan = _model().run_inter(stage=2, h5_database_name=runs["db"], stage2='freq', ruptures=ruptures,
                              dry_run=True, **RUN)
    assert plan["problem"]["n_ruptures"] == len(RUPTURES) and plan["stage2"]["ruptures_per_pass"] >= 1
    _with_plan(monkeypatch, ruptures_per_pass=1)                  # a budget of one rupture per pass
    calls, real = [], s2.stage2_freq

    def counted(*args, **kw):
        calls.append(len(kw.get("ruptures") or []))
        return real(*args, **kw)
    monkeypatch.setattr(s2, "stage2_freq", counted)
    ws = [_Capture(str(tmp_path / f"p{k}")) for k in range(len(RUPTURES))]
    _model().run_inter(stage=2, h5_database_name=runs["db"], stage2='freq',
                       ruptures=[(_fault(*r), w) for r, w in zip(RUPTURES, ws)], **RUN)
    assert calls == [len(RUPTURES)] + [1] * len(RUPTURES)        # run_inter's call, then one pass per rupture
    monkeypatch.undo()
    assert _worst([_traces(w.data) for w in ws], _one_pass(runs["db"], tmp_path)) <= 1e-6
