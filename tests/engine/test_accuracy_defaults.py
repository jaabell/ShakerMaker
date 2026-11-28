"""Accuracy rule of run_inter: defaults, warnings, unresolved cells, Stage 2 parameter check."""

import glob
import json
import os

import h5py
import pytest

import shakermaker.shakermaker as sm
from shakermaker import run_inter_tensor as rt
from tests.engine.run_inter_common import FK, ENV, _Capture, _model

BAND = 4.0


@pytest.fixture(autouse=True)
def clean_env():
    for k in ENV:
        os.environ.pop(k, None)


def _stage1(tmp_path, **kw):
    db = str(tmp_path / "gf")
    args = dict(stage=1, h5_database_name=db, scheme='tensor', showProgress=False, tmin=0.0, tmax=2.0,
                store="f32", f_err=BAND, **FK)
    args.update(kw)
    _model().run_inter(**args)
    return db


def test_defaults_are_the_accurate_ones(tmp_path):
    db = _stage1(tmp_path)
    with h5py.File(db + "_map.h5", "r") as hm:
        at = hm["tensor"].attrs
        assert at["freq_cut"] == pytest.approx(2.5 * BAND)
        assert at["eps_v"] == pytest.approx(1e-3)
        assert int(at["nfft"]) == FK["nfft"] and int(at["tb"]) == FK["tb"]


def test_explicit_freq_cut_and_zero_are_kept(tmp_path):
    (tmp_path / "a").mkdir()
    with h5py.File(_stage1(tmp_path / "a", freq_cut=3 * BAND) + "_map.h5", "r") as hm:
        assert hm["tensor"].attrs["freq_cut"] == pytest.approx(3 * BAND)
    (tmp_path / "b").mkdir()
    with h5py.File(_stage1(tmp_path / "b", freq_cut=0) + "_map.h5", "r") as hm:
        assert hm["tensor"].attrs["freq_cut"] == 0.0


@pytest.mark.parametrize("ratio, warns", [(1.25, True), (1.99, True), (2.0, False), (2.5, False), (0, False)])
def test_warning_below_two_f_err(tmp_path, capsys, ratio, warns):
    _stage1(tmp_path, freq_cut=ratio * BAND)
    out = capsys.readouterr().out
    assert ("freq_cut = " in out and "below 2 * f_err" in out) == warns
    assert out.count("below 2 * f_err") == (1 if warns else 0)


def test_no_warning_with_the_default(tmp_path, capsys):
    _stage1(tmp_path)
    assert "below 2 * f_err" not in capsys.readouterr().out


@pytest.fixture
def unresolved(monkeypatch):
    real, calls = rt._bisect, []

    def fake(*a, **k):                         # one level reports 7 unresolved cells, 50 % off
        sel, _, _ = real(*a, **k)
        calls.append(1)
        return (sel, 7, 0.5) if len(calls) == 1 else (sel, 0, 0.0)
    monkeypatch.setattr(rt, "_bisect", fake)


def test_unresolved_above_ten_percent_raises(tmp_path, unresolved):
    with pytest.raises(ValueError) as e:
        _stage1(tmp_path, dh_min=0.005, eps_v=1e-3)
    msg = str(e.value)
    assert "7 distance cells" in msg and "dh_min = 5 m" in msg and "eps_v = 0.001" in msg and "freq_cut = 10 Hz" in msg


def test_unresolved_warn_continues_and_counts(tmp_path, unresolved, capsys, monkeypatch):
    perf = tmp_path / "perf"
    monkeypatch.setattr(sm, "_PERF_JSON_DIR", str(perf))
    db = _stage1(tmp_path, on_unresolved='warn')
    lines = [x for x in capsys.readouterr().out.splitlines() if x.strip()]
    assert lines[-1].startswith("WARNING run_inter: 7 distance cells") and "50.0 %" in lines[-1]
    rec = json.load(open(glob.glob(str(perf / "stage01_tensor_rank0000.json"))[0]))
    assert rec["unresolved_cells"] == 7 and rec["unresolved_max_error"] == pytest.approx(0.5)
    with h5py.File(db + "_map.h5", "r") as hm:
        assert hm["tensor"].attrs["stat_unresolved_cells"] == 7


def test_unresolved_below_ten_percent_only_warns(tmp_path, monkeypatch, capsys):
    real, calls = rt._bisect, []

    def fake(*a, **k):                         # one level reports 3 unresolved cells, 5 % off
        calls.append(1)
        return real(*a, **k)[0], (3 if len(calls) == 1 else 0), 0.05 if len(calls) == 1 else 0.0
    monkeypatch.setattr(rt, "_bisect", fake)
    _stage1(tmp_path)
    assert "WARNING run_inter: 3 distance cells" in capsys.readouterr().out


def test_on_unresolved_value_is_checked(tmp_path):
    with pytest.raises(ValueError, match="on_unresolved"):
        _stage1(tmp_path, on_unresolved='ignore')


@pytest.mark.parametrize("stage2", ["time", "freq"])
@pytest.mark.parametrize("change, text", [(dict(dt=0.005), "dt = 0.005"), (dict(nfft=512), "nfft = 512"),
                                          (dict(tb=20), "tb = 20"), (dict(tmax=3.0), "tmax = 3.0")])
def test_stage2_database_mismatch_raises(tmp_path, stage2, change, text):
    db = _stage1(tmp_path)
    args = dict(stage=2, h5_database_name=db, scheme='tensor', stage2=stage2, backend='cpu', writer=_Capture("x"),
                showProgress=False, tmin=0.0, tmax=2.0, f_err=BAND, **FK)
    args.update(change)
    with pytest.raises(ValueError, match="do not match the Stage 1 database") as e:
        _model().run_inter(**args)
    assert text in str(e.value)


@pytest.mark.parametrize("stage2", ["time", "freq"])
def test_stage2_shorter_tmax_and_matching_values_run(tmp_path, stage2):
    db = _stage1(tmp_path)
    w = _Capture("x")
    _model().run_inter(stage=2, h5_database_name=db, scheme='tensor', stage2=stage2, backend='cpu', writer=w,
                       showProgress=False, tmin=0.0, tmax=1.5, f_err=BAND, **FK)
    assert len(w.data) > 0
