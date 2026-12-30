"""The run profiler (shakermaker/profiler.py).

run_inter on the small model of run_inter_common with the profiler on writes one group
per run to the record next to the output, with the phases and counters the stages keep;
the motions are bit-identical to a run with the profiler off (the default), which writes
nothing; the record reads back, prints and compares; deep mode keeps the write timeline;
ranks with different counters line up by name; showProgress=False prints no tree; the
passes of a multi-pass Stage 2 add up to one stage."""

import os

import h5py
import numpy as np
import pytest

from shakermaker import profiler as prof
from tests.engine.run_inter_common import FK, _Capture, _model

KW = dict(eps_v=1e-2, eps_s=5e-2, store="f32", showProgress=False, tmin=0.0, tmax=2.0, **FK)


def _run_inter(db, stage2="time"):
    m = _model()
    w = _Capture(db + ".h5drm")
    m.run_inter(stage="all", h5_database_name=db, scheme="tensor", stage2=stage2, backend="cpu", writer=w, **KW)
    return w.data


def _same(a, b):
    return all(np.array_equal(a[i][k], b[i][k]) for i in a for k in range(4))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = {}
    p = prof.PROFILER
    mode = p.mode
    try:
        p.mode = "on"
        d = tmp_path_factory.mktemp("on")
        out["on"] = _run_inter(str(d / "gf"))
        out["on_record"] = str(d / "gf.smprof.h5")
        p.mode = "off"
        d = tmp_path_factory.mktemp("off")
        out["off"] = _run_inter(str(d / "gf"))
        out["off_dir"] = str(d)
        p.mode = "deep"
        d = tmp_path_factory.mktemp("deep")
        out["deep"] = _run_inter(str(d / "gf"), stage2="freq")
        out["deep_record"] = str(d / "gf.smprof.h5")
    finally:
        p.mode = mode
    return out


def test_record_written_next_to_the_output(runs):
    assert os.path.exists(runs["on_record"])
    with h5py.File(runs["on_record"], "r") as f:
        ids = list(f["runs"])
        assert len(ids) == 1 and ids[0].endswith("_run_inter")
        g = f["runs"][ids[0]]
        assert set(g["phases"]) == {"stage1_gf", "stage2_time"}
        assert g.attrs["nsources"] == 12 and g.attrs["nreceivers"] == 137
        assert g.attrs["eps_v"] == pytest.approx(1e-2) and g.attrs["wall_s"] > 0
        assert g.attrs["plan_stage1_s"] > 0
        s1 = g["phases/stage1_gf"]
        assert s1.attrs["wall_s"] > 0 and "core" in s1 and s1["core"].attrs["wall_max"] > 0
        assert list(s1.attrs["units"]) == ["gf", "core_call"] and s1.attrs["n_units"][0] > 0
        s2 = g["phases/stage2_time"]
        assert set(s2) >= {"read", "conv", "add", "core"}
        assert g["ranks/stage2_time"].shape[0] == 1                       # one rank, one row
        assert "wall" in list(g["ranks/stage2_time"].attrs["columns"])
        assert np.isfinite(g["peak_rss_mb"][()]).all() and g["peak_rss_mb"][0] > 0


def test_off_writes_nothing_and_changes_nothing(runs):
    assert not [f for f in os.listdir(runs["off_dir"]) if f.endswith(".smprof.h5")]
    assert _same(runs["on"], runs["off"])


def test_record_reads_back_and_prints(runs):
    rec = prof.read_record(runs["on_record"])
    assert [s["name"] for s in rec["stages"]] == ["stage1_gf", "stage2_time"]
    assert rec["stages"][0]["units"]["core_call"] > 0
    text = prof.format_record(rec)
    assert "stage1_gf" in text and "per unit" in text and "planner" in text and "peak RSS" in text
    diff = prof.format_diff(rec, prof.read_record(runs["deep_record"]))
    assert "stage2_time" in diff and "stage2_freq" in diff and "stage2: time -> freq" in diff


def test_deep_keeps_the_write_timeline(runs):
    with h5py.File(runs["deep_record"], "r") as f:
        g = f["runs"][list(f["runs"])[0]]
        assert "series/stage2_freq/write_timeline" in g
        assert g["series/stage2_freq/write_timeline"].shape == (137, 3)
        assert set(g["phases"]) == {"stage1_gf", "stage2_freq"}


def test_record_path():
    assert prof.record_path("out/box.h5drm") == "out/box.smprof.h5"
    assert prof.record_path("run/gf") == "run/gf.smprof.h5"
    assert prof.record_path(None) == "shakermaker.smprof.h5"


def test_peak_rss_is_measured():
    assert prof._peak_rss_mb() > 1.0


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("SM_PROFILE", raising=False)
    assert prof.Profiler().mode == "off" and not prof.Profiler().enabled
    monkeypatch.setenv("SM_PROFILE", "on")
    assert prof.Profiler().enabled and not prof.Profiler().deep


def test_ranks_with_different_counters_line_up_by_name():
    # rank 3 read a decimated slot (upsample), rank 1 kept nothing but the wall time
    rows = [dict(read=1.0, add=2.0, wall=3.0), dict(wall=0.5),
            dict(read=0.5, add=1.0, wall=2.0), dict(read=0.2, upsample=0.7, add=0.1, wall=1.5)]
    keys, table = prof._table(rows)
    assert keys == ["read", "add", "upsample"]
    assert table.shape == (4, 4) and table[1].tolist() == [0.0, 0.0, 0.0, 0.5]
    assert table[3].tolist() == [0.2, 0.1, 0.7, 1.5] and table[:, -1].max() == 3.0


def test_counters_kept_by_one_rank_are_not_an_imbalance():
    # rank 0 dispatches and writes, the three workers run the core: min and mean over the ranks that kept each
    rows = [dict(core=0.0, dispatch=4.0, write=1.0, wall=5.0), dict(core=3.8, wall=4.9),
            dict(core=4.0, wall=4.9), dict(core=3.6, wall=4.9)]
    keys, table = prof._table(rows)
    r = prof._reduce(keys, table)
    assert r["core"]["ranks_kept"] == 3 and r["core"]["wall_min"] == 3.6 and abs(r["core"]["wall_mean"] - 3.8) < 1e-12
    assert r["dispatch"]["ranks_kept"] == 1 and r["dispatch"]["wall_mean"] == 4.0 and r["dispatch"]["slowest_rank"] == 0
    assert r["write"] == dict(wall_max=1.0, wall_min=1.0, wall_mean=1.0, slowest_rank=0, ranks_kept=1)
    rec = dict(header=dict(engine="run_inter", wall_s=5.0, nprocs=4), peak_rss_mb=[],
               stages=[dict(name="stage1_gf", wall_s=5.0, wall_mean_s=4.925, counters=r, units={}, extra={})])
    text = prof.format_record(rec)
    assert "dispatch                   4.00" in text and "rank 0 only" in text and "slowest" not in text


def test_passes_of_a_stage_add_up_rank_by_rank():
    a = prof._stage("s", *prof._table([dict(read=1.0, wall=3.0), dict(read=2.0, wall=2.0)]), {"pair": 5}, {"nf": 7})
    b = prof._stage("s", *prof._table([dict(read=1.0, wall=1.0), dict(up=0.5, wall=4.0)]), {"pair": 5}, {"nf": 8})
    s = prof._merge(prof._merge(a, b), b)
    assert s["columns"] == ["read", "up", "wall"] and s["ranks"].tolist() == [[3.0, 0.0, 5.0], [2.0, 1.0, 10.0]]
    assert s["wall_s"] == 10.0 and s["units"] == {"pair": 15} and s["extra"] == {"nf": 7, "passes": 3}


def test_two_passes_of_stage2_freq_write_one_stage(runs, tmp_path, monkeypatch):
    db = os.path.join(runs["off_dir"], "gf")
    monkeypatch.setattr(prof.PROFILER, "mode", "deep")
    monkeypatch.setenv("SM_PROFILE_FILE", str(tmp_path / "two.smprof.h5"))
    m = _model()
    ws = [_Capture(str(tmp_path / f"r{k}")) for k in range(2)]
    m.run_inter(stage=2, h5_database_name=db, scheme="tensor", stage2="freq", backend="cpu",
                ruptures=[(m._source, w) for w in ws], resources={"mem_gb": 0.003}, **KW)       # one rupture per pass
    rec = prof.read_record(str(tmp_path / "two.smprof.h5"))
    assert [s["name"] for s in rec["stages"]] == ["stage2_freq"]
    st = rec["stages"][0]
    assert st["extra"]["passes"] == 2 and st["units"]["pair"] == 2 * 12 * 137
    assert rec["series"]["stage2_freq/write_timeline"].shape == (2 * 137, 3)
    assert _same(ws[0].data, ws[1].data)


def test_a_failed_write_leaves_no_run(tmp_path):
    path = str(tmp_path / "bad.smprof.h5")
    st = prof._stage("s", *prof._table([dict(read=1.0, wall=1.0)]), {}, {})
    rec = dict(run="x", header=dict(wall_s=1.0), stages=[st, st], series={}, peak_rss_mb=[1.0])
    with pytest.raises(ValueError):                                        # the same stage twice
        prof.write_record(rec, path)
    with h5py.File(path, "r") as f:
        assert len(f["runs"]) == 0


def test_show_false_writes_the_record_without_printing(tmp_path, capsys):
    p = prof.PROFILER
    mode = p.mode
    try:
        p.mode = "on"
        p.begin("run", show=False, nsources=1)
        p.stage("run", {"core": 0.5}, 0.6, units={"pair": 2})
        rec = p.end(str(tmp_path / "box.h5drm"))
    finally:
        p.mode = mode
    assert capsys.readouterr().out == ""
    assert os.path.exists(tmp_path / "box.smprof.h5") and rec["stages"][0]["columns"] == ["core", "wall"]
    assert prof.read_record(str(tmp_path / "box.smprof.h5"))["header"]["nsources"] == 1
