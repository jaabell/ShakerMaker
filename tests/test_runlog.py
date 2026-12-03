"""The Esmeralda run-database hook (shakermaker/_runlog.py).

Zero cost when esmeralda_runlog is absent/inactive (the common case, and the
only one exercised elsewhere in this suite): run() and run_inter() must not
even notice. A fake stand-in then checks what gets reported and under which
keys, without needing the real package or a Slurm job.
"""
import os

import numpy as np
import pytest

import shakermaker.shakermaker as sm_mod
from shakermaker.crustmodel import CrustModel
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.shakermaker import ShakerMaker
from shakermaker.station import Station
from shakermaker.stationlist import StationList
from shakermaker.stationlistwriter import StationListWriter
from shakermaker.stf_extensions.gaussian import Gaussian

FK = dict(dt=0.02, nfft=256, dk=0.2, tb=40, smth=1)


class _FakeRunlog:
    """Records every update()/add_analysis() call; never raises."""

    def __init__(self):
        self.updates = []
        self.analyses = []

    def update(self, d):
        self.updates.append(d)

    def add_analysis(self, d):
        self.analyses.append(d)


class _Capture(StationListWriter):
    def initialize(self, station_list, num_samples, tmin=None, tmax=None, dt=None, writer_mode=None):
        self.data = {}

    def write_metadata(self, metadata):
        pass

    def write_station(self, station, index):
        z, e, n, t = station.get_response()
        self.data[index] = tuple(np.array(v) for v in (z, e, n, t))

    def close(self):
        pass


def _one_pair_model():
    crust = CrustModel(2)
    crust.add_layer(1.0, 4.0, 2.0, 2.5, 1000.0, 1000.0)
    crust.add_layer(0.0, 6.0, 3.5, 2.7, 1000.0, 1000.0)
    src = FaultSource([PointSource([0.0, 0.0, 2.0], [0.0, 90.0, 0.0],
                                   stf=Gaussian(t0=0.3, freq=5.0, M0=1.0))], {})
    sta = StationList([Station([5.0, 0.0, 0.0], metadata={"name": "a"})], {})
    return ShakerMaker(crust, src, sta)


@pytest.fixture
def fake_runlog(monkeypatch):
    fake = _FakeRunlog()
    monkeypatch.setattr(sm_mod, "esmeralda_runlog", fake)
    return fake


def test_run_is_unaffected_when_runlog_is_absent():
    # The default in this suite: esmeralda_runlog is not importable (or the
    # real package is present but inactive, no ESMERALDA_RUNLOG_DIR), so
    # shakermaker._runlog.esmeralda_runlog is the no-op stand-in. run() must
    # complete exactly as if the hook did not exist.
    _one_pair_model().run(writer=None, showProgress=False, **FK)


def test_run_inter_is_unaffected_when_runlog_is_absent(tmp_path):
    db = str(tmp_path / "gf.h5")
    out = _Capture("unused")
    _one_pair_model().run_inter(h5_database_name=db, writer=out, showProgress=False, **FK)
    assert 0 in out.data


def test_run_reports_model_options_and_analysis(fake_runlog, tmp_path):
    writer = _Capture(str(tmp_path / "out.h5"))
    open(writer.filename, "wb").close()          # run() never writes here (_Capture.close is a no-op); os.path.getsize needs a real file
    _one_pair_model().run(writer=writer, showProgress=False, **FK)

    model_updates = [u["model"] for u in fake_runlog.updates if "model" in u]
    assert model_updates, "run() must report a 'model' update"
    m = model_updates[0]
    assert m["n_stations"] == 1 and m["n_sources"] == 1 and m["n_crust_layers"] == 2
    assert m["dt"] == FK["dt"] and m["nfft"] == FK["nfft"] and m["mpi_ranks"] == 1

    options_updates = [u["options"] for u in fake_runlog.updates if "options" in u]
    assert any(o.get("engine") == "run" and o.get("dk") == FK["dk"] for o in options_updates)

    assert len(fake_runlog.analyses) == 1
    seg = fake_runlog.analyses[0]
    assert seg["kind"] == "run" and seg["steps"] == 1
    assert set(seg["phases_s"]) == {"green_function", "convolution", "comm", "io"}
    assert all(v >= 0.0 for v in seg["phases_s"].values())

    io_updates = [u["io"] for u in fake_runlog.updates if "io" in u]
    assert io_updates and io_updates[0]["bytes_written"] >= 0


def test_run_inter_reports_model_options_and_analysis(fake_runlog, tmp_path):
    db = str(tmp_path / "gf.h5")
    out = _Capture("unused")
    _one_pair_model().run_inter(h5_database_name=db, writer=out, showProgress=False, **FK)

    options_updates = [u["options"] for u in fake_runlog.updates if "options" in u]
    assert any(o.get("engine") == "run_inter" and o.get("scheme") == "tensor" for o in options_updates)

    run_inter_segs = [a for a in fake_runlog.analyses if a.get("kind") == "run_inter"]
    assert len(run_inter_segs) == 1
    assert run_inter_segs[0]["wall_s"] >= 0.0
    assert run_inter_segs[0]["unresolved_cells"] >= 0   # this coarse 1-pair model may leave near-field cells unresolved

    io_updates = [u["io"] for u in fake_runlog.updates if "io" in u]
    assert io_updates and io_updates[0]["bytes_written"] > 0   # the GF database was written


def test_noop_runlog_shim_never_raises():
    from shakermaker._runlog import esmeralda_runlog
    # Real behavior when esmeralda_runlog is not installed: both calls are
    # no-ops, whatever is passed.
    esmeralda_runlog.update({"anything": 1})
    esmeralda_runlog.add_analysis({"anything": 2})
