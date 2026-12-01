"""Shared model and helpers of the run_inter tests (not collected by pytest).

A small DRM box under twelve sources of different depths, mechanisms and source
time functions, a coarse FK setup (FK), the environment variables the tests
clear (ENV), a writer that keeps the responses in memory (_Capture) and the
relative-error helpers (_rel, _rel_diff)."""

import numpy as np
from scipy.integrate import trapezoid

import shakermaker.shakermaker as sm
from shakermaker.crustmodel import CrustModel
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.sl_extensions import DRMBox
from shakermaker.stationlistwriter import StationListWriter
from shakermaker.stf_extensions import Discrete

FK = dict(dt=0.01, nfft=256, dk=0.2, tb=40, smth=1, sigma=2)
ENV = ("SM_S2_GROUP", "SM_S2_ORDER", "SM_S2_FUSED", "SM_S2_CHUNK", "SM_S2_CHUNK_MB")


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


def _model():
    crust = CrustModel(3)
    crust.add_layer(0.2, 1.32, 0.75, 2.4, 1000.0, 1000.0)
    crust.add_layer(0.8, 2.75, 1.57, 2.5, 1000.0, 1000.0)
    crust.add_layer(0.0, 5.50, 3.14, 2.5, 1000.0, 1000.0)
    rng = np.random.default_rng(3)
    src = []
    for i in range(4):
        for j in range(3):
            tr = 0.2 + 0.1 * rng.random()
            t = np.linspace(0, tr, int(tr / 0.005))
            svf = np.sin(np.pi * t / tr)
            svf /= trapezoid(svf, dx=0.005)
            src.append(PointSource([1.0 + 0.4 * i, 2.0 + 0.3 * j, 1.5 + 0.25 * j],
                                   [350 + 20 * rng.random(), 35 + 10 * rng.random(), 80 + 40 * rng.random()],
                                   tt=0.05 * i + 0.03 * j, stf=Discrete(svf * (0.5 + rng.random()), t)))
    box = DRMBox([0.3, 0.2, 0.0], [3, 3, 2], [0.005] * 3, {"name": "box"})
    return sm.ShakerMaker(crust, FaultSource(src, {"name": "f"}), box)


def _rel(a, b):
    worst = peak = 0.0
    for i in b:
        assert np.allclose(a[i][3], b[i][3], rtol=0, atol=1e-9), f"time grid of station {i}"
        for k in range(3):
            worst = max(worst, np.abs(a[i][k] - b[i][k]).max())
            peak = max(peak, np.abs(b[i][k]).max())
    return worst / peak


def _rel_diff(a, b, pairs):
    """Worst error of the difference of two stations, relative to its peak."""
    worst = 0.0
    for i, j in pairs:
        for k in range(3):
            da, db_ = a[i][k] - a[j][k], b[i][k] - b[j][k]
            worst = max(worst, np.abs(da - db_).max() / max(np.abs(db_).max(), 1e-300))
    return worst
