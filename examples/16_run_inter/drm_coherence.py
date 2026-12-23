# 16 - DRM box with Green's functions interpolated (run_inter) against the exact engine (run).
#
# A DRM box turns the difference between its two layers of nodes into forces, so neighbouring
# nodes must stay coherent. This example drives a small DRM box (2.5 m elements) with a 2 x 2
# patch of point sources and compares run_inter, tensor scheme (depths exact, cubic
# interpolation in distance), against run(), one Green's function per pair. run_inter runs on
# the whole box; run() (seconds per pair here) only on the nodes of its middle vertical section,
# both layers (39 nodes), where the two are compared.
# Metric: error of the difference between every interior node and its nearest exterior node,
# per frequency band. Figure: run_inter_drm_coherence.png.
#
#   python drm_coherence.py              (or: mpirun -n 4 python drm_coherence.py)
# 2026-11-02; 2026-11-30 the current accuracy rule (freq_cut and eps_v defaults)

import os
import tempfile

import numpy as np

from shakermaker import shakermaker as sm
from shakermaker.crustmodel import CrustModel
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.sl_extensions import DRMBox
from shakermaker.station import Station
from shakermaker.stationlist import StationList
from shakermaker.stationlistwriter import StationListWriter
from shakermaker.stf_extensions.gaussian import Gaussian

HERE = os.path.dirname(os.path.abspath(__file__))
FK = dict(dt=0.005, nfft=1024, tb=100, dk=0.1, kc=30.0, sigma=2, taper=0.9, pmax=1, smth=1)
TMAX, BAND = 4.0, 10.0
# The current accuracy rule: freq_cut (2.5 x f_err) and eps_v (1e-3) at their defaults; dh_min 10 m resolves every
# distance cell of this box (40 m left 72 cells above eps_v)
INTER = dict(scheme="tensor", f_err=BAND, dh_min=0.010)


def crust():
    """Four layers: 200 m at Vs 0.75 km/s, 800 m at 1.57 km/s, 14.5 km at 3.14 km/s, half-space."""
    c = CrustModel(4)
    c.add_layer(0.200, 1.32, 0.75, 2.40, 1000.0, 1000.0)
    c.add_layer(0.800, 2.75, 1.57, 2.50, 1000.0, 1000.0)
    c.add_layer(14.50, 5.50, 3.14, 2.50, 1000.0, 1000.0)
    c.add_layer(0.000, 7.00, 4.00, 2.67, 1000.0, 1000.0)
    return c


def fault():
    """2 x 2 point sources, 250 m apart on a plane dipping 40 degrees, centred at 2 km depth."""
    st, dp = np.deg2rad(358.0), np.deg2rad(40.0)
    srcs = []
    for i in range(2):
        for j in range(2):
            a, b = (i - 0.5) * 0.25, (j - 0.5) * 0.25
            xyz = [a * np.cos(st) - b * np.cos(dp) * np.sin(st), a * np.sin(st) + b * np.cos(dp) * np.cos(st),
                   2.0 + b * np.sin(dp)]
            stf = Gaussian(t0=0.12, freq=50.0, M0=1.0 / 4, derivative=False)
            srcs.append(PointSource(xyz, [358.0, 40.0, 113.0], tt=np.hypot(a, b) / 2.5, stf=stf))
    return FaultSource(srcs, {"name": "patch"})


def box():
    return DRMBox([1.5, 1.5, 0.0], [8, 8, 4], [0.0025, 0.0025, 0.0025], {"name": "box"})


def section(b):
    """Indices, coordinates and interior flags of the nodes in the middle vertical plane of the box."""
    xyz = np.array([b.get_station_by_id(i).x for i in range(b.nstations)])
    inner = np.array([b.get_station_by_id(i).is_internal for i in range(b.nstations)])
    sec = np.flatnonzero(np.isclose(xyz[:, 1], np.median(xyz[:, 1])))
    return sec, xyz[sec], inner[sec]


class Keep(StationListWriter):
    """The responses in memory, by receiver index; name is the output name (several ruptures need distinct ones)."""

    def __init__(self, name="unused"):
        super().__init__(name)
        self.v = {}

    def initialize(self, station_list, num_samples, tmin=None, tmax=None, dt=None, writer_mode=None):
        pass

    def write_metadata(self, metadata):
        pass

    def write_station(self, station, index):
        z, e, n, t = station.get_response()
        self.v[index] = np.array([z, e, n])

    def close(self):
        pass


def run(kind, db):
    if sm.rank == 0:
        os.makedirs(os.path.dirname(db), exist_ok=True)
    if sm.use_mpi:
        sm.comm.Barrier()
    b = box()
    sec = section(b)[0]
    if kind == "inter":
        receivers = b
    else:
        receivers = StationList([Station(np.array(b.get_station_by_id(i).x), internal=b.get_station_by_id(i).is_internal,
                                         metadata={"name": f"node{i}"}) for i in sec], {"name": "section"})
    model = sm.ShakerMaker(crust(), fault(), receivers)
    w = Keep()
    kw = dict(writer=w, writer_mode="progressive", showProgress=False, tmin=0.0, tmax=TMAX, **FK)
    if kind == "inter":
        model.run_inter(stage="all", h5_database_name=db, **INTER, **kw)
    else:
        model._crust.depth_tol = 1e-6          # every receiver at its own depth, as in run_inter
        model.run(**kw)
    if sm.rank != 0:
        return None, None
    n = min(v.shape[1] for v in w.v.values())
    vel = np.stack([w.v[i][:, :n] for i in range(receivers.nstations)])
    return (vel[sec] if kind == "inter" else vel), b          # both on the section nodes


def layer_difference_error(vel, ref, xyz, inner, f_lo, f_hi):
    """Median error of (interior - nearest exterior) against the reference, band [f_lo, f_hi]."""
    ii, oo = np.flatnonzero(inner), np.flatnonzero(~inner)
    pair = oo[np.argmin(np.linalg.norm(xyz[ii][:, None, :] - xyz[oo][None, :, :], axis=2), axis=1)]
    nt = min(vel.shape[-1], ref.shape[-1])
    f = np.fft.rfftfreq(2 * nt, FK["dt"])
    m = (f >= f_lo) & (f <= f_hi)

    def band(x):
        return np.fft.irfft(np.fft.rfft(x[..., :nt], 2 * nt, axis=-1) * m, 2 * nt, axis=-1)[..., :nt]

    d, dr = band(vel[ii] - vel[pair]), band(ref[ii] - ref[pair])
    return float(np.median(np.sqrt(np.sum((d - dr) ** 2, axis=(1, 2)) / np.sum(dr ** 2, axis=(1, 2)))))


if __name__ == "__main__":
    work = tempfile.mkdtemp(prefix="run_inter_example_") if sm.rank == 0 else None
    if sm.use_mpi:
        work = sm.comm.bcast(work, root=0)
    res = {k: run(k, os.path.join(work, k, "gf")) for k in ("exact", "inter")}
    if sm.rank == 0:
        ref, b = res["exact"]
        bands = [(0.1, 2.5), (2.5, 5.0), (5.0, 7.5), (7.5, 10.0)]
        _, xyz, inner = section(b)
        err = [layer_difference_error(res["inter"][0], ref, xyz, inner, *bb) for bb in bands]
        print("inter: " + "  ".join(f"{bb[0]:.1f}-{bb[1]:.1f} Hz {100 * e:7.2f} %" for bb, e in zip(bands, err)))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = np.arange(len(bands))
        fig, ax = plt.subplots(figsize=(5.2, 2.8))
        ax.bar(x, [100 * e for e in err], 0.5, color="#c0392b", label="run_inter, tensor scheme")
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{a:g}-{c:g} Hz" for a, c in bands])
        ax.set_ylabel("error of the DRM layer\ndifference (median, %)"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(HERE, "run_inter_drm_coherence.png"), dpi=150)
        assert max(err) < 0.05, err
        print("PASS")
