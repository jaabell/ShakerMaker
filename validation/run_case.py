# Runs validation cases with one or more engines and writes _output/<case>_<engine>.npz.
#
#   python validation/run_case.py <case> [engine]        # every engine of the case when none is given
#   mpirun -n 4 python validation/run_case.py --tier fast|all
#
# Every rank runs the same loop; rank 0 writes the files. Cases whose reference is not present print
# "SKIP <case>: reference not present" and are not run. The outputs hold t, names, zen (receivers, 3, samples) in
# ShakerMaker units (z, e, n), wall_s and, for the interpolation case, exact (the exact-shift reference).

import csv
import inspect
import os
import sys
import time

os.environ.setdefault("SHAKERMAKER_NO_BANNER", "1")

import numpy as np
from scipy.integrate import trapezoid

from shakermaker import shakermaker
from shakermaker.crustmodel import CrustModel
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.sl_extensions import DRMBox
from shakermaker.station import Station
from shakermaker.stationlist import StationList
from shakermaker.stationlistwriter import StationListWriter
from shakermaker.stf_extensions import Discrete
from shakermaker.stf_extensions.gaussian import Gaussian

from compare import OUTPUT, case_files, case_tmax, load_config, selected_receivers, skip_reason


class Capture(StationListWriter):
    """Keeps every station response in memory (rank 0 only)."""

    def initialize(self, station_list, num_samples, tmin=None, tmax=None, dt=None, writer_mode=None):
        self.data = {}

    def write_metadata(self, metadata):
        pass

    def write_station(self, station, index):
        z, e, n, t = station.get_response()
        self.data[index] = (np.array(z), np.array(e), np.array(n), np.array(t))

    def close(self):
        pass


def rupture_sources(path):
    """Point sources of an FFSP realization (best realization), the way a production DRM run builds them: the
    subfault slip-rate shape is the unit-area STF times its moment in 1e15 N m; positions in the frame of the FFSP source."""
    from scipy.integrate import trapezoid
    from shakermaker.ffspsource import FFSPSource
    src = FFSPSource.from_hdf5(path)
    src.subfaults = src.best_realization
    sub = src.get_subfaults()
    x0, y0 = 359958.1764612976 / 1e3, 6294124.525366314 / 1e3
    dip, strike = np.radians(src.params["dip"]), np.radians(src.params["strike"])
    x_cf = x0 - src.subfaults["z"].min() / 1e3 / np.tan(dip) - src.params["fault_width"] / 2 * np.cos(dip)
    y_cf = y0 - src.params["fault_width"] / 2 * np.sin(strike)
    x0 += x0 - x_cf
    y0 += y0 - y_cf
    mu, area = 2500.0 * 3140.0 ** 2, src.area * 1e6                   # Pa, m2
    points = []
    for i in range(src.subfaults["npts"]):
        tr = sub["rise_time"][i]
        tp, te = 0.15 * tr, 0.7 * tr
        t = np.linspace(0, tr, max(int(tr / 0.005), 2))
        svf = np.zeros(len(t))
        a, b, c = t < tp, (t >= tp) & (t < te), t >= te
        svf[a] = t[a] / tp * np.sqrt(1.0 + 100.0 / tp**2) * np.sin(np.pi * t[a] / (2 * tp))
        svf[b] = np.sqrt(1.0 + 100.0 / t[b]**2)
        svf[c] = np.sqrt(1.0 + 100.0 / t[c]**2) * np.sin(5 / 3 * np.pi * (tr - t[c]) / tr)
        svf /= trapezoid(svf, dx=0.005)
        points.append(PointSource([sub["x"][i] / 1e3 + y0, sub["y"][i] / 1e3 + x0, sub["z"][i] / 1e3],
                                  [sub["strike"][i], sub["dip"][i], sub["rake"][i]], tt=sub["rupture_time"][i],
                                  stf=Discrete(svf * sub["slip"][i] * mu * area / 1e15, t)))
    return points


def build_sw4_model(config, case):
    medium = config["media"][case["medium"]]
    sigma = case.get("sigma", medium["sigma"])                       # a case may use another Gaussian width
    crust = CrustModel(len(medium["layers"]))
    for thickness, vp, vs, rho in medium["layers"]:
        crust.add_layer(thickness, vp, vs, rho, 1000.0, 1000.0)
    angles, m0_point = config["sources"]["angles"], config["sources"]["m0_point"]
    if case.get("rupture_env"):
        sources = rupture_sources(os.environ[case["rupture_env"]])
    elif case["source"] in medium["source_depth_km"]:
        z_source = medium["source_depth_km"][case["source"]]
        sources = [PointSource([0.0, 0.0, z_source], angles,
                               stf=Gaussian(t0=6 * sigma, freq=1 / sigma, M0=m0_point / 1e15, derivative=False))]
    else:
        rows = list(csv.DictReader(open(case_files(case)[2])))
        sources = [PointSource([float(r["north_km"]), float(r["east_km"]), float(r["depth_km"])], angles, tt=float(r["tr_s"]),
                               stf=Gaussian(t0=6 * sigma, freq=1 / sigma, M0=float(r["m0_nm"]) / 1e15, derivative=False))
                   for r in rows]
    north0, east0 = case.get("origin_km", [0.0, 0.0])               # the receivers file is relative to this point
    stations = [Station([float(r["north_km"]) + north0, float(r["east_km"]) + east0, float(r["depth_km"])],
                        metadata={"name": r["name"]}) for r in selected_receivers(case)]
    model = shakermaker.ShakerMaker(crust, FaultSource(sources, {"name": case["source"]}),
                                    StationList(stations, {"name": case["medium"]}))
    return model, crust, case_tmax(config, case)


def build_box_model():
    """Layered crust, six point sources at three depths, DRM box of 3 x 3 x 2 elements of 5 m."""
    crust = CrustModel(3)
    crust.add_layer(0.2, 1.32, 0.75, 2.4, 1000.0, 1000.0)
    crust.add_layer(0.8, 2.75, 1.57, 2.5, 1000.0, 1000.0)
    crust.add_layer(0.0, 5.50, 3.14, 2.5, 1000.0, 1000.0)
    rng = np.random.default_rng(3)
    sources = []
    for i in range(2):
        for j in range(3):
            rise = 0.2 + 0.1 * rng.random()
            t = np.linspace(0, rise, int(rise / 0.005))
            svf = np.sin(np.pi * t / rise)
            svf /= trapezoid(svf, dx=0.005)
            sources.append(PointSource([1.0 + 0.4 * i, 2.0 + 0.3 * j, 1.5 + 0.25 * j],
                                       [350 + 20 * rng.random(), 35 + 10 * rng.random(), 80 + 40 * rng.random()],
                                       tt=0.05 * i + 0.03 * j, stf=Discrete(svf * (0.5 + rng.random()), t)))
    box = DRMBox([0.3, 0.2, 0.0], [3, 3, 2], [0.005] * 3, {"name": "box"})
    return shakermaker.ShakerMaker(crust, FaultSource(sources, {"name": "sources"}), box), crust


def inter_parameters():
    return inspect.signature(shakermaker.ShakerMaker.run_inter).parameters


def engine_available(engine_config):
    need = engine_config.get("needs_parameter")
    return need is None or need in inter_parameters()


def run_engine(model, crust, engine_config, fixed, db, extra):
    """One engine on one model; fixed: arguments of the core and of the time window."""
    kwargs = {k: v for k, v in engine_config.items() if k not in ("method", "needs_parameter")}
    kwargs.update(extra)                         # the case's own run_inter arguments win over the engine's
    kwargs.setdefault("stage2", "time")          # the variants without stage2 are the time path
    if engine_config["method"] == "run":
        crust.depth_tol = 1e-6
        if engine_config.get("same_cut"):            # run() with the FK cut of the run_inter variants of the case
            original = shakermaker.ShakerMaker._call_core

            def cut_core(self, *args, **kw):
                kw["fcut"] = extra["freq_cut"]
                return original(self, *args, **kw)
            shakermaker.ShakerMaker._call_core = cut_core
        try:
            model.run(**fixed)
        finally:
            if engine_config.get("same_cut"):
                shakermaker.ShakerMaker._call_core = original
    else:
        model.run_inter(stage="all", h5_database_name=db, **kwargs, **fixed)


def common_grid(t, trace, tmin, dt, nout):
    from exact_reference import place_exact
    return place_exact(np.asarray(trace), float(t[0]), tmin, dt, nout)


def run_one(config, name, engine, comm_rank):
    case, engine_config = config["cases"][name], config["engines"][engine]
    if not engine_available(engine_config):
        if comm_rank == 0:
            print(f"SKIP {name} {engine}: run_inter has no '{engine_config['needs_parameter']}' parameter")
        return
    gf_dir = os.path.join(OUTPUT, "gf")
    db = os.path.join(gf_dir, f"{name}_{engine}")
    if comm_rank == 0:
        os.makedirs(gf_dir, exist_ok=True)
        for old in os.listdir(gf_dir):
            if old.startswith(f"{name}_{engine}_"):
                os.remove(os.path.join(gf_dir, old))
    if comm_rank == 0:
        for stale in (f"{name}_{engine}.npz", f"{name}_{engine}.notrun.txt"):
            if os.path.exists(os.path.join(OUTPUT, stale)):
                os.remove(os.path.join(OUTPUT, stale))
    barrier()
    writer = Capture("unused")
    if case["kind"] == "sw4":
        model, crust, tmax = build_sw4_model(config, case)
        fk = {**config["fk"], **case.get("fk", {})}
        fixed = dict(writer=writer, writer_mode="progressive", tmin=0.0, tmax=tmax, showProgress=False, **fk)
        extra = case.get("inter", {})
        dt, tmin = fk["dt"], 0.0
        names = [s.metadata["name"] for s in model._receivers]
    else:
        model, crust = build_box_model()
        fixed = dict(writer=writer, writer_mode="progressive", tmin=0.0, tmax=case["tmax"], showProgress=False,
                     dt=case["dt"], nfft=case["nfft"], tb=case["tb"], dk=case["dk"], smth=1, sigma=2)
        extra = case["inter"]
        dt, tmin, tmax = case["dt"], 0.0, case["tmax"]
        names = [f"node{i}" for i in range(model._receivers.nstations)]
    start = time.perf_counter()
    run_engine(model, crust, engine_config, fixed, db, extra)
    wall = time.perf_counter() - start
    if comm_rank != 0:
        return
    index = sorted(writer.data)
    assert len(index) == len(names), (len(index), len(names))
    nout = int(np.floor((tmax - tmin) / dt + 1e-9))
    t = tmin + np.arange(nout) * dt
    if case["kind"] == "sw4":
        # run() returns each station on its own time window: put all of them on [0, tmax)
        zen = np.stack([np.stack([np.interp(t, writer.data[i][3], c, left=0.0, right=c[-1]) for c in writer.data[i][:3]])
                        for i in index]).astype(np.float32)
        arrays = {}
    else:
        zen = np.stack([common_grid(writer.data[i][3], writer.data[i][:3], tmin, dt, nout) for i in index])
        arrays = {}
        if engine_config["method"] == "run_inter":
            from exact_reference import exact_reference
            arrays["exact"] = exact_reference(model, db, dt, case["tb"], tmin, nout)
    assert np.all(np.isfinite(zen)), "NaN or inf in the response"
    np.savez_compressed(os.path.join(OUTPUT, f"{name}_{engine}.npz"), t=t, names=np.array(names), zen=zen,
                        components=np.array(["z", "e", "n"]), wall_s=wall, **arrays)
    print(f"{name} {engine}: {len(index)} receivers, {zen.shape[-1]} samples, wall {wall:.1f} s")


def barrier():
    try:
        from mpi4py import MPI
        MPI.COMM_WORLD.Barrier()
    except ImportError:
        pass


def main(argv):
    config = load_config()
    try:
        from mpi4py import MPI
        rank = MPI.COMM_WORLD.Get_rank()
    except ImportError:
        rank = 0
    if len(argv) >= 2 and argv[0] == "--tier":
        names = [n for n, c in config["cases"].items() if argv[1] == "all" or c["tier"] == argv[1]]
        engines = None
    elif argv:
        names, engines = [argv[0]], ([argv[1]] if len(argv) > 1 else None)
    else:
        print(__doc__)
        return
    for name in names:
        case = config["cases"][name]
        reason = skip_reason(case)
        if reason:
            if rank == 0:
                print(f"SKIP {name}: {reason}")
            continue
        for engine in engines or case["engines"]:
            if engine in case.get("skip", {}):
                continue
            try:
                run_one(config, name, engine, rank)
            except Exception as error:               # one broken case never stops the suite
                reason = (f"the case or its medium lacks the key {error}" if isinstance(error, KeyError)
                          else f"{type(error).__name__}: {error}")
                if rank == 0:
                    import traceback
                    traceback.print_exc()
                    os.makedirs(OUTPUT, exist_ok=True)
                    with open(os.path.join(OUTPUT, f"{name}_{engine}.notrun.txt"), "w") as f:
                        f.write(reason)
                    print(f"NOT RUN {name} {engine} ({reason})")


if __name__ == "__main__":
    main(sys.argv[1:])
