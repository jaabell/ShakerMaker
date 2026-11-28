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

from compare import OUTPUT, case_files, load_config, reference_present, selected_receivers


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


def build_sw4_model(config, case):
    medium = config["media"][case["medium"]]
    sigma = medium["sigma"]
    crust = CrustModel(len(medium["layers"]))
    for thickness, vp, vs, rho in medium["layers"]:
        crust.add_layer(thickness, vp, vs, rho, 1000.0, 1000.0)
    angles, m0_point = config["sources"]["angles"], config["sources"]["m0_point"]
    if case["source"] in medium["source_depth_km"]:
        z_source = medium["source_depth_km"][case["source"]]
        sources = [PointSource([0.0, 0.0, z_source], angles,
                               stf=Gaussian(t0=6 * sigma, freq=1 / sigma, M0=m0_point / 1e15, derivative=False))]
    else:
        rows = list(csv.DictReader(open(case_files(case)[2])))
        sources = [PointSource([float(r["north_km"]), float(r["east_km"]), float(r["depth_km"])], angles, tt=float(r["tr_s"]),
                               stf=Gaussian(t0=6 * sigma, freq=1 / sigma, M0=float(r["m0_nm"]) / 1e15, derivative=False))
                   for r in rows]
    stations = [Station([float(r["north_km"]), float(r["east_km"]), float(r["depth_km"])], metadata={"name": r["name"]})
                for r in selected_receivers(case)]
    model = shakermaker.ShakerMaker(crust, FaultSource(sources, {"name": case["source"]}),
                                    StationList(stations, {"name": case["medium"]}))
    return model, crust, medium["tmax"]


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
            svf /= np.trapz(svf, dx=0.005)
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
    if engine_config["method"] == "run":
        crust.depth_tol = 1e-6
        model.run(**fixed)
    else:
        model.run_inter(stage="all", h5_database_name=db, **kwargs, **extra, **fixed)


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
    barrier()
    writer = Capture("unused")
    if case["kind"] == "sw4":
        model, crust, tmax = build_sw4_model(config, case)
        fk = config["fk"]
        fixed = dict(writer=writer, writer_mode="progressive", tmin=0.0, tmax=tmax, showProgress=False, **fk)
        extra = {}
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
            arrays["exact"] = exact_reference(model, db, dt, case["tb"], tmin, nout,
                                            pair_step=engine_config.get("stage2", "time") == "time")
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
        if not reference_present(case):
            if rank == 0:
                print(f"SKIP {name}: reference not present")
            continue
        for engine in engines or case["engines"]:
            if engine in case.get("skip", {}):
                continue
            run_one(config, name, engine, rank)


if __name__ == "__main__":
    main(sys.argv[1:])
