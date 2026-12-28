"""
shakermaker.py  --  ShakerMaker, the model and its two engines.

  run()        every (source, receiver) pair computed on its own by the FK core:
               the exact reference, for a few stations or for validation.
  run_inter()  Green's functions on a tensor grid of source-depth levels x
               distances per receiver depth, interpolated in distance (and
               optionally in source depth) for every pair: DRM boxes and dense
               receiver sets. Stages 0 and 1 in shakermaker/gf_database.py,
               Stage 2 in shakermaker/stage2_time.py ('time') or
               shakermaker/stage2_freq.py ('freq'); the resources come from
               shakermaker/planner.py.

Also: check_parameters (pre-run arithmetic), export_drm_geometry (STKO),
export_sw4 / export_sw4_topo (SW4 inputs) and write.

Modules behind this facade:
  core_calls.py   calls into the FK core (call_core, _subtrav_t0, _STFCache, _win_run)
  perf.py         timing counters, SM_PERF_JSON record, SM_NODE_MONITOR sampler
  profiler.py     the run profiler (opt-in, SM_PROFILE=on): phase tree printed and
                  <output>.smprof.h5 written at the end of the run

The MPI state of the whole package lives here (comm, rank, nprocs, use_mpi, MPI);
the engine modules read it from this module at call time.
"""

import copy
import os
import sys
import threading
import traceback
import logging
import numpy as np
import h5py
from time import perf_counter

from shakermaker.crustmodel import CrustModel
from shakermaker.faultsource import FaultSource
from shakermaker.stationlist import StationList
from shakermaker.stationlistwriter import StationListWriter
from shakermaker.core_calls import _STFCache, _subtrav_t0, _win_run, call_core  # noqa: F401 (re-exported)
from shakermaker.perf import _NODE_MONITOR, _eta_str, _perf_counters
from shakermaker.profiler import PROFILER
from shakermaker._runlog import esmeralda_runlog


try:
    from mpi4py import MPI
    use_mpi = True
    comm   = MPI.COMM_WORLD
    rank   = comm.Get_rank()
    nprocs = comm.Get_size()
except (ImportError, RuntimeError):
    # RuntimeError covers mpi4py installed but no MPI runtime available
    use_mpi = False
    rank   = 0
    nprocs = 1


class ShakerMaker:
    """Main ShakerMaker class: defines a model, links components,
    sets simulation parameters and executes the pipeline.

    Two engines: run() (exact, pair by pair) and run_inter() (interpolated
    Green's function database). See the module docstring.

    :param crust: Crustal model used by the simulation.
    :type crust: CrustModel
    :param source: Source model(s).
    :type source: FaultSource
    :param receivers: Receiver station(s).
    :type receivers: StationList
    """

    def __init__(self, crust, source, receivers):
        assert isinstance(crust, CrustModel), \
            "crust must be an instance of the shakermaker.CrustModel class"
        assert isinstance(source, FaultSource), \
            "source must be an instance of the shakermaker.FaultSource class"
        assert isinstance(receivers, StationList), \
            "receivers must be an instance of the shakermaker.StationList class"

        self._crust      = crust
        self._source     = source
        self._receivers  = receivers
        self._mpi_rank   = rank
        self._mpi_nprocs = nprocs
        self._logger     = logging.getLogger(__name__)

    def check_parameters(self, dt, nfft, dk, tb, tmax=100., tmin=0.,
                         sigma=2, smth=1, taper=0.9, wc1=1, wc2=2,
                         pmin=0, pmax=1, nx=1, kc=15.0,
                         n_per_wavelength=10, courant=1.0,
                         fem_fmax=None, coda=10.0):
        """Pre-run parameter check, organised around the two numbers YOU pick:
        ``dt`` (frequency band) and ``tmax`` (output window). Everything else
        (``nfft``, ``dk``, ``tb``) is *derived* from those plus the model
        geometry. Pure arithmetic (no FK run), so call it right after building
        the model::

            model = ShakerMaker(crust, fault, stations)
            model.check_parameters(dt=dt, nfft=nfft, dk=dk, tb=tb, tmax=tmax)

        The report mirrors what the FK core (``subfk.f`` / ``fk.f``) actually
        uses, and every formula is annotated with its source line:

        * ``hs`` is the **source-receiver vertical separation** (``fk.f:48``),
          NOT the total crust thickness, used for ``dk`` resolution and ``kc``.
        * ``f_max = (1-taper)*f_Nyq`` is the flat usable band (``fk.f:74``); the
          short wavelength ``lambda_min = Vs_min/f_max`` feeds the FEM mesh size.
        * the FEM stable step uses ``Vp_surf`` (the Vp of the slow ``Vs_min``
          layer, where the small elements live), NOT ``Vp_max``.

        RESULT separates *hard checks* (errors that corrupt the result) from
        *recommended changes* (it runs, but a better value exists, e.g. raising
        ``tmax`` so the surface-wave coda is not clipped).

        The returned dict carries ``passed`` and the ``recommended`` values
        (``dk``, ``tb``, ``nfft``, ``tmax``).

        :param taper: low-pass taper (same default as run()); sets f_max.
        :param n_per_wavelength: points per wavelength for the FEM mesh advice.
        :param courant: Courant number C for the FEM CFL step (C*dx/Vp_surf).
        :param fem_fmax: FEM mesh target freq (Hz); default None -> use the FK
            band f_max so the mesh matches the motion it will be driven with.
        :param coda: fixed coda margin (s) added when sizing the record. Not an
            FK parameter; only affects the recommendation.
        """
        # --- geometry (km), read straight from the model --------------------
        ns = self._source.nsources
        nr = self._receivers.nstations
        src = np.array([self._source.get_source_by_id(j).x for j in range(ns)], dtype=float)
        rec = np.array([self._receivers.get_station_by_id(i).x for i in range(nr)], dtype=float)
        tt  = np.array([self._source.get_source_by_id(j).tt for j in range(ns)], dtype=float)

        r     = np.sqrt((src[:, None, 0] - rec[None, :, 0]) ** 2 +
                        (src[:, None, 1] - rec[None, :, 1]) ** 2)         # horizontal (km)
        dz    = np.abs(src[:, None, 2] - rec[None, :, 2])                 # vertical (km)
        hs    = np.maximum(dz, 1e-6)                  # FK 'hs' = src-rcv sep (fk.f:48)
        slant = np.sqrt(r ** 2 + dz ** 2)                                # 3D (km)

        r_max    = float(r.max())
        t0_max   = float(tt.max())
        Vp_max   = float(self._crust.a.max())        # km/s
        Vs_min   = float(self._crust.b.min())        # km/s
        i_vsmin  = int(np.argmin(self._crust.b))     # slow surface layer
        Vp_surf  = float(self._crust.a[i_vsmin])     # Vp of the Vs_min layer (km/s)
        Vray     = 0.92 * Vs_min                     # Rayleigh-ish slow tail

        # per-pair arrival proxies (sizing only, not ray-traced)
        tP_pair = slant / Vp_max                          # earliest first arrival
        surf    = tt[:, None] + r / Vray                  # slow surface-wave tail
        first_arrival = float((tt[:, None] + tP_pair).min())
        last_arrival  = float(surf.max()) + coda          # end of useful signal

        def _pow2(n):  return (n & (n - 1)) == 0 and n > 0
        def _next2(x): return 1 << int(np.ceil(np.log2(max(x, 1.0))))

        # --- dt : the frequency band, and the FEM mesh it implies -----------
        f_nyq   = 1.0 / (2.0 * dt)
        f_pass  = (1.0 - taper) * f_nyq           # flat usable band edge = f_max
        dt_out  = dt / smth
        mesh_fmax = float(fem_fmax) if fem_fmax is not None else f_pass
        lam_min = Vs_min * 1000.0 / mesh_fmax     # shortest wavelength (m)
        dx_fem  = lam_min / n_per_wavelength       # element size (m)
        dt_fem  = courant * dx_fem / (Vp_surf * 1000.0)   # CFL step w/ soft Vp
        f_half  = f_pass / 2.0                     # half-band target
        dt_half = 2.0 * dt                         # dt to reach f_pass/2

        # --- dk : geometry as the Fortran uses it (hs = src-rcv sep) --------
        xmax   = np.maximum(r, hs)                             # fk.f:100-104
        Nstat  = kc * xmax / (np.pi * hs * dk)                 # pts to evanescent cutoff
        N_min  = float(Nstat.min())
        dk_ok  = (dk < 0.5) and (N_min >= 10)
        ratio  = xmax / hs
        dk_reco = min(0.40, kc * float(ratio.min()) / (np.pi * 10.0))
        L_per   = 2.0 * xmax / dk                              # spatial period (km)
        t_img   = float(((L_per - r) / Vray).min())            # nearest image arrival (s)

        # --- nfft : record must hold the signal; must be power of 2 ---------
        T_rec   = nfft * dt
        pad     = tb * dt
        T_sig   = (last_arrival - first_arrival) + pad         # physics-driven length
        T_tmax  = (tmax - first_arrival) + pad                 # tmax-driven length
        T_need  = max(T_sig, T_tmax)
        nfft_reco = _next2(T_need / dt)
        p2_ok   = _pow2(int(nfft))
        len_ok  = T_rec >= T_sig
        nfft_ok = p2_ok and len_ok

        # --- tb : pre-arrival pad; judged against a VALID record ------------
        tb_min  = max(1, int(np.ceil(1.0 / dt)))               # >= 1 s pre-roll
        Lwin    = float((surf - (tt[:, None] + tP_pair)).max()) + coda
        T_valid = max(T_rec, nfft_reco * dt)
        tb_max  = int((T_valid - Lwin) / dt)
        tb_ok   = (tb >= tb_min) and (tb <= tb_max)
        tb_reco = int(np.clip(round(2.0 / dt), tb_min, max(tb_min, tb_max)))

        # --- tmax / tmin : coherent with the record window ------------------
        end_rec   = first_arrival - pad + T_rec               # last usable time
        tmin_ok   = 0.0 <= tmin < tmax
        tmax_fits = tmax <= end_rec
        tmax_ok   = tmax_fits and tmin_ok                     # hard gate
        cuts_coda = tmax < last_arrival                       # soft (clips tail)
        tmax_reco = round(min(last_arrival, end_rec), 1)

        # --- report (rank 0 only) -------------------------------------------
        def _tag(ok): return "[OK]" if ok else "[WARN]"
        if not tmax_ok:    tmax_tag = "[WARN]"
        elif cuts_coda:    tmax_tag = "[OK, cuts coda]"
        else:              tmax_tag = "[OK]"

        if rank == 0:
            W = 70
            print("=" * W)
            print(" ShakerMaker . PARAMETER CHECK            you set:  dt + tmax")
            print("=" * W)
            print(f" YOU CHOSE     dt = {dt} s        tmax = {tmax} s")
            print(f" GEOMETRY      r_max {r_max:.1f} km . src-rcv sep "
                  f"{float(dz.min()):.1f}-{float(dz.max()):.1f} km . Vs_min {Vs_min*1000:.0f} m/s")
            print(f"               Vp_max {Vp_max*1000:.0f} m/s . V_Ray {Vray:.2f} km/s")
            print(f"               physical signal window  t = [{first_arrival:.1f}, "
                  f"{last_arrival:.1f}] s  (lasts {last_arrival-first_arrival:.1f} s)")
            print("-" * W)
            print(f" dt = {dt} s   sets your FREQUENCY BAND                       [info]")
            print(f"   f_Nyq         = 1/(2*dt)                   = {f_nyq:.0f} Hz       [fk.f:72]")
            print(f"   f_max usable  = (1-taper)*f_Nyq, taper={taper} = {f_pass:.0f} Hz        [fk.f:74]")
            print(f"   above {f_pass:.0f} Hz   fades out smoothly, fully gone by {f_nyq:.0f} Hz    [fk.f:169]")
            print(f"   lambda_min    = Vs_min/f_max               = {Vs_min*1000:.0f}/{mesh_fmax:.0f} = {lam_min:.1f} m")
            print(f"     element size (N={n_per_wavelength} pts/wavelength), for YOUR mesh:")
            print(f"        dx <= lambda_min/N    = {lam_min:.1f}/{n_per_wavelength} = {dx_fem:.2f} m")
            print(f"        dt <= C*dx/Vp_surf    = {courant:g}*{dx_fem:.2f}/{Vp_surf*1000:.0f} = {dt_fem:.4f} s")
            print(f"        (Vp_surf = Vp of the soft Vs_min layer, NOT Vp_max:")
            print(f"         the {dx_fem:.1f} m elements live in the soft surface layer)")
            print(f"   >> for f_max = {f_half:.0f} Hz (half) use dt = {dt_half:g}   (runs 2x faster)")
            print("")
            print(f" nfft = {nfft}    must HOLD the signal without wrap-around         {_tag(nfft_ok)}")
            print(f"   driven by    max(your tmax {T_tmax:.1f} s , physics {T_sig:.1f} s) = {T_need:.1f} s [fk.f:66]")
            print(f"   need         nfft = 2^ceil({T_need:.1f}/dt) = {nfft_reco}        [check]")
            print(f"   T_rec        = nfft*dt = {T_rec:.1f} s  {'>=' if len_ok else '<'}  signal {T_sig:.1f} s   (pow2: {p2_ok}) [fk.f:72]")
            print(f"   >> recommend nfft = {nfft_reco}")
            print("")
            print(f" dk = {dk}      keeps the FK integral resolved & clean           {_tag(dk_ok)}")
            print(f"   resolution   N = kc*xmax/(pi*hs*dk) = {N_min:.0f}    (need >= 10)   [fk.f:115]")
            print(f"   ghost source L = 2*xmax/dk -> nearest image at {t_img:.0f} s       [fk.f:107]")
            print(f"                {t_img:.0f} s  vs  tmax {tmax:g} s   (keep image > tmax)")
            print(f"   >> recommend dk = {dk_reco:.3f}  (coarser = faster, still clean)")
            print("")
            print(f" tb = {tb}        pre-arrival padding (in samples)                 {_tag(tb_ok)}")
            print(f"   pad          = tb*dt = {pad:.2f} s   (sane range {tb_min} - {tb_max})      [fk.f:105]")
            print(f"   >> recommend tb = {tb_reco}")
            print("")
            print(f" tmax = {tmax} s     output window                          {tmax_tag}")
            print(f"   MAX  = t_first - pad + nfft*dt = {first_arrival:.1f} - {pad:.1f} + {T_rec:.1f} = {end_rec:.1f} s [fk.f:72]")
            print(f"          (above this = garbage)")
            print(f"   full = max(t0 + r/V_Ray) + coda = {last_arrival:.1f} s")
            print(f"   gate = tmin < tmax <= {end_rec:.1f}   (tmin = {tmin})                  [fk.f:105]")
            if cuts_coda:
                print(f"   your {tmax:g} s stops before the surface-wave tail (ends at {last_arrival:.1f} s)")
            print(f"   >> recommend tmax = {tmax_reco:g} s")
            print("-" * W)

            errors = []
            if not nfft_ok:
                why = "not power of 2" if not p2_ok else f"record {T_rec:.1f}s < signal {T_sig:.1f}s"
                errors.append(f"nfft {nfft} -> use {nfft_reco}  ({why})")
            if not dk_ok:
                why = "dk >= 0.5, Bessel undersampled" if dk >= 0.5 else f"N_min={N_min:.0f} < 10"
                errors.append(f"dk {dk} -> use {dk_reco:.3f}  ({why})")
            if not tb_ok:
                if tb < tb_min: errors.append(f"tb {tb} -> use {tb_reco}  (pad too small)")
                else:           errors.append(f"tb {tb} -> use <= {tb_max}  (pushes tail out of record)")
            if not tmax_ok:
                if not tmin_ok: errors.append(f"tmin {tmin} -> need 0 <= tmin < tmax")
                else:           errors.append(f"tmax {tmax} -> end of record is {end_rec:.1f}s (raise nfft or lower tmax)")

            recs = []
            if tmax_ok and cuts_coda:
                recs.append(f"tmax  {tmax:g} -> {tmax_reco:g} s   (capture full signal)")

            if errors:
                print(f" RESULT: {len(errors)} error(s) -- fix before running")
                for e in errors:
                    print("   " + e)
            else:
                print(" RESULT: all hard checks passed")
            for rline in recs:
                print(f"   >> recommended change:  {rline}")
            print("-" * W)

            print(" READY-TO-RUN  (recommended values; full FK control):")
            print("")
            print( "   model.run(")
            print(f"       dt     = {dt:g},   # YOU SET : time step -> f_max {f_pass:.0f} Hz   [fk.f:72]")
            print(f"       tmax   = {tmax_reco:g},   # {'RECOMMEND' if cuts_coda else 'YOU SET  '}: output end time")
            print(f"       tmin   = {tmin:g},      # output start time")
            print(f"       nfft   = {nfft_reco},    # DERIVED : record {nfft_reco*dt:.1f} s >= {T_sig:.1f} s   [fk.f:66]")
            print(f"       dk     = {dk_reco:.3f},    # RECOMMEND: coarser = faster, still clean [fk.f:107]")
            print(f"       tb     = {tb_reco},      # DERIVED : pre-arrival pad {tb_reco*dt:.1f} s    [fk.f:105]")
            print(f"       smth   = {smth},        # default : output upsampling          [fk.f:186]")
            print(f"       sigma  = {sigma},        # default : wrap-around damping exp(-{sigma}) [fk.f:73]")
            print(f"       taper  = {taper},      # default : low-pass, sets f_max {f_pass:.0f} Hz  [fk.f:74]")
            print(f"       wc1    = {wc1},        # default : low-freq high-pass window   [fk.f:171]")
            print(f"       wc2    = {wc2},        # default : low-freq high-pass window   [fk.f:172]")
            print(f"       pmin   = {pmin},        # default : body waves in               [fk.f:140]")
            print(f"       pmax   = {pmax},        # default : safe (tested vs 8 = same)   [fk.f:141]")
            print(f"       nx     = {nx},        # structural: always 1                  [fk.f:95]")
            print(f"       kc     = {kc},     # default : evanescent cutoff kc/hs     [fk.f:89]")
            print( "   )")
            print("=" * W)

        return {"passed": bool(dk_ok and tb_ok and nfft_ok and tmax_ok),
                "recommended": {"dk": round(dk_reco, 3), "tb": tb_reco,
                                "nfft": nfft_reco, "tmax": tmax_reco}}

    def run(self,
            dt=0.05,
            nfft=4096,
            tb=1000,
            smth=1,
            sigma=2,
            taper=0.9,
            wc1=1,
            wc2=2,
            pmin=0,
            pmax=1,
            dk=0.3,
            nx=1,
            kc=15.0,
            writer=None,
            verbose=False,
            debugMPI=False,
            tmin=0.,
            tmax=100,
            showProgress=True,
            writer_mode='progressive'):
        """Run the simulation pair by pair. No Green's Function database.

        The exact reference: run_inter is validated against it.
        Every (source, receiver) pair is computed independently; no reuse of
        previously computed Green's Functions.

        :param sigma: Damps the trace at rate exp(-sigma*t) to reduce wrap-around.
        :type sigma: double
        :param nfft: Number of time-points in fft.
        :type nfft: integer
        :param dt: Simulation time-step.
        :type dt: double
        :param tb: Num. of samples before the first arrival.
        :type tb: integer
        :param taper: For low-pass filter, 0-1.
        :type taper: double
        :param smth: Densify the output samples by a factor of smth.
        :type smth: double
        :param wc1: (George.. please provide one-line description!)
        :type wc1: double
        :param wc2: (George.. please provide one-line description!)
        :type wc2: double
        :param pmin: Max. phase velocity, in 1/vs, 0 the best.
        :type pmin: double
        :param pmax: Min. phase velocity, in 1/vs.
        :type pmax: double
        :param dk: Sample interval in wavenumber, in Pi/x, 0.1-0.4.
        :type dk: double
        :param nx: Number of distance ranges to compute.
        :type nx: integer
        :param kc: kmax = 1/hs. Kernels decay exp(-k*hs) at w=0; kmax>10 required.
        :type kc: double
        :param writer: Writer class to store outputs.
        :type writer: StationListWriter
        :param writer_mode: 'progressive' (write per station, O(1) RAM) or 'legacy'.
        :type writer_mode: str
        """
        # Windows change: relaunch in a 64 MB stack thread so the
        # Fortran FK core has enough stack for large nfft values.
        if sys.platform == 'win32' and not getattr(threading.current_thread(), '_sm_large_stack', False):
            return _win_run(self.run,
                dt=dt, nfft=nfft, tb=tb, smth=smth, sigma=sigma,
                taper=taper, wc1=wc1, wc2=wc2, pmin=pmin, pmax=pmax,
                dk=dk, nx=nx, kc=kc, writer=writer, verbose=verbose,
                debugMPI=debugMPI, tmin=tmin, tmax=tmax,
                showProgress=showProgress, writer_mode=writer_mode)

        title = f"ShakerMaker Run begin. {dt=} {nfft=} {dk=} {tb=} {tmin=} {tmax=}"
        if rank == 0:
            print(f"\n\n{title}")
            print("-" * len(title))

        perf_time_begin = perf_counter()
        c = _perf_counters()
        PROFILER.begin("run", show=showProgress, nsources=self._source.nsources,
                       nreceivers=self._receivers.nstations,
                       dt=dt, nfft=nfft, dk=dk, tb=tb, tmin=tmin, tmax=tmax, writer_mode=writer_mode)

        # Start every run from zero: in legacy mode the stations keep the
        # previous run's response, which add_to_response would add to.
        for sta in self._receivers:
            sta.clear_response()

        if debugMPI:
            fid_debug_mpi = open(f"rank_{rank}.debuginfo", "w")
            def printMPI(*args):
                fid_debug_mpi.write(" ".join(str(a) for a in args) + "\n")
        else:
            fid_debug_mpi = open(os.devnull, "w")
            printMPI = lambda *args: None

        self._logger.info(
            'ShakerMaker.run - starting\n\tNumber of sources: {}\n'
            '\tNumber of receivers: {}\n\tTotal src-rcv pairs: {}\n'
            '\tdt: {}\n\tnfft: {}'
            .format(self._source.nsources, self._receivers.nstations,
                    self._source.nsources * self._receivers.nstations, dt, nfft))

        if rank > 0:
            writer = None
        if writer and rank == 0:
            assert isinstance(writer, StationListWriter), \
                "'writer' must be an instance of the shakermaker.StationListWriter class or None"
            writer.initialize(self._receivers, 2 * nfft,
                              tmin=tmin, tmax=tmax, dt=dt,
                              writer_mode=writer_mode)
            writer.write_metadata(self._receivers.metadata)

        ipair = 0
        if nprocs == 1 or rank == 0:
            next_pair, skip_pairs = rank, 1
        else:
            next_pair, skip_pairs = rank - 1, nprocs - 1

        npairs = self._receivers.nstations * self._source.nsources
        tstart = perf_counter()

        if rank == 0:
            esmeralda_runlog.update({
                "app": "shakermaker",
                "model": {"n_stations": self._receivers.nstations,
                          "n_sources": self._source.nsources,
                          "n_crust_layers": self._crust.nlayers,
                          "dt": dt, "nfft": nfft, "tmin": tmin, "tmax": tmax,
                          "mpi_ranks": nprocs},
                "options": {"engine": "run", "dk": dk, "nx": nx, "kc": kc,
                            "sigma": sigma, "smth": smth, "taper": taper,
                            "wc1": wc1, "wc2": wc2, "pmin": pmin, "pmax": pmax,
                            "tb": tb, "writer_mode": writer_mode},
            })

        for i_station, station in enumerate(self._receivers):
            for i_psource, psource in enumerate(self._source):
                aux_crust = copy.deepcopy(self._crust)
                aux_crust.split_at_depth(psource.x[2])
                aux_crust.split_at_depth(station.x[2])

                if ipair == next_pair:
                    if verbose:
                        print(f"rank={rank} nprocs={nprocs} ipair={ipair} "
                              f"skip_pairs={skip_pairs} npairs={npairs} !!")
                    if nprocs == 1 or (rank > 0 and nprocs > 1):
                        if verbose:
                            print("calling core START")
                        t1 = perf_counter()
                        tdata, z, e, n, t0 = call_core(
                            dt, nfft, tb, nx, sigma, smth, wc1, wc2,
                            pmin, pmax, dk, kc, taper, aux_crust,
                            psource, station, verbose)
                        c['core'] += perf_counter() - t1
                        if verbose:
                            print("calling core END")

                        nt = len(z)
                        t1 = perf_counter()
                        t = np.arange(0, nt * dt, dt) + psource.tt + t0
                        station.add_greens_function(z, e, n, t, tdata, t0, i_psource)
                        psource.stf.dt = dt
                        z_stf = psource.stf.convolve(z, t)
                        e_stf = psource.stf.convolve(e, t)
                        n_stf = psource.stf.convolve(n, t)
                        c['conv'] += perf_counter() - t1

                        if rank > 0:
                            t1 = perf_counter()
                            comm.Send(np.array([nt], dtype=np.int32),
                                      dest=0, tag=2 * ipair)
                            data = np.empty((nt, 4), dtype=np.float64)
                            data[:, 0] = z_stf; data[:, 1] = e_stf
                            data[:, 2] = n_stf; data[:, 3] = t
                            comm.Send(data, dest=0, tag=2 * ipair + 1)
                            c['send'] += perf_counter() - t1
                            next_pair += skip_pairs

                    if rank == 0:
                        if nprocs > 1:
                            remote = ipair % (nprocs - 1) + 1
                            t1 = perf_counter()
                            ant = np.empty(1, dtype=np.int32)
                            comm.Recv(ant, source=remote, tag=2 * ipair)
                            nt = ant[0]
                            data = np.empty((nt, 4), dtype=np.float64)
                            comm.Recv(data, source=remote, tag=2 * ipair + 1)
                            z_stf = data[:, 0]; e_stf = data[:, 1]
                            n_stf = data[:, 2]; t     = data[:, 3]
                            c['recv'] += perf_counter() - t1
                        next_pair += 1
                        try:
                            t1 = perf_counter()
                            station.add_to_response(z_stf, e_stf, n_stf,
                                                    t, tmin, tmax)
                            c['add'] += perf_counter() - t1
                        except Exception:
                            traceback.print_exc()
                            if use_mpi and nprocs > 1:
                                comm.Abort()

                        if showProgress:
                            elapsed = perf_counter() - tstart
                            print(f"{ipair} of {npairs} done  "
                                  f"ETA={_eta_str(elapsed, ipair+1, npairs)}  "
                                  f"t=[{t[0]:.4f}, {t[-1]:.4f}] "
                                  f"({tmin=:.4f} {tmax=:.4f})")
                else:
                    pass
                ipair += 1

            if verbose:
                self._logger.debug(
                    f'ShakerMaker.run - finished station {i_station} '
                    f'(rank={rank} ipair={ipair} next_pair={next_pair})')

            if writer and rank == 0:
                printMPI(f"Rank 0 writing station {i_station}")
                writer.write_station(station, i_station)
                printMPI(f"Rank 0 done writing station {i_station}")

        if writer and rank == 0:
            writer.close()

        fid_debug_mpi.close()
        perf_time_total = perf_counter() - perf_time_begin

        if rank == 0:
            print(f"\n\nShakerMaker run done. Total time: {perf_time_total:.2f} s")
            print("-" * 50)

        if rank == 0:
            io_bytes = None
            if writer is not None:
                try:
                    io_bytes = os.path.getsize(writer.filename)
                except Exception:
                    io_bytes = None
            esmeralda_runlog.add_analysis({
                "name": "run", "kind": "run", "steps": npairs,
                "wall_s": round(perf_time_total, 3),
                "phases_s": {"green_function": round(float(c['core'][0]), 3),
                             "convolution": round(float(c['conv'][0]), 3),
                             "comm": round(float(c['send'][0] + c['recv'][0]), 3),
                             "io": round(float(c['add'][0]), 3)},
            })
            if io_bytes is not None:
                esmeralda_runlog.update({"io": {"bytes_written": io_bytes, "files_written": 1}})

        PROFILER.stage("run", c, perf_time_total, units={"pair": npairs, "receiver": self._receivers.nstations})
        PROFILER.end(getattr(writer, "filename", None), output_mb=io_bytes / 2**20 if rank == 0 and io_bytes else None)

    def run_inter(self,
                  stage='all',
                  h5_database_name=None,
                  # Stage 0 (inter)
                  delta_v_rec=1e-5,
                  order=3,
                  # Tensor grid, iterative
                  scheme='tensor',
                  src_levels='exact',
                  freq_cut=None,
                  dz_src0=0.32,
                  dh0=None,
                  dz_src_min=0.04,
                  dh_min=0.02,
                  eps_v=1e-3,
                  eps_s=0.05,
                  f_err=20.0,
                  store='zfp20',
                  decimate=True,
                  eps_bands=((0.0, 1.0), (0.5, 1.0)),
                  depth_tol=1e-6,
                  # Core (stages 1 and 2)
                  dt=0.05,
                  nfft=4096,
                  tb=1000,
                  smth=1,
                  sigma=2,
                  taper=0.9,
                  wc1=1,
                  wc2=2,
                  pmin=0,
                  pmax=1,
                  dk=0.3,
                  nx=1,
                  kc=15.0,
                  # Stage 2
                  writer=None,
                  writer_mode='progressive',
                  tmin=0.,
                  tmax=100,
                  stage2=None,
                  precision=None,
                  node_spectrum='truncated',
                  resume=False,
                  backend=None,
                  ruptures=None,
                  # General
                  verbose=False,
                  debugMPI=False,
                  showProgress=True,
                  resources=None,
                  dry_run=False,
                  on_unresolved='raise'):
        """Pipeline with Green's functions interpolated in distance and source depth.

        ``stage`` 0, 1, 2 or 'all', one database per station set
        (``h5_database_name``): Stages 0 and 1 in shakermaker/gf_database.py, Stage 2 in
        shakermaker/stage2_time.py or shakermaker/stage2_freq.py. ``scheme`` accepts only
        'tensor'; any other value raises ValueError.

        Receiver depth is exact (``delta_v_rec``, km, default 1 cm) and every pair
        mixes the grid nodes around its distance in reduced time: ``order`` 3 =
        4-point Lagrange (cubic), 1 = linear; it is placed at its own first arrival,
        fraction of a sample included.

                The source depth is
        interpolated too, on a tensor grid of source-depth levels x distances per
        receiver depth, refined iteratively (start ``dz_src0`` x ``dh0``; a cell is
        accepted when its midpoint is predicted within ``eps_v`` in value and, in
        distance, ``eps_s`` relative to the change across the cell, both in
        [0, ``f_err``] Hz; minimum ``dz_src_min``, ``dh_min``); accepted midpoints are
        not stored. Stages 0 and 1 run together; the database keeps only the samples
        Stage 2 can use, with ``store`` 'f32', 'zstd' (shuffle + zstd) or 'zfp<bits>'.
        ``src_levels='exact'`` (default) keeps one level per distinct source depth
        and does not refine in depth (above ~5 Hz the source depth cannot be
        interpolated: surface-reflected phases move the other way);
        'interp' refines it from ``dz_src0`` like the distance.

        ``freq_cut`` (Hz): the FK core stops at 1.4 * freq_cut with a cosine taper
        from freq_cut (frequencies below it are the same operations as without the
        cut). None (default) = 2.5 * ``f_err``; 0 = up to Nyquist. A value below
        2 * ``f_err`` prints a warning: the cut leaks into the band (V7 against the uncut
        run, max over the peak: 1.3e-2 at 1.25 * f_err, 7e-3 at 2, 4e-3 at 2.5, 5e-4 at 5).

        ``on_unresolved`` ('raise' default, or 'warn'): when Stage 1 leaves distance
        cells that miss ``eps_v`` at ``dh_min`` and the largest value error is above 10 %,
        run_inter raises ValueError after Stage 1 (the database is written); 'warn' only
        prints the warning, also as the last line of run_inter. The counts
        ``unresolved_cells`` and ``unresolved_max_error`` go to the Stage 1 perf JSON.
        Stage 2 raises ValueError when ``dt``, ``nfft`` or ``tb`` differ from the database
        or ``tmax`` is longer than the database's.

        ``decimate`` (with ``freq_cut``): the database keeps one sample
        every q dt (nothing is left above 1.4 * freq_cut) and Stage 2 rebuilds the dt
        samples; the output dt does not change. ``store`` default 'zfp20'.
        ``dh0`` (km): initial node spacing of the bisection; None (default) = 2 * ``dh_min``.
        Starting coarser lets the midpoint test accept cells whose interior error is larger
        (10 Hz band, 256 point sources at 7-8 km: from 320 m, 4.3 % / 8.8 % error in
        the difference between the two DRM layers; from 80 m, 0.9 % / 1.4 %).
        With exact source depths (default) every source-depth level has its own distance
        nodes and is written as soon as it is selected (memory of the levels in flight).

        ``eps_bands`` (fractions of ``f_err``): the tolerances hold in each of these
        frequency ranges, by default the whole band and its upper half.

        ``depth_tol`` (km): CrustModel tolerance while run_inter runs (split_at_depth
        and get_layer); 1e-6 keeps every receiver at its own depth (the CrustModel
        default, 0.01, moves the top 10 m of a box onto the free surface). The
        crust's own value is restored at the end, so run() is unchanged.

        ``stage2``: 'time' is stage2_tensor; 'freq' is
        shakermaker/stage2_freq.py, the same sum in the frequency domain with every pair
        placed by an exact phase shift, accumulated in ``precision`` ('complex64' or
        'complex128') from node spectra ``node_spectrum`` 'truncated' (default) or
        'direct' (faster, ~1e-4 of the peak before the first arrival; speed tests only).

        ``resources`` (dict, optional): the resource policy, above ``shakermaker.toml`` and the
        ``SM_*`` variables (shakermaker/planner.py): ``device`` 'auto' | 'cpu' | 'gpu',
        ``procs_per_node``, ``threads``, ``mem_gb`` (per machine), ``stage2`` 'auto' | 'time' |
        'freq', ``precision`` 'complex64' | 'complex128'. The planner detects the machine or
        job, prints one ``[plan] ...`` line on rank 0 and returns the plan dict that sets
        Stage 1 ``calls_max`` and the Stage 2 receiver block. ``dry_run=True`` prints the plan
        and the time estimate and returns the plan without computing anything.

        With 'freq' every process owns a share of the receivers and sums all sources for
        them, keeps a checkpoint of its spectra in ``<output>.ckpt/`` every 5 % of the
        sources, and ``resume=True`` continues an interrupted Stage 2 from there.
        ``backend`` 'cpu' (numba) or 'gpu' (CuPy, complex64; the same sum on the device,
        RuntimeError with the reason when no device is usable).

        ``stage2``, ``backend`` and ``precision`` default to None: the resource plan decides
        them (an explicit value here wins over ``resources``, ``shakermaker.toml``,
        ``SM_STAGE2`` / ``SM_DEVICE`` and the defaults; ``backend`` is the policy's
        ``device``). With nothing set, Stage 2 is 'freq' when the spectra of one rupture
        per process fit in half its memory, else 'time'; 'gpu' only when a device is
        detected and allowed; complex64. ``ruptures`` or ``resume`` without ``stage2``
        mean 'freq'. The plan's receivers per process, checkpoint interval and ruptures
        per pass go to the frequency Stage 2.
        ``ruptures`` (``stage=2``, ``stage2='freq'``): a list of ``(FaultSource, writer)``
        summed in one pass over the database, in place of the model's source and
        ``writer``; every rupture has the point sources of the model at the same
        positions, with its own mechanism, rupture time and source time function.
        """
        if scheme != 'tensor':
            raise ValueError(f"run_inter: scheme={scheme!r} is not available; only scheme='tensor' remains")
        from shakermaker import planner
        if h5_database_name is None:
            raise ValueError("run_inter needs h5_database_name")
        if stage2 not in (None, 'time', 'freq'):
            raise ValueError(f"stage2 must be 'time' or 'freq', not {stage2!r}")
        if backend not in (None, 'auto', 'cpu', 'gpu'):
            raise ValueError(f"backend must be 'cpu' or 'gpu', not {backend!r}")
        if stage2 is None and (resume or ruptures is not None):
            stage2 = 'freq'
        if resume and stage2 != 'freq':
            raise ValueError("resume needs stage2='freq'")
        if ruptures is not None:
            if stage2 != 'freq' or stage != 2:
                raise ValueError("ruptures needs stage=2 and stage2='freq'")
            if writer is not None:
                raise ValueError("ruptures carry their own writers: pass writer=None")
            if len(ruptures) == 0:
                raise ValueError("ruptures is empty")
        if on_unresolved not in ('raise', 'warn'):
            raise ValueError(f"on_unresolved must be 'raise' or 'warn', not {on_unresolved!r}")
        if freq_cut is None:
            freq_cut = 2.5 * f_err
        elif 0 < freq_cut < 2.0 * f_err and rank == 0:
            print(f"WARNING run_inter: freq_cut = {freq_cut:g} Hz is below 2 * f_err = {2 * f_err:g} Hz; the cut leaks into "
                  f"the band (measured on V7 against the uncut run, max of the peak: 1.25x 1.3e-2, 2x 7e-3, 2.5x 4e-3, 5x 5e-4). "
                  f"Default is 2.5 * f_err.", flush=True)
        if dh0 is None:
            dh0 = 2.0 * dh_min
        fk = dict(dt=dt, nfft=nfft, tb=tb, smth=smth, sigma=sigma, taper=taper, wc1=wc1, wc2=wc2,
                  pmin=pmin, pmax=pmax, dk=dk, kc=kc, freq_cut=float(freq_cut or 0.0))
        policy = dict(resources or {})
        for key, value in (("stage2", stage2), ("device", backend), ("precision", precision)):
            if value is not None:
                policy[key] = value                  # an explicit argument wins over the policy
        run_plan = planner.plan_run_inter(self, fk, tmin, tmax, dh_min, dh0, order, delta_v_rec,
                                          resources=policy, dry_run=dry_run, show=showProgress,
                                          n_ruptures=len(ruptures) if ruptures else 1)
        if dry_run:
            return run_plan
        stage2 = run_plan["stage2"]["scheme"]
        backend = run_plan["stage2"]["backend"]
        precision = run_plan["stage2"]["precision"]
        if rank == 0:
            esmeralda_runlog.update({
                "app": "shakermaker",
                "model": {"n_stations": self._receivers.nstations,
                          "n_sources": self._source.nsources,
                          "n_crust_layers": self._crust.nlayers,
                          "dt": dt, "nfft": nfft, "tmin": tmin, "tmax": tmax,
                          "mpi_ranks": nprocs},
                "options": {"engine": "run_inter", "stage": stage, "scheme": scheme,
                            "stage2": stage2, "backend": backend, "precision": precision,
                            "store": store, "decimate": decimate, "freq_cut": freq_cut,
                            "eps_v": eps_v, "eps_s": eps_s, "f_err": f_err,
                            "src_levels": src_levels, "on_unresolved": on_unresolved,
                            "dk": dk, "nx": nx, "kc": kc},
            })
        _NODE_MONITOR.start()
        PROFILER.begin("run_inter", show=showProgress, nsources=self._source.nsources,
                       nreceivers=self._receivers.nstations,
                       dt=dt, nfft=nfft, dk=dk, tb=tb, tmin=tmin, tmax=tmax, stage=stage, scheme=scheme,
                       stage2=stage2, backend=backend, precision=precision, store=store, writer_mode=writer_mode,
                       freq_cut=freq_cut, f_err=f_err, eps_v=eps_v, eps_s=eps_s, dh_min=dh_min,
                       on_unresolved=on_unresolved, n_ruptures=len(ruptures) if ruptures else 1)
        crust = self._crust
        own_tol = crust.__dict__.get("depth_tol")
        crust.depth_tol = depth_tol
        try:
            t_all = perf_counter()
            n_unres, worst_unres = 0, 0.0
            database_bytes = writer_bytes = None
            if stage in (0, 1, 'all'):
                from shakermaker.gf_database import stage01_tensor
                t_s = perf_counter()
                stats1 = stage01_tensor(self, h5_database_name, fk, tmax, delta_v_rec=delta_v_rec,
                                        dz_src0=dz_src0, dh0=dh0, dz_src_min=dz_src_min, dh_min=dh_min,
                                        eps_v=eps_v, eps_s=eps_s, f_err=f_err, order=order, store=store,
                                        calls_max=run_plan["stage1"]["calls_max"], src_levels=src_levels,
                                        decimate=decimate, eps_bands=eps_bands, showProgress=showProgress)
                stats1 = stats1 or {}
                n_unres, worst_unres = int(stats1.get("unresolved_cells", 0)), float(stats1.get("unresolved_max_error", 0.0))
                if use_mpi and nprocs > 1:
                    n_unres, worst_unres = comm.bcast((n_unres, worst_unres), root=0)      # rank 0 has the statistics
                # every rank times its own core calls; under MPI rank 0 makes none: its seconds_core is
                # the dispatch loop (sending tasks, receiving results, selecting the distances)
                counters1 = {"core": stats1.get("seconds_core", 0.0), "write": stats1.get("seconds_write", 0.0)}
                if use_mpi and nprocs > 1 and rank == 0:
                    counters1 = {"core": 0.0, "dispatch": counters1["core"], "write": counters1["write"]}
                PROFILER.stage("stage1_gf", counters1,
                               perf_counter() - t_s,
                               units={"gf": stats1.get("computed"), "core_call": stats1.get("calls")},
                               extra={"unresolved_cells": n_unres, "unresolved_max_error": worst_unres,
                                      "levels": stats1.get("levels_computed"), "stored": stats1.get("stored"),
                                      "gf_mb": stats1.get("gf_bytes", 0) / 2**20 if stats1.get("gf_bytes") else None})
                if n_unres and worst_unres > 0.10 and on_unresolved == 'raise':
                    raise ValueError(
                        f"run_inter Stage 1: {n_unres} distance cells miss eps_v = {eps_v:g} at dh_min = {1000 * dh_min:g} m "
                        f"(largest value error {100 * worst_unres:.1f} %, freq_cut = {freq_cut:g} Hz). Use a smaller dh_min "
                        f"(near field), a larger eps_v or a lower freq_cut, or on_unresolved='warn' to continue.")
            if stage in (2, 'all') and stage2 == 'freq':
                from shakermaker.stage2_freq import stage2_freq
                stage2_freq(self, h5_database_name, dt=dt, nfft=nfft, tb=tb, tmin=tmin, tmax=tmax,
                            writer=writer, writer_mode=writer_mode, precision=precision,
                            node_spectrum=node_spectrum, resume=resume, ruptures=ruptures, backend=backend,
                            plan=run_plan, showProgress=showProgress)
            elif stage in (2, 'all'):
                from shakermaker.stage2_time import stage2_tensor
                stage2_tensor(self, h5_database_name, dt=dt, nfft=nfft, tb=tb, tmin=tmin, tmax=tmax,
                              writer=writer, writer_mode=writer_mode, showProgress=showProgress,
                              receiver_block=run_plan["stage2"]["receiver_block"])
            if rank == 0 and showProgress:
                print(f"run_inter (tensor) stage={stage}: {perf_counter() - t_all:.1f} s", flush=True)
            if rank == 0 and n_unres:
                print(f"WARNING run_inter: {n_unres} distance cells missed eps_v = {eps_v:g} at dh_min = {1000 * dh_min:g} m "
                      f"(largest value error {100 * worst_unres:.1f} %); see Stage 1.", flush=True)
            if rank == 0:
                try:
                    # Stage 0/1 write "<base>_gf.h5" and "<base>_map.h5", not h5_database_name itself.
                    base = h5_database_name.replace('.h5', '')
                    database_bytes = sum(os.path.getsize(base + suffix)
                                          for suffix in ('_gf.h5', '_map.h5')
                                          if os.path.exists(base + suffix))
                except Exception:
                    database_bytes = None
                if writer is not None:
                    try:
                        writer_bytes = os.path.getsize(writer.filename)
                    except Exception:
                        pass
                esmeralda_runlog.add_analysis({
                    "name": f"run_inter stage={stage}", "kind": "run_inter",
                    "wall_s": round(perf_counter() - t_all, 3),
                    "unresolved_cells": n_unres, "unresolved_max_error": round(worst_unres, 4),
                })
                io_bytes = sum(b for b in (database_bytes, writer_bytes) if b is not None) or None
                if io_bytes is not None:
                    esmeralda_runlog.update({"io": {"bytes_written": io_bytes}})
            PROFILER.end(getattr(writer, "filename", None) or h5_database_name, plan=run_plan.get("estimate"),
                         unresolved_cells=n_unres, unresolved_max_error=worst_unres,
                         database_mb=database_bytes / 2**20 if database_bytes else None,
                         output_mb=writer_bytes / 2**20 if writer_bytes else None)
        finally:
            if own_tol is None:
                del crust.depth_tol
            else:
                crust.depth_tol = own_tol

    # =========================================================================
    # STKO export  --  export_drm_geometry
    # =========================================================================

    def export_drm_geometry(self, filename="drm_geometry.h5drm"):
        """Export DRM geometry for visualisation in STKO.

        Creates an HDF5 file with station coordinates and minimal synthetic
        data (2 samples, linear ramp 0 -> 10) for geometry inspection only.
        Works with DRMBox, SurfaceGrid and PointCloudDRMReceiver receiver
        lists.

        Parameters
        ----------
        filename : str
            Output HDF5 filename (default: 'drm_geometry.h5drm')

        Returns
        -------
        str
            Path to the created file
        """
        from shakermaker.sl_extensions import DRMBox
        from shakermaker.sl_extensions.SurfaceGrid import SurfaceGrid
        from shakermaker.sl_extensions.PointCloudDRMReceiver import PointCloudDRMReceiver

        if not isinstance(self._receivers, (DRMBox, SurfaceGrid, PointCloudDRMReceiver)):
            raise TypeError(
                f"export_drm_geometry() requires DRMBox, SurfaceGrid or "
                f"PointCloudDRMReceiver. Got: {type(self._receivers).__name__}")

        if rank != 0:
            return filename

        metadata  = self._receivers.metadata
        nstations = self._receivers.nstations - 1  # exclude QA station

        print(f"\nexport_drm_geometry: {filename}")
        print(f"  Receiver type: {type(self._receivers).__name__}")
        print(f"  Stations (excl. QA): {nstations}")

        with h5py.File(filename, 'w', locking=False) as hf:
            grp_data = hf.create_group('DRM_Data')
            grp_qa   = hf.create_group('DRM_QA_Data')
            grp_meta = hf.create_group('DRM_Metadata')

            xyz      = np.zeros((nstations, 3))
            internal = np.zeros(nstations, dtype=bool)
            for i in range(nstations):
                sta         = self._receivers.get_station_by_id(i)
                xyz[i, :]   = sta.x
                internal[i] = sta.is_internal

            grp_data.create_dataset('xyz',      data=xyz,      dtype=np.float64)
            grp_data.create_dataset('internal', data=internal, dtype=bool)
            grp_data.create_dataset('data_location',
                                    data=np.arange(0, nstations,
                                                   dtype=np.int32) * 3)

            qa_sta = self._receivers.get_station_by_id(nstations)
            grp_qa.create_dataset('xyz',
                                  data=qa_sta.x.reshape(1, 3),
                                  dtype=np.float64)

            # Minimal time data: linear ramp 0 -> 10 (2 samples)
            ramp    = np.tile([0.0, 10.0], (3 * nstations, 1))
            ramp_qa = np.tile([0.0, 10.0], (3, 1))
            for grp, r in [(grp_data, ramp), (grp_qa, ramp_qa)]:
                grp.create_dataset('velocity',     data=r, dtype=np.float64)
                grp.create_dataset('displacement', data=r, dtype=np.float64)
                grp.create_dataset('acceleration', data=r, dtype=np.float64)

            grp_meta.create_dataset('dt',     data=0.0005)
            grp_meta.create_dataset('tstart', data=0.0)
            grp_meta.create_dataset('tend',   data=10.0)
            for key in ('h', 'drmbox_x0',
                        'drmbox_xmax', 'drmbox_xmin',
                        'drmbox_ymax', 'drmbox_ymin',
                        'drmbox_zmax', 'drmbox_zmin'):
                if key in metadata:
                    grp_meta.create_dataset(key, data=metadata[key])

            print(f"  Station coordinates: written")
            print(f"  QA station: written")
            print(f"  Time data (2 samples, linear ramp): written")
            print(f"  Metadata: written")

        print(f"Geometry file created: {filename}")
        print("Use in STKO to visualise grid before running simulation.")
        return filename

    # =========================================================================
    # SW4 export  --  export_sw4
    # =========================================================================

    def export_sw4(self, path=None,
                   h=50,
                   size_domain=None,
                   tmax=50,
                   m0=1,
                   fileio_path="shakermaker2sw4_fileio",
                   supergrid_gp=30,
                   supergrid_pad_gp=10,
                   interface_blocks=True,
                   interface_block_delta=1.0,
                   refine_fmax=None,
                   refine_n_per_wavelength=10.0,
                   refine_round_zmax="outward",
                   station_prefix="sf",
                   shakermaker_stations=True,
                   domain_sw4=False,
                   domain_sw4_size=None,
                   plot_geometry=False,
                   plot_geometry_sw4=False,
                   plot_stratigraphy=False,
                   stratigraphy_flat=False,
                   stratigraphy_max_points_per_layer=300000,
                   stratigraphy_max_display_depth_m=None,
                   h5_export_name="sw4_package.h5"):
        """Export model sources and receivers to SW4 without topography.

        The SW4 domain is built from the model geometry. If size_domain has
        None for x or y, that direction is computed automatically. The exported
        SW4 input is written in a local box whose origin is one domain corner.

        Set ``refine_fmax`` to have the exporter derive SW4 ``refinement
        zmax=...`` lines from the crust layering, so shallow soft layers get
        a finer grid than the deep fast ones instead of forcing ``h`` fine
        enough for the softest layer everywhere. See
        ``shakermaker.sw4_exporter.refinement.compute_layer_refinement``.

        Set ``plot_stratigraphy`` (needs ``plot_geometry``/``plot_geometry_sw4``
        too) to add a stratigraphic cross-section to the viewer -- real node
        spacing per crust layer, colour-coded like ``CrustModel.plot_profile()``,
        drawn on top of the existing scene without replacing anything.
        """
        from shakermaker.sw4_exporter import SW4ExportConfig, SW4Exporter

        config = SW4ExportConfig(
            path=path or os.getcwd(),
            h=h,
            size_domain=size_domain,
            tmax=tmax,
            m0=m0,
            fileio_path=fileio_path,
            supergrid_gp=supergrid_gp,
            supergrid_pad_gp=supergrid_pad_gp,
            interface_blocks=interface_blocks,
            interface_block_delta=interface_block_delta,
            refine_fmax=refine_fmax,
            refine_n_per_wavelength=refine_n_per_wavelength,
            refine_round_zmax=refine_round_zmax,
            station_prefix=station_prefix,
            shakermaker_stations=shakermaker_stations,
            domain_sw4=domain_sw4,
            domain_sw4_size=domain_sw4_size,
            plot_geometry=plot_geometry,
            plot_geometry_sw4=plot_geometry_sw4,
            plot_stratigraphy=plot_stratigraphy,
            stratigraphy_flat=stratigraphy_flat,
            stratigraphy_max_points_per_layer=stratigraphy_max_points_per_layer,
            stratigraphy_max_display_depth_m=stratigraphy_max_display_depth_m,
            h5_export_name=h5_export_name,
        )
        return SW4Exporter(self, config).write()

    def export_sw4_topo(self, path=None,
                        h=50,
                        size_domain=None,
                        tmax=50,
                        m0=1,
                        fileio_path="shakermaker2sw4_fileio",
                        supergrid_gp=30,
                        supergrid_pad_gp=10,
                        interface_blocks=True,
                        interface_block_delta=1.0,
                        refine_fmax=None,
                        refine_n_per_wavelength=10.0,
                        refine_round_zmax="outward",
                        station_prefix="sf",
                        topo_file=None,
                        topo_zmax=None,
                        write_topography_z0_stations=False,
                        shakermaker_stations=False,
                        shakermaker_stations_to_surface=False,
                        domain_sw4=False,
                        domain_sw4_size=None,
                        plot_geometry=False,
                        plot_geometry_sw4=False,
                        plot_stratigraphy=False,
                        stratigraphy_flat=False,
                        stratigraphy_max_points_per_layer=300000,
                        stratigraphy_max_display_depth_m=None,
                        h5_export_name="sw4_package.h5"):
        """Export model sources and receivers to SW4 with cartesian topography.

        The domain is built from topography plus model geometry. If size_domain
        has None for x or y, that direction is computed automatically. The SW4
        input is written in local coordinates; plot_geometry shows the original
        coordinates, and plot_geometry_sw4 shows the local SW4 box.

        Set ``refine_fmax`` to have the exporter derive SW4 ``refinement
        zmax=...`` lines from the crust layering, so shallow soft layers get
        a finer grid than the deep fast ones instead of forcing ``h`` fine
        enough for the softest layer everywhere. See
        ``shakermaker.sw4_exporter.refinement.compute_layer_refinement``.

        Set ``plot_stratigraphy`` (needs ``plot_geometry``/``plot_geometry_sw4``
        too) to add a stratigraphic cross-section to the viewer -- real node
        spacing per crust layer, colour-coded like ``CrustModel.plot_profile()``,
        drawn on top of the existing scene without replacing anything. Its top
        surface follows the real topography.
        """
        if topo_file is None:
            raise ValueError("export_sw4_topo requires topo_file.")

        from shakermaker.sw4_exporter import SW4ExportConfig, SW4Exporter

        config = SW4ExportConfig(
            path=path or os.getcwd(),
            h=h,
            size_domain=size_domain,
            tmax=tmax,
            m0=m0,
            fileio_path=fileio_path,
            supergrid_gp=supergrid_gp,
            supergrid_pad_gp=supergrid_pad_gp,
            interface_blocks=interface_blocks,
            interface_block_delta=interface_block_delta,
            refine_fmax=refine_fmax,
            refine_n_per_wavelength=refine_n_per_wavelength,
            refine_round_zmax=refine_round_zmax,
            station_prefix=station_prefix,
            topo_file=topo_file,
            topo_zmax=topo_zmax,
            write_topography_z0_stations=write_topography_z0_stations,
            shakermaker_stations=shakermaker_stations,
            shakermaker_stations_to_surface=shakermaker_stations_to_surface,
            domain_sw4=domain_sw4,
            domain_sw4_size=domain_sw4_size,
            plot_geometry=plot_geometry,
            plot_geometry_sw4=plot_geometry_sw4,
            plot_stratigraphy=plot_stratigraphy,
            stratigraphy_flat=stratigraphy_flat,
            stratigraphy_max_points_per_layer=stratigraphy_max_points_per_layer,
            stratigraphy_max_display_depth_m=stratigraphy_max_display_depth_m,
            h5_export_name=h5_export_name,
        )
        return SW4Exporter(self, config).write()

    def write(self, writer):
        writer.write(self._receivers)

    def enable_mpi(self, rank, nprocs):
        self._mpi_rank = rank
        self._mpi_nprocs = nprocs

    def mpi_is_master_process(self):
        return self.mpi_rank == 0

    @property
    def mpi_rank(self):
        return self._mpi_rank

    @property
    def mpi_nprocs(self):
        return self._mpi_nprocs
