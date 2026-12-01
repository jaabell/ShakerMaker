"""
shakermaker.py  --  ShakerMaker simulation engine, OP architecture.

Three-stage pipeline with O(1) Green's Function lookup via pair_to_slot:

  Stage 0  gen_pairs
      Identifies unique geometries (dh, z_src, z_rec) across all
      (station, source) pairs and builds the flat mapping
          pair_to_slot[i_station * nsources + i_psource] = k

      Algorithm: MPI-parallel geometry + Numba-compiled JAA greedy.
      All ranks compute geometry in parallel; rank 0 runs the greedy
      slot-finding (compiled with Numba @njit for 100-500x speedup
      vs plain Python) and writes the HDF5 mapping file.

  Stage 1  compute_gf
      Computes the FK kernel (tdata) for each unique slot k. Slots that share
      the source and receiver depths and lie within hs (the finite thickness
      of the split crust) are computed in one multi-distance core call.
      MPI parallel: workers compute, rank 0 collects and writes to HDF5.

      HDF5 layout (new, efficient):
        /tdata   shape=(n_slots, nt, 9)    float64  chunks=(1,nt,9)    gzip
                 or, with SM_GF_F32=1, float32 holding only the smth*nfft
                 non-zero samples (attribute nt_full = 2*nfft)
        /t0      shape=(n_slots,)          float64
      One dataset per quantity (not one dataset per slot), so metadata
      overhead is O(1) regardless of the number of slots.

  Stage 2  run_fast
      For every (station, source) pair, retrieves tdata via O(1) lookup,
      calls _call_core_fast, convolves with the source time function, and
      accumulates the station response.
      MPI parallel: stations distributed across ranks.

Orchestrator:
  run_nearest(stage=0|1|2|'0_1'|'all')

Debug / validation (no database):
  run()

STKO geometry export:
  export_drm_geometry()

Legacy HDF5 migration (JAA / PXP databases with tdata_dict):
  build_pair_to_slot_from_legacy_h5()

HDF5 database -- two files (separated to keep mapping light):
  {name}_map.h5
    /pairs_to_compute  (n_slots, 2)   int32   representative [i_sta, i_src]
    /dh_of_pairs       (n_slots,)     float64 horizontal distance per slot
    /dv_of_pairs       (n_slots,)     float64 vertical distance per slot
    /zrec_of_pairs     (n_slots,)     float64 receiver depth per slot
    /zsrc_of_pairs     (n_slots,)     float64 source depth per slot
    /pair_to_slot      (nsta*nsrc,)   int32   flat index -> slot k
    /nstations         scalar         int
    /nsources          scalar         int
    /delta_h           scalar         float64
    /delta_v_rec       scalar         float64
    /delta_v_src       scalar         float64

  {name}_gf.h5
    /tdata   (n_slots, nt, 9)    float64  chunks=(1,nt,9)    gzip=4
             compact layout (SM_GF_F32=1): float32, nt = smth*nfft, attribute
             nt_full = 2*nfft; Stage 2 reads both and zero-pads the compact one
    /t0      (n_slots,)          float64
    Note: nt = actual samples from core.subgreen (= nfft when smth=1,
          = smth*nfft otherwise). Dataset created lazily on first slot.
"""

import copy
import os
import re
import sys
import threading
import traceback
import logging
import numpy as np
import h5py
from time import perf_counter, sleep

from shakermaker.crustmodel import CrustModel
from shakermaker.faultsource import FaultSource
from shakermaker.stationlist import StationList
from shakermaker.stationlistwriter import StationListWriter
from shakermaker.station import add_shifted, lagrange4_taps
from shakermaker import core

# Windows change: the default Windows thread stack is ~1 MB, which is not
# enough for the Fortran FK core with large nfft (e.g. 16384 needs ~4 MB).
# _win_run() relaunches a callable in a 64 MB thread on Windows only.
# On Linux/macOS it is a transparent no-op (calls fn directly).
_WIN_STACK_SIZE = 64 * 1024 * 1024  # 64 MB

# Stage 0 computes the pair geometry for this many pairs at a time (rounded to
# whole stations), so its memory does not grow with the number of pairs.
_S0_BLOCK_PAIRS = 1 << 21


def _win_run(fn, *args, **kwargs):
    """Call fn(*args, **kwargs) in a 64 MB stack thread on Windows only."""
    if sys.platform != 'win32':
        return fn(*args, **kwargs)
    result = [None]
    error  = [None]
    def _target():
        threading.current_thread()._sm_large_stack = True
        try:
            result[0] = fn(*args, **kwargs)
        except Exception as exc:
            error[0] = exc
    old_size = threading.stack_size()
    try:
        threading.stack_size(_WIN_STACK_SIZE)
        t = threading.Thread(target=_target)
        t.start()
        t.join()
    finally:
        threading.stack_size(old_size)
    if error[0] is not None:
        raise error[0]
    return result[0]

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


# ---------------------------------------------------------------------------
# Module-level helpers  (shared by all methods, no duplication)
# ---------------------------------------------------------------------------

def _perf_counters():
    """Return a dict of zeroed timing accumulators."""
    return {k: np.zeros(1, dtype=np.double)
            for k in ('core', 'send', 'recv', 'conv', 'add', 'write', 'zip', 'split', 'read',
                      'wstation', 'wclose')}


# Optional performance record (off by default, results unchanged):
#   SM_PERF_JSON=<dir>   every rank writes <dir>/<stage>_rank<NNNN>.json with all
#                        timing counters, wall time and peak RSS; rank 0 adds the
#                        writer timeline and run_nearest's per-stage wall times.
#   SM_NODE_MONITOR=<s>  one sampler thread per node (CPU, memory, network, disk)
#                        writing <dir>/node_<host>.jsonl every <s> seconds.
_PERF_JSON_DIR = os.environ.get("SM_PERF_JSON", "")
_PERF_EXTRA = {}


def _perf_timeline(key, item):
    """Append an item to a per-rank timeline kept only when SM_PERF_JSON is set."""
    if _PERF_JSON_DIR:
        _PERF_EXTRA.setdefault(key, []).append(item)


def _perf_dump(stage, c, total):
    """Write this rank's counters for one stage to SM_PERF_JSON (if set)."""
    if not _PERF_JSON_DIR:
        return
    import json, resource, socket
    try:
        os.makedirs(_PERF_JSON_DIR, exist_ok=True)
        rec = {"stage": stage, "rank": rank, "nprocs": nprocs,
               "host": socket.gethostname(), "wall_s": total,
               "counters_s": {k: float(v[0]) for k, v in c.items()},
               "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
               "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}
        rec.update({k: v for k, v in _PERF_EXTRA.items()})
        with open(os.path.join(_PERF_JSON_DIR, f"{stage}_rank{rank:04d}.json"), "w") as f:
            json.dump(rec, f)
    except Exception:
        traceback.print_exc()
    _PERF_EXTRA.clear()


class _NodeMonitor:
    """One sampler thread per node (local rank 0), enabled by SM_NODE_MONITOR."""

    def __init__(self):
        self._thread = None
        self._stop = None
        self._started = False      # set on every rank, so the collective runs once

    @staticmethod
    def _read():
        with open("/proc/stat") as f:
            cpu = [int(x) for x in f.readline().split()[1:]]
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable"):
                    mem[k] = int(v.split()[0])
        rx = tx = 0
        with open("/proc/net/dev") as f:
            for line in f.readlines()[2:]:
                name, data = line.split(":", 1)
                if name.strip() == "lo":
                    continue
                d = data.split()
                rx += int(d[0]); tx += int(d[8])
        rd = wr = 0
        with open("/proc/diskstats") as f:
            for line in f:
                d = line.split()
                if re.match(r"^(nvme\d+n\d+|sd[a-z]+)$", d[2]):
                    rd += int(d[5]); wr += int(d[9])
        return cpu, mem, rx, tx, rd, wr

    def start(self):
        interval = float(os.environ.get("SM_NODE_MONITOR", "0") or 0)
        if interval <= 0 or not _PERF_JSON_DIR or self._started:
            return
        self._started = True
        local = comm.Split_type(MPI.COMM_TYPE_SHARED) if (use_mpi and nprocs > 1) else None
        is_leader = local is None or local.Get_rank() == 0
        if local is not None:
            local.Free()
        if not is_leader:
            return
        import json, socket, threading
        from time import time as _wall
        os.makedirs(_PERF_JSON_DIR, exist_ok=True)
        path = os.path.join(_PERF_JSON_DIR, f"node_{socket.gethostname()}.jsonl")
        self._stop = threading.Event()

        def run():
            prev = self._read(); t_prev = perf_counter()
            with open(path, "a") as f:
                while not self._stop.wait(interval):
                    cur = self._read(); t = perf_counter(); dtw = max(t - t_prev, 1e-9)
                    idle = lambda c_: c_[3] + c_[4]
                    tot = sum(cur[0]) - sum(prev[0]); busy = tot - (idle(cur[0]) - idle(prev[0]))
                    f.write(json.dumps({"t": _wall(), "cpu_busy_pct": 100.0 * busy / max(tot, 1),
                                        "mem_avail_mb": cur[1].get("MemAvailable", 0) / 1024.0,
                                        "net_rx_mbs": (cur[2] - prev[2]) / dtw / 1e6,
                                        "net_tx_mbs": (cur[3] - prev[3]) / dtw / 1e6,
                                        "disk_rd_mbs": (cur[4] - prev[4]) * 512 / dtw / 1e6,
                                        "disk_wr_mbs": (cur[5] - prev[5]) * 512 / dtw / 1e6}) + "\n")
                    f.flush()
                    prev, t_prev = cur, t

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None


_NODE_MONITOR = _NodeMonitor()


def _timed_write(writer, station, i_station, c, t_begin):
    """writer.write_station with its time added to c['wstation'] (and to the
    SM_PERF_JSON write timeline: station, start since the stage began, seconds)."""
    t1 = perf_counter()
    writer.write_station(station, i_station)
    dtw = perf_counter() - t1
    c['wstation'] += dtw
    _perf_timeline("write_timeline", (int(i_station), round(t1 - t_begin, 4), round(dtw, 5)))


# Stage 2 convolution mode. 'legacy' (default) calls stf.convolve
# three times per pair. 'fast' resamples each source time function once per run,
# convolves the three components in one FFT and only up to the last sample that
# add_to_response will keep (the convolution is causal, so the kept samples are the
# same up to FFT round-off). Set with SM_S2_CONV (read when Stage 2 starts).


class _STFCache:
    """Source time functions resampled onto the Stage 2 grid, one per (STF, dt).

    dt is the pair's own t[1] - t[0], which differs from the nominal dt in the last
    bits and can change the length of the resampled STF by one sample; keying on the
    exact value reproduces stf.convolve exactly (a handful of distinct values per run).
    """

    def __init__(self):
        self._c = {}

    def get(self, stf, dt):
        hit = self._c.get((id(stf), dt))
        if hit is not None and hit[0] is stf:
            return hit[1]
        if len(stf.data) == 1:
            r = (None, stf.data[0])
        else:
            from scipy.interpolate import interp1d
            t_r = np.arange(stf.t[0], stf.t[-1] + dt, dt)
            r = (interp1d(stf.t, stf.data, bounds_error=False, fill_value=0.0)(t_r), None)
        self._c[(id(stf), dt)] = (stf, r)
        return r


class _AtDepth:
    """Station stand-in at another depth for the Stage 2 FK calls (only ``x`` is read)."""
    __slots__ = ("x",)

    def __init__(self, station, z):
        self.x = np.array([station.x[0], station.x[1], z], dtype=np.float64)


def _subtrav_t0(crust_for, z_src, z_rec, x, tbdt, cache):
    """t0 that subgreen / subgreen2 return for one pair (same float32 casts and flip).

    crust_for(z_src, z_rec) gives the model split at both depths; cache keeps the
    core arguments of each depth pair.
    """
    key = (float(z_src), float(z_rec))
    args = cache.get(key)
    if args is None:
        aux = crust_for(z_src, z_rec)
        mb = aux.nlayers
        src = aux.get_layer(z_src) + 1
        rcv = aux.get_layer(z_rec) + 1
        a = np.asarray(aux.a, dtype=np.float32); d = np.asarray(aux.d, dtype=np.float32)
        if rcv > src:
            src, rcv = mb - src + 2, mb - rcv + 2
            a, d = a[::-1].copy(), d[::-1].copy()
        args = cache[key] = (mb, a, d, src, rcv)
    mb, a, d, src, rcv = args
    tt0 = core.subtrav(mb, a, d, src, rcv, np.float32(x))
    return np.float32(np.float32(tt0) - tbdt)


def _conv3(cache, stf, z, e, n, dti, keep):
    """z, e, n convolved with stf, first 'keep' samples, as stf.convolve does it."""
    if keep <= 0:
        return np.zeros((3, 0))
    zen = np.vstack((z[:keep], e[:keep], n[:keep]))
    stf_r, scale = cache.get(stf, dti)
    if stf_r is None:
        return zen * scale
    from scipy.signal import fftconvolve
    return fftconvolve(zen, stf_r[None, :], mode="full", axes=-1)[:, :keep] * dti


# Green's function database layout. The core returns tdata in float32
# and, with smth = 1, only the first smth*nfft of its 2*nfft samples are non-zero.
# SM_GF_F32=1 makes Stage 1 store float32 and only those samples (attribute nt_full on
# /tdata keeps 2*nfft); Stage 2 reads both layouts, zero-padding the new one back.


def _read_tdata(ds, k, nt_full):
    """Row k of /tdata as the (2*nfft, 9) array subgreen2 expects, any layout."""
    x = ds[k]
    if nt_full is None:                      # original layout: float64, all samples
        return np.ascontiguousarray(x, dtype=np.float64)
    out = np.zeros((nt_full, 9), dtype=np.float32)
    out[:x.shape[0]] = x
    return out


_PERF_STATS_DEBUG = os.environ.get("SHAKERMAKER_PERF_STATS_DEBUG", "0") == "1"


def _dbg(msg):
    """Per-rank, timestamped, flushed diagnostic print -- only when
    SHAKERMAKER_PERF_STATS_DEBUG=1 is set in the environment. Used to
    pinpoint exactly which rank/call hangs inside a blocking MPI collective,
    since a hang (unlike an exception) leaves no trace otherwise. This is
    for the Stage 2 MPI hang -- the *second*, still-unexplained one
    that reproduces even with the comm.Abort() and close()-timeout fixes in
    place, so the culprit must be somewhere neither of those covers.
    """
    if _PERF_STATS_DEBUG:
        print(f"[DBG t={perf_counter():.1f}] rank={rank} {msg}", flush=True)


def _print_perf_stats(c, total, stage="stage"):
    """Reduce timing counters across MPI ranks and print on rank 0.

    Every counter is reported (max, min and mean over ranks); the per-rank
    values also go to SM_PERF_JSON when that is set.
    """
    _perf_dump(stage, c, total)
    if not (use_mpi and nprocs > 1):
        return
    _dbg("entered _print_perf_stats")
    if rank == 0:
        print("\nPerformance statistics (all MPI processes):")
    for key in c:
        mx = np.array([-np.inf]); mn = np.array([np.inf]); sm = np.array([0.0])
        _dbg(f"before Reduce(MAX, {key})")
        comm.Reduce(c[key], mx, op=MPI.MAX, root=0)
        _dbg(f"after  Reduce(MAX, {key})")
        _dbg(f"before Reduce(MIN, {key})")
        comm.Reduce(c[key], mn, op=MPI.MIN, root=0)
        _dbg(f"after  Reduce(MIN, {key})")
        comm.Reduce(c[key], sm, op=MPI.SUM, root=0)
        if rank == 0 and total > 0 and mx[0] > 0:
            print(f"  time_{key:9s}:  "
                  f"max={mx[0]:.3f}s ({mx[0]/total*100:.2f}%)  "
                  f"min={mn[0]:.3f}s ({mn[0]/total*100:.2f}%)  "
                  f"mean={sm[0]/nprocs:.3f}s")
    _dbg("leaving _print_perf_stats")


def _eta_str(elapsed, done, total):
    """Return 'H:MM:SS.s' ETA string."""
    if done <= 0:
        return "??:??:??"
    rem = elapsed / done * (total - done)
    hh  = int(rem) // 3600
    mm  = (int(rem) % 3600) // 60
    ss  = rem % 60
    return f"{hh}:{mm:02d}:{ss:04.1f}"


# ---------------------------------------------------------------------------
# ShakerMaker
# ---------------------------------------------------------------------------


def _wait_and_open_h5(path, mode, timeout=60.0, poll_interval=1.0):
    """Open an HDF5 file another MPI rank just finished writing elsewhere.

    Rank 0 creates ``_map.h5`` (Stage 0) or ``_gf.h5`` (Stage 1) and closes
    it before a ``comm.Barrier()`` releases the other ranks, but the
    Barrier only synchronizes MPI -- it says nothing about when a shared
    filesystem (e.g. NFS across compute nodes) makes that new file visible
    to processes running on *other* nodes. Without this, ranks on nodes
    other than rank 0's can hit a transient FileNotFoundError right after
    the barrier even though the file exists. Poll for existence and retry
    the open instead of failing on the first attempt.
    """
    deadline = perf_counter() + timeout
    last_error = None
    while perf_counter() < deadline:
        if os.path.exists(path):
            try:
                return h5py.File(path, mode, locking=False)
            except OSError as exc:
                last_error = exc
        sleep(poll_interval)
    raise FileNotFoundError(
        f"Timed out after {timeout:.0f}s waiting for {path!r} to become "
        f"visible on this node (last error: {last_error})."
    )


def _close_with_timeout(f, timeout=30.0, label=""):
    """Close a file handle without letting a stuck close() hang the whole MPI job.

    An HDF5 file's close() can block for a long time under NFS close-to-open
    consistency (the client may sync/invalidate state with the server on
    close), even for a handle that was only ever opened read-only. A rank
    stuck here never reaches the comm.Reduce() calls in _print_perf_stats(),
    and unlike an exception, a blocked call raises nothing for any
    try/except to catch -- every other rank just waits forever.

    Run the close in a daemon thread and give up waiting after `timeout`
    seconds: if it's still not done, warn and move on rather than block
    indefinitely. The abandoned thread keeps running in the background (or
    the OS reclaims the fd when the process eventually exits) -- we only
    care about not hanging the collective that follows.
    """
    result = {}

    def _do_close():
        try:
            f.close()
            result['ok'] = True
        except Exception as exc:
            result['exc'] = exc

    t = threading.Thread(target=_do_close, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        print(f"[WARNING] rank={rank} close() of {label!r} did not finish "
              f"within {timeout:.0f}s (possible NFS stall) -- abandoning it "
              f"and continuing.", flush=True)
    elif 'exc' in result:
        raise result['exc']


class ShakerMaker:
    """Main ShakerMaker class: defines a model, links components,
    sets simulation parameters and executes the pipeline.

    OP architecture: three-stage pipeline with O(1) Green's Function lookup.
    See module docstring for full description.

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

    # =========================================================================
    # run()  --  direct pair-by-pair, no database  (debug / legacy method)
    # =========================================================================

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

        Useful for debugging and validating results against the OP pipeline.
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
                        tdata, z, e, n, t0 = self._call_core(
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

        _print_perf_stats(c, perf_time_total, 'run')
    # =========================================================================
    # Stage 0  --  gen_pairs
    # =========================================================================

    def gen_pairs(self,
                     h5_database_name,
                     delta_h=0.04,
                     delta_v_rec=0.002,
                     delta_v_src=0.2,
                     npairs_max=200000,
                     showProgress=True):
        """Stage 0 of the OP pipeline.

        Scans all (station, source) pairs, identifies geometrically unique
        slots based on (dh, z_src, z_rec) tolerances, and builds the flat
        mapping array::

            pair_to_slot[i_station * nsources + i_psource] = k

        **Algorithm.** The pairs are visited in canonical order (station by
        station, source by source). A pair joins the existing slot that
        covers it (every difference within its tolerance) with the smallest
        L1 distance, the lowest slot index on ties; if no slot covers it, it
        opens a new one. The decisions are sequential: each depends on the
        slots opened by the pairs before it.

        By default (Numba installed) rank 0 builds the map alone with
        :meth:`_gen_pairs_fast`: the candidate slots are looked up in a hash
        table, so the cost is linear in the number of pairs instead of
        pairs x slots; the geometry is computed one block of stations at a
        time; memory is about 4 bytes per pair. The other ranks wait at a
        ``Barrier``. ``SM_S0_LEGACY=1`` (or no Numba) runs the previous
        implementation (geometry on every rank, ``Gatherv`` to rank 0 and a
        search over every slot for every pair), which writes the same map.

        Complexity:
          - default : O(n_pairs), one process.
          - legacy  : O(n_pairs x n_slots) on rank 0, plus 32 bytes per
                      pair gathered on rank 0.

        Writes to ``h5_database_name``:

        - ``/pairs_to_compute``  (n_slots, 2)  representative [i_sta, i_src]
        - ``/dh_of_pairs``       (n_slots,)    horizontal distance
        - ``/dv_of_pairs``       (n_slots,)    vertical distance
        - ``/zrec_of_pairs``     (n_slots,)    receiver depth
        - ``/zsrc_of_pairs``     (n_slots,)    source depth
        - ``/pair_to_slot``      (nsta*nsrc,)  flat index -> slot index k
        - ``/delta_h``, ``/delta_v_rec``, ``/delta_v_src``
        - ``/nstations``, ``/nsources``

        :param h5_database_name: HDF5 file path (full path, including .h5).
        :type h5_database_name: str
        :param delta_h: Horizontal distance tolerance (km).
        :type delta_h: double
        :param delta_v_rec: Receiver depth tolerance (km).
        :type delta_v_rec: double
        :param delta_v_src: Source depth tolerance (km).
        :type delta_v_src: double
        :param npairs_max: Kept for API compatibility; not used internally.
        :type npairs_max: integer
        :param showProgress: Print per-rank timing lines.
        :type showProgress: bool
        """
        # Default: the same map, built by rank 0 alone (see _gen_pairs_fast).
        # SM_S0_LEGACY=1, or no Numba, keeps the previous implementation below.
        try:
            import numba  # noqa: F401
            _fast = os.environ.get("SM_S0_LEGACY", "0") != "1"
        except ImportError:
            _fast = False
        if _fast:
            if rank == 0:
                self._gen_pairs_fast(h5_database_name, delta_h, delta_v_rec,
                                     delta_v_src, showProgress)
            if use_mpi and nprocs > 1:
                comm.Barrier()
            return

        # ------------------------------------------------------------------
        # JAA greedy compiled to native C with Numba.
        # Defined inside the method so it is always available even if Numba
        # was imported after the module was loaded.  The @njit decorator
        # compiles on first call; subsequent calls use the cached binary.
        #
        # This is EXACTLY the same algorithm as JAA:
        #   for each pair in canonical order:
        #     if no existing slot covers it -> create new slot (anchor = pair)
        #     else -> assign to nearest covering slot (L1 distance)
        #
        # The inner loop over existing slots is a plain C for-loop in
        # compiled code, giving 100--500x speedup over the Python version
        # while producing bit-for-bit identical slot arrays and pair_to_slot.
        # ------------------------------------------------------------------
        try:
            from numba import njit as _njit

            # nogil: a compiled call that holds the GIL for the whole grouping
            # stops every other thread of rank 0, including the node monitor.
            @_njit(nogil=True)
            def _greedy_jaa(dh_arr, zsrc_arr, zrec_arr,
                             delta_h, delta_v_src, delta_v_rec):
                N         = len(dh_arr)
                slot_dh   = np.empty(N, dtype=np.float64)
                slot_zsrc = np.empty(N, dtype=np.float64)
                slot_zrec = np.empty(N, dtype=np.float64)
                p2s       = np.full(N, -1, dtype=np.int32)
                n_slots   = 0

                for i in range(N):
                    if n_slots == 0:
                        slot_dh[0]   = dh_arr[i]
                        slot_zsrc[0] = zsrc_arr[i]
                        slot_zrec[0] = zrec_arr[i]
                        p2s[i]       = 0
                        n_slots      = 1
                    else:
                        # Find covering slot closest in L1 norm
                        found     = -1
                        best_dist = 1e18
                        for k in range(n_slots):
                            d_dh  = dh_arr[i]   - slot_dh[k]
                            d_zs  = zsrc_arr[i] - slot_zsrc[k]
                            d_zr  = zrec_arr[i] - slot_zrec[k]
                            if d_dh  < 0.0: d_dh  = -d_dh
                            if d_zs  < 0.0: d_zs  = -d_zs
                            if d_zr  < 0.0: d_zr  = -d_zr
                            if (d_dh <= delta_h and
                                    d_zs <= delta_v_src and
                                    d_zr <= delta_v_rec):
                                dist = d_dh + d_zs + d_zr
                                if dist < best_dist:
                                    best_dist = dist
                                    found     = k
                        if found == -1:
                            slot_dh[n_slots]   = dh_arr[i]
                            slot_zsrc[n_slots] = zsrc_arr[i]
                            slot_zrec[n_slots] = zrec_arr[i]
                            p2s[i]             = n_slots
                            n_slots           += 1
                        else:
                            p2s[i] = found

                return (slot_dh[:n_slots], slot_zsrc[:n_slots],
                        slot_zrec[:n_slots], p2s)

            _use_numba = True

        except ImportError:
            _use_numba = False

        if rank == 0:
            if _use_numba:
                print("  Numba available -- greedy will run compiled (fast path)")
            else:
                print("  Numba NOT available -- greedy runs in Python (slow path).")
                print("  Install numba for 100-500x speedup: pip install numba")

        # ------------------------------------------------------------------
        # Pure-Python fallback (identical algorithm, no Numba dependency).
        # Used automatically when Numba is not installed.
        # ------------------------------------------------------------------
        def _greedy_jaa_python(dh_arr, zsrc_arr, zrec_arr,
                                delta_h, delta_v_src, delta_v_rec):
            N = len(dh_arr)
            slot_dh   = np.empty(N, dtype=np.float64)
            slot_zsrc = np.empty(N, dtype=np.float64)
            slot_zrec = np.empty(N, dtype=np.float64)
            p2s       = np.full(N, -1, dtype=np.int32)
            n_slots   = 0
            for i in range(N):
                if n_slots == 0:
                    slot_dh[0]   = dh_arr[i]
                    slot_zsrc[0] = zsrc_arr[i]
                    slot_zrec[0] = zrec_arr[i]
                    p2s[i]       = 0
                    n_slots      = 1
                else:
                    not_covered = (
                        (np.abs(dh_arr[i]   - slot_dh[:n_slots])   > delta_h)    |
                        (np.abs(zsrc_arr[i] - slot_zsrc[:n_slots]) > delta_v_src) |
                        (np.abs(zrec_arr[i] - slot_zrec[:n_slots]) > delta_v_rec)
                    )
                    if np.all(not_covered):
                        slot_dh[n_slots]   = dh_arr[i]
                        slot_zsrc[n_slots] = zsrc_arr[i]
                        slot_zrec[n_slots] = zrec_arr[i]
                        p2s[i]             = n_slots
                        n_slots           += 1
                    else:
                        covered = np.where(~not_covered)[0]
                        dist = (np.abs(dh_arr[i]   - slot_dh[covered]) +
                                np.abs(zsrc_arr[i] - slot_zsrc[covered]) +
                                np.abs(zrec_arr[i] - slot_zrec[covered]))
                        p2s[i] = covered[np.argmin(dist)]
            return (slot_dh[:n_slots], slot_zsrc[:n_slots],
                    slot_zrec[:n_slots], p2s)

        nsources  = self._source.nsources
        nstations = self._receivers.nstations
        N         = nstations * nsources          # total pairs

        title = (f"ShakerMaker Gen GF database pairs begin. "
                 f"{delta_h=} {delta_v_rec=} {delta_v_src=}")
        if rank == 0:
            print(f"\n\n{title}")
            print("-" * len(title))
            print(f"  Stations    : {nstations}")
            print(f"  Sources     : {nsources}")
            print(f"  Total pairs : {N}")
            print(f"  Max slots   : {npairs_max}  (kept for API compat)")
            print(f"  MPI ranks   : {nprocs}  (geometry parallel, greedy Numba-compiled)")

        t0_global = perf_counter()

        # ------------------------------------------------------------------
        # Step 1: every rank computes geometry for its contiguous station
        # slice using fully vectorised NumPy -- no Python loop over pairs.
        # ------------------------------------------------------------------
        base, rem = divmod(nstations, nprocs)
        r_start   = rank * base + min(rank, rem)
        r_end     = r_start + base + (1 if rank < rem else 0)
        my_nsta   = r_end - r_start

        # Pre-fetch coordinates once -- avoids repeated Python attribute access
        # reshape(-1, 3) guarantees 2-D shape even when my_nsta == 0
        # (happens when nprocs > nstations, e.g. 48 ranks for 1 station)
        my_sta = np.array(
            [self._receivers.get_station_by_id(i).x
             for i in range(r_start, r_end)],
            dtype=np.float64).reshape(-1, 3)         # (my_nsta, 3)
        src_coords = np.array(
            [self._source.get_source_by_id(j).x
             for j in range(nsources)],
            dtype=np.float64).reshape(-1, 3)         # (nsources, 3)

        # Tile to full (my_nsta * nsources, 3) -- broadcasting, no loop
        sta_rep  = np.repeat(my_sta,    nsources, axis=0)  # (my_n*nsrc, 3)
        src_tile = np.tile(src_coords, (my_nsta,  1))      # (my_n*nsrc, 3)

        d_xy   = sta_rep[:, :2] - src_tile[:, :2]
        dh_loc = np.sqrt(np.einsum('ij,ij->i', d_xy, d_xy))  # horizontal dist
        zs_loc = src_tile[:, 2]                               # z_src per pair
        zr_loc = sta_rep[:, 2]                                # z_rec per pair
        dv_loc = np.abs(zr_loc - zs_loc)                      # vertical dist

        t1_geom = perf_counter()
        if showProgress:
            print(f"  [Rank {rank}] geometry ({my_nsta * nsources:,} pairs): "
                  f"{t1_geom - t0_global:.3f}s")

        # ------------------------------------------------------------------
        # Step 2: gather all geometry on rank 0 via Gatherv.
        # Each rank sends 4 float64 per pair: dh, dv, z_src, z_rec.
        # ------------------------------------------------------------------
        local_geom = np.ascontiguousarray(
            np.column_stack([dh_loc, dv_loc, zs_loc, zr_loc]))  # (my_n*nsrc, 4)
        my_size    = my_nsta * nsources

        if use_mpi and nprocs > 1:
            all_sizes = np.array(comm.allgather(my_size), dtype=np.int64)
            counts    = (all_sizes * 4).tolist()
            displ     = [0] + list(np.cumsum(counts[:-1]))
            if rank == 0:
                recv_geom = np.empty(N * 4, dtype=np.float64)
            else:
                recv_geom = None
            comm.Gatherv(local_geom.ravel(),
                         [recv_geom, counts, displ, MPI.DOUBLE],
                         root=0)
        else:
            recv_geom = local_geom.ravel()

        # ------------------------------------------------------------------
        # Steps 3--4 run exclusively on rank 0.
        # ------------------------------------------------------------------
        if rank == 0:
            t2_gather = perf_counter()
            if showProgress:
                print(f"  [Rank 0] gather complete: {t2_gather - t1_geom:.3f}s")

            all_geom = recv_geom.reshape(N, 4)  # columns: dh, dv, zsrc, zrec
            dh_all   = np.ascontiguousarray(all_geom[:, 0])
            dv_all   = all_geom[:, 1]
            zs_all   = np.ascontiguousarray(all_geom[:, 2])
            zr_all   = np.ascontiguousarray(all_geom[:, 3])

            # ----------------------------------------------------------
            # Step 3: run JAA greedy in canonical pair order.
            #
            # If Numba is available the function is compiled to native C
            # on first call (warm-up is done below).  The algorithm is
            # identical to JAA: same slot decisions, same pair_to_slot.
            # ----------------------------------------------------------
            if _use_numba:
                # Warm-up: compile with a tiny slice so the JIT cost is
                # not measured inside the timed section.
                if showProgress:
                    print(f"  [Rank 0] warming up Numba JIT...")
                _greedy_jaa(dh_all[:1], zs_all[:1], zr_all[:1],
                            delta_h, delta_v_src, delta_v_rec)
                t3_warmup = perf_counter()
                if showProgress:
                    print(f"  [Rank 0] Numba JIT ready: {t3_warmup - t2_gather:.3f}s")

                t_greedy_start = perf_counter()
                slot_dh, slot_zsrc, slot_zrec, pair_to_slot_full = _greedy_jaa(
                    dh_all, zs_all, zr_all,
                    delta_h, delta_v_src, delta_v_rec)
            else:
                t_greedy_start = perf_counter()
                slot_dh, slot_zsrc, slot_zrec, pair_to_slot_full = _greedy_jaa_python(
                    dh_all, zs_all, zr_all,
                    delta_h, delta_v_src, delta_v_rec)

            slot_dv   = np.abs(slot_zrec - slot_zsrc)
            n_slots   = len(slot_dh)
            pair_to_slot_full = pair_to_slot_full.astype(np.int32)

            t4_greedy = perf_counter()
            if showProgress:
                print(f"  [Rank 0] JAA greedy ({N:,} pairs -> {n_slots} slots): "
                      f"{t4_greedy - t_greedy_start:.3f}s")

            # ----------------------------------------------------------
            # Step 4: build pairs_to_compute.
            # For each slot k, pick the first pair (in canonical order)
            # that was assigned to it -- this is the representative
            # [i_station, i_source] used in Stage 1.
            # ----------------------------------------------------------
            order        = np.argsort(pair_to_slot_full, kind='stable')
            _, first_occ = np.unique(pair_to_slot_full[order],
                                     return_index=True)
            repr_flat    = order[first_occ]           # canonical flat index

            sta_of_repr      = (repr_flat // nsources).astype(np.int32)
            src_of_repr      = (repr_flat  % nsources).astype(np.int32)
            pairs_to_compute = np.column_stack(
                [sta_of_repr, src_of_repr]).astype(np.int32)

            dh_of_pairs   = dh_all[repr_flat]
            dv_of_pairs   = dv_all[repr_flat]
            zsrc_of_pairs = zs_all[repr_flat]
            zrec_of_pairs = zr_all[repr_flat]

            # Sanity checks
            assert np.all(pair_to_slot_full >= 0), \
                "[Stage 0] BUG: pair_to_slot contains negative index"
            assert np.all(pair_to_slot_full < n_slots), \
                "[Stage 0] BUG: pair_to_slot index out of range"
            assert len(np.unique(pair_to_slot_full)) == n_slots, \
                "[Stage 0] BUG: some slots have zero pairs assigned"

            elapsed   = perf_counter() - t0_global
            reduction = (1.0 - n_slots / N) * 100.0
            print(f"\nNeed only {n_slots} pairs of {N} "
                  f"({n_slots / N * 100:.1f}% of total, "
                  f"{reduction:.1f}% reduction)")
            print(f"Stage 0 done. Time: {elapsed:.1f}s")

            # ----------------------------------------------------------
            # Step 5: write HDF5 database
            # ----------------------------------------------------------
            # Write mapping to _map.h5 (lightweight, always loadable without GF).
            # The GF data (_gf.h5) is written separately by compute_gf (Stage 1).
            map_file = h5_database_name.replace('.h5', '') + '_map.h5'
            with h5py.File(map_file, 'w', locking=False) as hf:
                hf.create_dataset("pairs_to_compute", data=pairs_to_compute)
                hf.create_dataset("dh_of_pairs",      data=dh_of_pairs)
                hf.create_dataset("dv_of_pairs",      data=dv_of_pairs)
                hf.create_dataset("zrec_of_pairs",    data=zrec_of_pairs)
                hf.create_dataset("zsrc_of_pairs",    data=zsrc_of_pairs)
                hf.create_dataset("pair_to_slot",     data=pair_to_slot_full)
                hf.create_dataset("delta_h",          data=delta_h)
                hf.create_dataset("delta_v_rec",      data=delta_v_rec)
                hf.create_dataset("delta_v_src",      data=delta_v_src)
                hf.create_dataset("nstations",        data=int(nstations))
                hf.create_dataset("nsources",         data=int(nsources))

            print(f"Mapping database written to: {map_file}")

        # All ranks wait here before Stage 1 starts
        if use_mpi and nprocs > 1:
            comm.Barrier()

    def _gen_pairs_fast(self, h5_database_name, delta_h, delta_v_rec,
                        delta_v_src, showProgress):
        """Stage 0 on the calling rank alone (the default), same map as the legacy path.

        - Grouping: a slot that covers a pair lies in one of the 27 cells
          around it when the cells are slightly larger than the tolerances.
          Only those slots are tested, with the greedy's coverage test, L1
          distance and tie rule (lowest slot index), so the decisions are the
          same and the cost no longer grows with the number of slots.
        - Geometry: computed for a block of stations at a time with the same
          NumPy expressions as gen_pairs; the (N, 4) array and the Gatherv
          are never built.
        - Representatives: pairs are visited in canonical order and only join
          slots that already exist, so the first pair of a slot is the one
          that created it. It is recorded on creation; no argsort or unique.
        """
        from numba import njit, types
        from numba.typed import Dict

        @njit(nogil=True)
        def _cell_key(a, b, c):
            return (a + 1048576) * 4398046511104 + (b + 1048576) * 2097152 + (c + 1048576)

        @njit(nogil=True)
        def _group_block(dh_arr, zsrc_arr, zrec_arr, base, p2s, head,
                         slot_dh, slot_zsrc, slot_zrec, nxt, anchor, n_slots,
                         delta_h, delta_v_src, delta_v_rec):
            ch = delta_h * (1.0 + 1e-9)
            cs = delta_v_src * (1.0 + 1e-9)
            cr = delta_v_rec * (1.0 + 1e-9)
            for j in range(len(dh_arr)):
                a = int(np.floor(dh_arr[j] / ch))
                b = int(np.floor(zsrc_arr[j] / cs))
                c = int(np.floor(zrec_arr[j] / cr))
                found = -1
                best_dist = 1e18
                for da in range(-1, 2):
                    for db in range(-1, 2):
                        for dc in range(-1, 2):
                            kk = _cell_key(a + da, b + db, c + dc)
                            if kk in head:
                                k = head[kk]
                                while k >= 0:
                                    d_dh = dh_arr[j] - slot_dh[k]
                                    d_zs = zsrc_arr[j] - slot_zsrc[k]
                                    d_zr = zrec_arr[j] - slot_zrec[k]
                                    if d_dh < 0.0: d_dh = -d_dh
                                    if d_zs < 0.0: d_zs = -d_zs
                                    if d_zr < 0.0: d_zr = -d_zr
                                    if (d_dh <= delta_h and d_zs <= delta_v_src and
                                            d_zr <= delta_v_rec):
                                        dist = d_dh + d_zs + d_zr
                                        if dist < best_dist or (dist == best_dist and k < found):
                                            best_dist = dist
                                            found = k
                                    k = nxt[k]
                if found == -1:
                    if n_slots == len(slot_dh):
                        grow = len(slot_dh)
                        slot_dh = np.concatenate((slot_dh, np.empty(grow)))
                        slot_zsrc = np.concatenate((slot_zsrc, np.empty(grow)))
                        slot_zrec = np.concatenate((slot_zrec, np.empty(grow)))
                        nxt = np.concatenate((nxt, np.empty(grow, dtype=np.int64)))
                        anchor = np.concatenate((anchor, np.empty(grow, dtype=np.int64)))
                    slot_dh[n_slots] = dh_arr[j]
                    slot_zsrc[n_slots] = zsrc_arr[j]
                    slot_zrec[n_slots] = zrec_arr[j]
                    anchor[n_slots] = base + j
                    kk = _cell_key(a, b, c)
                    nxt[n_slots] = head[kk] if kk in head else -1
                    head[kk] = n_slots
                    p2s[base + j] = n_slots
                    n_slots += 1
                else:
                    p2s[base + j] = found
            return slot_dh, slot_zsrc, slot_zrec, nxt, anchor, n_slots

        def _new_state(cap):
            return (Dict.empty(key_type=types.int64, value_type=types.int64),
                    np.empty(cap), np.empty(cap), np.empty(cap),
                    np.empty(cap, dtype=np.int64), np.empty(cap, dtype=np.int64))

        nsources = self._source.nsources
        nstations = self._receivers.nstations
        N = nstations * nsources
        print(f"\n\nShakerMaker Gen GF database pairs begin (one process). "
              f"{delta_h=} {delta_v_rec=} {delta_v_src=}")
        print(f"  Stations    : {nstations}")
        print(f"  Sources     : {nsources}")
        print(f"  Total pairs : {N}")

        t0 = perf_counter()
        sta = np.array([self._receivers.get_station_by_id(i).x for i in range(nstations)],
                       dtype=np.float64).reshape(-1, 3)
        src = np.array([self._source.get_source_by_id(j).x for j in range(nsources)],
                       dtype=np.float64).reshape(-1, 3)

        # Compile on a one-pair problem so the JIT is not timed with the grouping.
        h, a1, a2, a3, a4, a5 = _new_state(1)
        _group_block(np.zeros(1), np.zeros(1), np.zeros(1), 0, np.empty(1, dtype=np.int32),
                     h, a1, a2, a3, a4, a5, 0, delta_h, delta_v_src, delta_v_rec)
        t_jit = perf_counter()

        p2s = np.empty(N, dtype=np.int32)
        head, slot_dh, slot_zsrc, slot_zrec, nxt, anchor = _new_state(1024)
        n_slots = 0
        t_geom = 0.0
        block = max(1, _S0_BLOCK_PAIRS // max(nsources, 1))
        for s0 in range(0, nstations, block):
            s1 = min(s0 + block, nstations)
            tg = perf_counter()
            sta_rep = np.repeat(sta[s0:s1], nsources, axis=0)
            src_tile = np.tile(src, (s1 - s0, 1))
            d_xy = sta_rep[:, :2] - src_tile[:, :2]
            dh = np.sqrt(np.einsum('ij,ij->i', d_xy, d_xy))
            zs = np.ascontiguousarray(src_tile[:, 2])
            zr = np.ascontiguousarray(sta_rep[:, 2])
            t_geom += perf_counter() - tg
            slot_dh, slot_zsrc, slot_zrec, nxt, anchor, n_slots = _group_block(
                dh, zs, zr, s0 * nsources, p2s, head,
                slot_dh, slot_zsrc, slot_zrec, nxt, anchor, n_slots,
                delta_h, delta_v_src, delta_v_rec)
        t_group = perf_counter()

        slot_dh = slot_dh[:n_slots]
        slot_zsrc = slot_zsrc[:n_slots]
        slot_zrec = slot_zrec[:n_slots]
        repr_flat = anchor[:n_slots]
        pairs_to_compute = np.column_stack(
            [(repr_flat // nsources).astype(np.int32),
             (repr_flat % nsources).astype(np.int32)]).astype(np.int32)
        dv_of_pairs = np.abs(slot_zrec - slot_zsrc)
        assert p2s.min() >= 0 and p2s.max() < n_slots, \
            "[Stage 0] BUG: pair_to_slot index out of range"
        t_repr = perf_counter()

        if showProgress:
            print(f"  [S0 fast] Numba JIT: {t_jit - t0:.3f}s")
            print(f"  [S0 fast] geometry ({N:,} pairs, blocks of {block} stations): {t_geom:.3f}s")
            print(f"  [S0 fast] grouping ({N:,} pairs -> {n_slots} slots): "
                  f"{t_group - t_jit - t_geom:.3f}s")
            print(f"  [S0 fast] representatives: {t_repr - t_group:.3f}s")
        print(f"\nNeed only {n_slots} pairs of {N} "
              f"({n_slots / N * 100:.1f}% of total, {(1.0 - n_slots / N) * 100:.1f}% reduction)")
        print(f"Stage 0 done. Time: {t_repr - t0:.1f}s")

        map_file = h5_database_name.replace('.h5', '') + '_map.h5'
        with h5py.File(map_file, 'w', locking=False) as hf:
            hf.create_dataset("pairs_to_compute", data=pairs_to_compute)
            hf.create_dataset("dh_of_pairs",      data=slot_dh)
            hf.create_dataset("dv_of_pairs",      data=dv_of_pairs)
            hf.create_dataset("zrec_of_pairs",    data=slot_zrec)
            hf.create_dataset("zsrc_of_pairs",    data=slot_zsrc)
            hf.create_dataset("pair_to_slot",     data=p2s)
            hf.create_dataset("delta_h",          data=delta_h)
            hf.create_dataset("delta_v_rec",      data=delta_v_rec)
            hf.create_dataset("delta_v_src",      data=delta_v_src)
            hf.create_dataset("nstations",        data=int(nstations))
            hf.create_dataset("nsources",         data=int(nsources))
        print(f"Mapping database written to: {map_file} ({perf_counter() - t_repr:.1f}s)")

    # =========================================================================
    # Stage 1  --  compute_gf
    # =========================================================================

    def compute_gf(self,
                      h5_database_name,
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
                      verbose=False,
                      debugMPI=False,
                      showProgress=True):
        """Stage 1 of the OP pipeline.

        Computes the FK kernel (tdata) for every unique slot k produced by
        Stage 0. Reads ``h5_database_name`` and appends the group
        ``/tdata_dict`` to the same file.

        MPI: rank 0 coordinates and writes; worker ranks compute and send.

        :param h5_database_name: HDF5 file path (full path, including .h5).
        :type h5_database_name: str
        :param sigma: Its role is to damp the trace (at rate of exp(-sigma*t)) to reduce the wrap-arround.
        :type sigma: double
        :param nfft: Number of time-points to use in fft
        :type nfft: integer
        :param dt: Simulation time-step
        :type dt: double
        :param tb: Num. of samples before the first arrival.
        :type tb: integer
        :param taper: For low-pass filter, 0-1.
        :type taper: double
        :param smth: Densify the output samples by a factor of smth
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
        :param kc: It's kmax, equal to 1/hs. Because the kernels decay with k at rate of exp(-k*hs) at w=0, we require kmax > 10 to make sure we have have summed enough.
        :type kc: double
        :param verbose: Verbose output from the Fortran core.
        :type verbose: bool
        :param debugMPI: Write per-rank debug files.
        :type debugMPI: bool
        :param showProgress: Print ETA on rank 0.
        :type showProgress: bool
        """
        # Windows change: relaunch in a 64 MB stack thread so the
        # Fortran FK core has enough stack for large nfft values.
        if sys.platform == 'win32' and not getattr(threading.current_thread(), '_sm_large_stack', False):
            return _win_run(self.compute_gf,
                h5_database_name=h5_database_name,
                dt=dt, nfft=nfft, tb=tb, smth=smth, sigma=sigma,
                taper=taper, wc1=wc1, wc2=wc2, pmin=pmin, pmax=pmax,
                dk=dk, nx=nx, kc=kc, verbose=verbose,
                debugMPI=debugMPI, showProgress=showProgress)
        title = (f"ShakerMaker Gen Green's functions database begin. "
                 f"{dt=} {nfft=} {dk=} {tb=}")

        if rank == 0:
            print(f"\n\n{title}")
            print("-" * len(title))
            print(f"  MPI processes  : {nprocs}")
            print(f"  OpenMP threads : {os.environ.get('OMP_NUM_THREADS','not set')}")
            print(f"  Loading database: {h5_database_name}")
            # Stage 1 reads the mapping from the _map file (written by Stage 0)
            # and writes Green's Functions into a separate _gf file.
            # Separating them allows:
            #   - regenerating GF without touching the mapping
            #   - inspecting/migrating the mapping without loading GF
            map_file = h5_database_name.replace('.h5', '') + '_map.h5'
            gf_file  = h5_database_name.replace('.h5', '') + '_gf.h5'
            hfile = _wait_and_open_h5(map_file, 'r')
        else:
            map_file = h5_database_name.replace('.h5', '') + '_map.h5'
            gf_file  = h5_database_name.replace('.h5', '') + '_gf.h5'
            hfile = _wait_and_open_h5(map_file, 'r')

        pairs_to_compute = hfile["/pairs_to_compute"][:]
        npairs = len(pairs_to_compute)

        if rank == 0:
            print(f"  Slots to compute: {npairs}")
            print(f"  Map file : {map_file}")
            print(f"  GF  file : {gf_file}")
            # Create the GF file with a single resizable dataset.
            # /tdata is created lazily on the FIRST slot write using the real nt
            # from core.subgreen. nt != nfft when smth>1 (e.g. smth=2 -> nt=2*nfft).
            # chunks=(1, nt, 9): one chunk per slot -> O(1) random read in Stage 2.
            # float32: halves disk vs float64; gzip=4: ~3x compression.
            with h5py.File(gf_file, 'w', locking=False) as gf_h:
                # /tdata created lazily below once nt is known.
                gf_h.create_dataset(
                    't0',
                    shape=(0,),
                    maxshape=(None,),
                    dtype=np.float64)

            # Open GF file for appending
            hfile_gf = h5py.File(gf_file, 'r+', locking=False)

        if debugMPI:
            fid = open(f"rank_{rank}_stage1.debuginfo", "w")
            def printMPI(*args):
                fid.write(" ".join(str(a) for a in args) + "\n")
        else:
            fid = open(os.devnull, "w")
            printMPI = lambda *args: None

        self._logger.info(
            'ShakerMaker.compute_gf - starting\n'
            '\tNumber of sources: {}\n\tNumber of receivers: {}\n'
            '\tTotal src-rcv pairs: {}\n\tdt: {}\n\tnfft: {}'
            .format(self._source.nsources, self._receivers.nstations,
                    self._source.nsources * self._receivers.nstations, dt, nfft))

        if nprocs == 1 or rank == 0:
            next_pair, skip_pairs = rank, 1
        else:
            next_pair, skip_pairs = rank - 1, nprocs - 1

        perf_time_begin = perf_counter()
        c      = _perf_counters()
        tstart = perf_counter()
        ipair  = 0
        # Cache split CrustModels by (z_src, z_rec) to avoid deepcopy per slot.
        # _crust_cache_gf = {}

        # Dynamic master-worker scheduling; rank 0 also computes; slots are
        # handed out longest first.
        #   * rank 0 hands the next slot to whichever worker finishes first
        #     (MPI_ANY_SOURCE), two slots in flight per worker;
        #   * workers deflate each slot (zlib level 4 == HDF5 gzip filter) and
        #     send it with blocking sends (a large Isend does not progress
        #     while the worker is inside the Fortran core);
        #   * rank 0 runs a receiver/writer thread (all MPI traffic and the
        #     serial HDF5 writes, write_direct_chunk) while its main thread
        #     computes Green's functions from the same queue. This needs a
        #     core.so whose subgreen releases the GIL (f2py `threadsafe` in
        #     core.pyf) and MPI initialised with MPI_THREAD_MULTIPLE (the
        #     mpi4py default); SM_GF_RANK0_COMPUTE=0 disables it.
        #   * every rank measures the core time of each slot; rank 0 stores
        #     them in <gf_file>.slotcost.npy (seconds, one per slot). The HDF5
        #     file itself is unchanged.
        # File layout, dataset names, chunking and content are unchanged, so
        # Stage 2 reads it exactly as before. SM_GF_STATIC=1 falls back to the
        # original round-robin loop.
        _dyn = use_mpi and nprocs > 1 and os.environ.get("SM_GF_STATIC", "0") != "1"
        if _dyn:
            import zlib, queue, time as _time
            TAG_TASK, TAG_HDR, TAG_T0, TAG_DATA = 7101, 7102, 7103, 7104
            STOP = np.array([-1], dtype=np.int64)

            def _compute_slot(k, xmax=0.0):
                i_st, i_ps = pairs_to_compute[k]
                station = self._receivers.get_station_by_id(int(i_st))
                psource = self._source.get_source_by_id(int(i_ps))
                aux_crust = copy.deepcopy(self._crust)
                aux_crust.split_at_depth(psource.x[2])
                aux_crust.split_at_depth(station.x[2])
                t1 = perf_counter()
                tdata, z, e, n, t0 = self._call_core(
                    dt, nfft, tb, nx, sigma, smth,
                    wc1, wc2, pmin, pmax, dk, kc,
                    taper, aux_crust, psource, station, verbose, xmax=xmax)
                dtc = perf_counter() - t1
                c['core'] += dtc
                if _gf_f32:
                    tdata_c = np.ascontiguousarray(tdata[0, :, :smth * nfft].T, dtype=np.float32)
                else:
                    tdata_c = np.ascontiguousarray(tdata[0].T, dtype=np.float64)
                t1 = perf_counter()
                comp = np.frombuffer(zlib.compress(tdata_c.tobytes(), 4), dtype=np.uint8)
                c['zip'] += perf_counter() - t1
                return tdata_c.shape[0], float(t0), comp, dtc

            _gf_f32 = os.environ.get("SM_GF_F32", "0") == "1"

            # Several slots per core call. The core evaluates the wavenumber kernel
            # once per (omega, k) for all the distances of a call; only the Bessel
            # terms depend on the distance. Slots with the same (z_src, z_rec) whose
            # distance is <= hs (the total finite thickness of the split crust, as
            # the core computes it in float32) share the wavenumber step dk*pi/hs,
            # so one call with all of them returns, for each, exactly what a call
            # per slot returns. Slots beyond hs keep a call of their own. Every rank
            # builds the same groups. On by default; SM_GF_BATCH=0 restores one call
            # per slot. A call holds about 9*2*nfft*12 bytes per distance (tdata and
            # the wavenumber sums), so the distances per call are capped by
            # SM_GF_BATCH_MB (default 512) and SM_GF_BATCH_MAX (default 64).
            _batch = os.environ.get("SM_GF_BATCH", "1") != "0"
            _per_dist = 9 * 2 * nfft * 12
            _gmax = max(1, min(int(os.environ.get("SM_GF_BATCH_MAX", "64")),
                               int(float(os.environ.get("SM_GF_BATCH_MB", "512")) * 2**20 // _per_dist)))
            # SM_GF_XMAX=common: every slot of one (z_src, z_rec) is integrated with
            # the wavenumber step of the largest distance of that pair of depths
            # (dk*pi/xmax), instead of the step of its own call. With one
            # k grid per pair of depths, a call with many distances returns exactly
            # what separate calls return at any distance, so all the slots of a
            # pair of depths are batched, not only those within hs.
            _xmax_common = os.environ.get("SM_GF_XMAX", "call") == "common"
            _xkey = {}
            groups = []
            group_xmax = []
            if _batch or _xmax_common:
                _bykey, _hs = {}, {}
                for k in range(npairs):
                    i_st, i_ps = pairs_to_compute[k]
                    st = self._receivers.get_station_by_id(int(i_st))
                    ps = self._source.get_source_by_id(int(i_ps))
                    key = (float(ps.x[2]), float(st.x[2]))
                    if key not in _hs:
                        _cc = copy.deepcopy(self._crust)
                        _cc.split_at_depth(key[0]); _cc.split_at_depth(key[1])
                        h32 = np.float32(0.0)
                        for _d in np.asarray(_cc.d, dtype=np.float32):
                            h32 = np.float32(h32 + _d)
                        _hs[key] = h32
                    x = np.sqrt((ps.x[0] - st.x[0])**2 + (ps.x[1] - st.x[1])**2)
                    _xkey[key] = max(_xkey.get(key, 0.0), float(x))
                    if _xmax_common or np.float32(x) <= _hs[key]:
                        _bykey.setdefault(key, []).append(k)
                    else:
                        groups.append([k])
                        group_xmax.append(0.0)
                if not _batch:
                    _gmax = 1
                for key in sorted(_bykey):
                    ks = _bykey[key]
                    for i0 in range(0, len(ks), _gmax):
                        groups.append(ks[i0:i0 + _gmax])
                        group_xmax.append(_xkey[key] if _xmax_common else 0.0)
            else:
                groups = [[k] for k in range(npairs)]
                group_xmax = [0.0] * npairs
            ngroups = len(groups)

            def _compute_group(g):
                ks = groups[g]
                if len(ks) == 1:
                    nt_real, t0v, comp, dtc = _compute_slot(ks[0], group_xmax[g])
                    return [(ks[0], nt_real, t0v, comp)], dtc
                i_st, i_ps = pairs_to_compute[ks[0]]
                station = self._receivers.get_station_by_id(int(i_st))
                psource = self._source.get_source_by_id(int(i_ps))
                aux_crust = copy.deepcopy(self._crust)
                aux_crust.split_at_depth(psource.x[2])
                aux_crust.split_at_depth(station.x[2])
                xs = []
                for k in ks:
                    a_st, a_ps = pairs_to_compute[k]
                    st = self._receivers.get_station_by_id(int(a_st))
                    ps = self._source.get_source_by_id(int(a_ps))
                    xs.append(np.sqrt((ps.x[0] - st.x[0])**2 + (ps.x[1] - st.x[1])**2))
                t1 = perf_counter()
                tdata, t0 = self._call_core_multi(
                    dt, nfft, tb, sigma, smth, wc1, wc2, pmin, pmax, dk, kc, taper,
                    aux_crust, psource, station, np.array(xs, dtype=np.float64),
                    xmax=group_xmax[g])
                dtc = perf_counter() - t1
                c['core'] += dtc
                out = []
                for ix, k in enumerate(ks):
                    if _gf_f32:
                        tdata_c = np.ascontiguousarray(tdata[ix, :, :smth * nfft].T, dtype=np.float32)
                    else:
                        tdata_c = np.ascontiguousarray(tdata[ix].T, dtype=np.float64)
                    t1 = perf_counter()
                    comp = np.frombuffer(zlib.compress(tdata_c.tobytes(), 4), dtype=np.uint8)
                    c['zip'] += perf_counter() - t1
                    out.append((k, tdata_c.shape[0], float(t0[ix]), comp))
                return out, dtc

            # Longest-processing-time-first order (results unchanged:
            # each slot is still written at its own index). With
            # SM_GF_COSTFILE = a .slotcost.npy of the same length, slots are
            # handed out by measured cost, descending. Otherwise a geometric
            # proxy: smallest source-receiver vertical separation first (the
            # wavenumber integral needs more terms as hs -> 0, kmax ~ kc/hs),
            # then largest horizontal distance.
            order = np.arange(npairs, dtype=np.int64)
            if rank == 0:
                _cf = os.environ.get("SM_GF_COSTFILE", "")
                _cost = np.load(_cf) if _cf and os.path.exists(_cf) else None
                if _cost is not None and _cost.shape == (npairs,):
                    order = np.argsort(-_cost, kind="stable").astype(np.int64)
                    _src = "measured costs " + _cf
                else:
                    _dv = np.asarray(hfile["/dv_of_pairs"][:], dtype=float)
                    _dh = np.asarray(hfile["/dh_of_pairs"][:], dtype=float)
                    order = np.lexsort((-_dh, _dv)).astype(np.int64)
                    _src = "geometric proxy (dv asc, dh desc)"
                print(f"  GF slot order: {_src}")
            # Task order over groups: largest groups first, then by the slot order.
            _pos = np.empty(npairs, dtype=np.int64); _pos[order] = np.arange(npairs)
            gorder = np.array(sorted(range(ngroups),
                                     key=lambda g: (-len(groups[g]), int(_pos[groups[g]].min()))),
                              dtype=np.int64)
            if rank == 0 and _batch:
                print(f"  GF batching: {npairs} slots in {ngroups} core calls "
                      f"(max {_gmax} distances per call)")

            if rank == 0:
                costs = np.zeros(npairs, dtype=np.float64)
                lock = threading.Lock()
                state = {'pos': 0}

                def _take():
                    with lock:
                        if state['pos'] < ngroups:
                            g = int(gorder[state['pos']])
                            state['pos'] += 1
                            return g
                    return -1

                outstanding = np.zeros(nprocs, dtype=np.int64)
                for _ in range(2):
                    for w in range(1, nprocs):
                        k = _take()
                        if k >= 0:
                            comm.Send(np.array([k], dtype=np.int64), dest=w, tag=TAG_TASK)
                            outstanding[w] += 1
                for w in range(1, nprocs):
                    if outstanding[w] == 0:
                        comm.Send(STOP, dest=w, tag=TAG_TASK)

                t0_ds = hfile_gf['/t0']
                t0_ds.resize(npairs, axis=0)
                gf_holder = [None]

                def _store(k, nt_real, t0v, comp):
                    t_w0 = perf_counter()
                    if gf_holder[0] is None:
                        gf_holder[0] = hfile_gf.create_dataset(
                            '/tdata', shape=(npairs, nt_real, 9),
                            maxshape=(None, nt_real, 9), chunks=(1, nt_real, 9),
                            dtype=np.float32 if _gf_f32 else np.float64,
                            compression='gzip', compression_opts=4)
                        if _gf_f32:
                            gf_holder[0].attrs['nt_full'] = 2 * nfft
                    gf_holder[0].id.write_direct_chunk((k, 0, 0), comp.tobytes())
                    t0_ds[k] = t0v
                    c['write'] += perf_counter() - t_w0

                local_q = queue.Queue()
                err = []

                def _receiver():
                    try:
                        received = 0
                        status = MPI.Status()
                        hdr = np.empty(5, dtype=np.int64)      # slot, nt, nbytes, core_us, last
                        while received < npairs:
                            try:
                                k, nt_real, t0v, comp = local_q.get_nowait()
                                _store(k, nt_real, t0v, comp)
                                received += 1
                                continue
                            except queue.Empty:
                                pass
                            if not comm.Iprobe(source=MPI.ANY_SOURCE, tag=TAG_HDR, status=status):
                                _time.sleep(0.0002)
                                continue
                            src = status.Get_source()
                            t1 = perf_counter()
                            comm.Recv(hdr, source=src, tag=TAG_HDR)
                            t0_arr = np.empty(1, dtype=np.double)
                            comm.Recv(t0_arr, source=src, tag=TAG_T0)
                            buf = np.empty(int(hdr[2]), dtype=np.uint8)
                            comm.Recv(buf, source=src, tag=TAG_DATA)
                            c['recv'] += perf_counter() - t1
                            if hdr[4]:                         # last slot of its group
                                outstanding[src] -= 1
                                k_next = _take()
                                if k_next >= 0:
                                    comm.Send(np.array([k_next], dtype=np.int64), dest=src, tag=TAG_TASK)
                                    outstanding[src] += 1
                                elif outstanding[src] == 0:
                                    comm.Send(STOP, dest=src, tag=TAG_TASK)
                            k = int(hdr[0])
                            costs[k] = hdr[3] * 1e-6
                            _store(k, int(hdr[1]), t0_arr[0], buf)
                            received += 1
                            if showProgress and (received % 100 == 0 or received == npairs):
                                elapsed = perf_counter() - tstart
                                print(f"{received} of {npairs} done  "
                                      f"ETA={_eta_str(elapsed, received, npairs)}")
                    except Exception as exc:          # surfaced in the main thread
                        err.append(exc)

                th = threading.Thread(target=_receiver, daemon=True)
                th.start()
                try:
                    if os.environ.get("SM_GF_RANK0_COMPUTE", "1") == "1":
                        while th.is_alive():
                            g = _take()
                            if g < 0:
                                break
                            out, dtc = _compute_group(g)
                            for k, nt_real, t0v, comp in out:
                                costs[k] = dtc / len(out)
                                local_q.put((k, nt_real, t0v, comp))
                    th.join()
                    if err:
                        raise err[0]
                except Exception:
                    # A failure on rank 0 would otherwise leave
                    # every worker blocked in Recv(task) until the job timeout.
                    traceback.print_exc()
                    comm.Abort(1)
                np.save(gf_file + '.slotcost.npy', costs)
            else:
                task = np.empty(1, dtype=np.int64)
                comm.Recv(task, source=0, tag=TAG_TASK)
                while task[0] >= 0:
                    out, dtc = _compute_group(int(task[0]))
                    t1 = perf_counter()
                    for i_o, (k, nt_real, t0v, comp) in enumerate(out):
                        hdr = np.array([k, nt_real, comp.size, int(round(dtc / len(out) * 1e6)),
                                        int(i_o == len(out) - 1)], dtype=np.int64)
                        comm.Send(hdr, dest=0, tag=TAG_HDR)
                        comm.Send(np.array([t0v], dtype=np.double), dest=0, tag=TAG_T0)
                        comm.Send(comp, dest=0, tag=TAG_DATA)
                    c['send'] += perf_counter() - t1
                    comm.Recv(task, source=0, tag=TAG_TASK)

        # SM_GF_XMAX=common in the static route too: the largest distance of each
        # (z_src, z_rec) sets its wavenumber step.
        _xkey_s = {}
        if not _dyn and os.environ.get("SM_GF_XMAX", "call") == "common":
            for i_station, i_psource in pairs_to_compute:
                st_ = self._receivers.get_station_by_id(int(i_station))
                ps_ = self._source.get_source_by_id(int(i_psource))
                key_ = (float(ps_.x[2]), float(st_.x[2]))
                x_ = float(np.sqrt((ps_.x[0] - st_.x[0])**2 + (ps_.x[1] - st_.x[1])**2))
                _xkey_s[key_] = max(_xkey_s.get(key_, 0.0), x_)
        # One process with SM_GF_XMAX=common: every slot of a (z_src, z_rec) in
        # batched calls (one k grid per pair of depths, so a call with many
        # distances returns exactly what a call per slot returns), written at its
        # own index; the per-slot loop below is then skipped.
        _batched_static = (not _dyn) and nprocs == 1 and bool(_xkey_s) \
            and os.environ.get("SM_GF_BATCH", "1") != "0"
        if _batched_static:
            _bykey_s = {}
            for ip, (i_station, i_psource) in enumerate(pairs_to_compute):
                st_ = self._receivers.get_station_by_id(int(i_station))
                ps_ = self._source.get_source_by_id(int(i_psource))
                _bykey_s.setdefault((float(ps_.x[2]), float(st_.x[2])), []).append(ip)
            _gmax_s = max(1, min(int(os.environ.get("SM_GF_BATCH_MAX", "64")),
                                 int(float(os.environ.get("SM_GF_BATCH_MB", "512")) * 2**20
                                     // (9 * 2 * nfft * 12))))
            t0_ds = hfile_gf['/t0']
            t0_ds.resize(npairs, axis=0)
            gf_ds = None
            ndone = 0
            for key_ in sorted(_bykey_s):
                ips = _bykey_s[key_]
                i_st0, i_ps0 = pairs_to_compute[ips[0]]
                station = self._receivers.get_station_by_id(int(i_st0))
                psource = self._source.get_source_by_id(int(i_ps0))
                aux_crust = copy.deepcopy(self._crust)
                aux_crust.split_at_depth(key_[0])
                aux_crust.split_at_depth(key_[1])
                for i0 in range(0, len(ips), _gmax_s):
                    blk = ips[i0:i0 + _gmax_s]
                    xs = []
                    for ip in blk:
                        a_st, a_ps = pairs_to_compute[ip]
                        st_ = self._receivers.get_station_by_id(int(a_st))
                        ps_ = self._source.get_source_by_id(int(a_ps))
                        xs.append(np.sqrt((ps_.x[0] - st_.x[0])**2 + (ps_.x[1] - st_.x[1])**2))
                    t1 = perf_counter()
                    tdata, t0v = self._call_core_multi(
                        dt, nfft, tb, sigma, smth, wc1, wc2, pmin, pmax, dk, kc, taper,
                        aux_crust, psource, station, np.array(xs, dtype=np.float64),
                        xmax=_xkey_s[key_])
                    c['core'] += perf_counter() - t1
                    t_w0 = perf_counter()
                    for ix, ip in enumerate(blk):
                        tdata_c = np.ascontiguousarray(tdata[ix].T, dtype=np.float64)
                        if gf_ds is None:
                            gf_ds = hfile_gf.create_dataset(
                                '/tdata', shape=(npairs, tdata_c.shape[0], 9),
                                maxshape=(None, tdata_c.shape[0], 9), chunks=(1, tdata_c.shape[0], 9),
                                dtype=np.float64, compression='gzip', compression_opts=4)
                        gf_ds[ip] = tdata_c
                        t0_ds[ip] = float(t0v[ix])
                    c['write'] += perf_counter() - t_w0
                    ndone += len(blk)
                    if showProgress:
                        print(f"{ndone} of {npairs} done (batched, {len(blk)} per call)  "
                              f"ETA={_eta_str(perf_counter() - tstart, ndone, npairs)}")
        for i_station, i_psource in (pairs_to_compute if not (_dyn or _batched_static) else []):
            station  = self._receivers.get_station_by_id(int(i_station))
            psource  = self._source.get_source_by_id(int(i_psource))
            z_src = psource.x[2]; z_rec = station.x[2]
            # _key = (round(z_src, 8), round(z_rec, 8))
            # if _key not in _crust_cache_gf:
            #     _c = copy.deepcopy(self._crust)
            #     _c.split_at_depth(z_src)
            #     _c.split_at_depth(z_rec)
            #     _crust_cache_gf[_key] = _c
            # aux_crust = _crust_cache_gf[_key]
            aux_crust = copy.deepcopy(self._crust)
            aux_crust.split_at_depth(z_src)
            aux_crust.split_at_depth(z_rec)

            if ipair == next_pair:
                if nprocs == 1 or (rank > 0 and nprocs > 1):
                    if verbose:
                        print("calling core START")
                    t1 = perf_counter()
                    tdata, z, e, n, t0 = self._call_core(
                        dt, nfft, tb, nx, sigma, smth,
                        wc1, wc2, pmin, pmax, dk, kc,
                        taper, aux_crust, psource, station, verbose,
                        xmax=_xkey_s.get((float(z_src), float(z_rec)), 0.0))
                    c['core'] += perf_counter() - t1
                    if verbose:
                        print("calling core END")

                    nt     = len(z)
                    t0_arr = np.array([t0], dtype=np.double)
                    # Convert tdata from Fortran layout (1,9,nt) to C-order (nt,9).
                    # tdata[0] is (9,nt) in C; .T gives (nt,9) contiguous float32.
                    # Direct transpose avoids a Python loop over 9 components (15x faster).
                    # tdata_c = tdata[0].T   # shape (nt, 9), dtype float32 from Fortran
                    tdata_c = np.ascontiguousarray(tdata[0].T, dtype=np.float64)
                    if rank > 0:
                        t1 = perf_counter()
                        # Send only nt, t0, tdata (3 tags).
                        # z, e, n are NOT sent -- Stage 2 re-derives them
                        # from tdata via core.subgreen2, so transmitting them
                        # here wastes ~33% MPI bandwidth with no benefit.
                        comm.Send(np.array([nt], dtype=np.int32),
                                  dest=0, tag=3 * ipair)
                        comm.Send(t0_arr,  dest=0, tag=3 * ipair + 1)
                        comm.Send(tdata_c, dest=0, tag=3 * ipair + 2)
                        c['send'] += perf_counter() - t1
                        next_pair += skip_pairs

                if rank == 0:
                    if nprocs > 1:
                        remote  = ipair % (nprocs - 1) + 1
                        t1      = perf_counter()
                        ant     = np.empty(1, dtype=np.int32)
                        t0_arr  = np.empty(1, dtype=np.double)
                        printMPI(f"P0 Recv from remote {remote}")
                        # Receive only nt, t0, tdata (3 tags -- z/e/n removed)
                        comm.Recv(ant,    source=remote, tag=3 * ipair)
                        comm.Recv(t0_arr, source=remote, tag=3 * ipair + 1)
                        nt = ant[0]
                        tdata_c = np.empty((nt, 9), dtype=np.float64)
                        comm.Recv(tdata_c, source=remote, tag=3 * ipair + 2)
                        c['recv'] += perf_counter() - t1

                    # Write slot k to HDF5.
                    # Only tdata and t0 are stored; z/e/n are NOT stored --
                    # they are re-derived by core.subgreen2 in Stage 2.
                    #
                    # /tdata is created lazily on the first slot so that the
                    # chunk dimension matches the REAL nt (not nfft), which
                    # can differ when smth > 1.
                    t_w0 = perf_counter()   # time the serial HDF5 write
                    nt_real = tdata_c.shape[0]   # actual samples from subgreen
                    if '/tdata' not in hfile_gf:
                        # First slot: create the dataset with real nt.
                        # chunks=(1, nt_real, 9): one chunk per slot -> O(1) read.
                        # float32: 50% smaller than float64, FK precision sufficient.
                        # gzip=4: ~3x compression on smooth time-series.
                        hfile_gf.create_dataset(
                            '/tdata',
                            shape=(0, nt_real, 9),
                            maxshape=(None, nt_real, 9),
                            chunks=(1, nt_real, 9),
                            dtype=np.float64,
                            compression='gzip',
                            compression_opts=4)
                    gf_ds = hfile_gf['/tdata']
                    t0_ds = hfile_gf['/t0']
                    gf_ds.resize(ipair + 1, axis=0)
                    t0_ds.resize(ipair + 1, axis=0)
                    # # Cast to float32 on write: halves disk usage vs float64.
                    # gf_ds[ipair] = tdata_c.astype(np.float32)

                    # Keep tdata in float64 to match JAA numerical behaviour.
                    gf_ds[ipair] = tdata_c

                    t0_ds[ipair] = t0_arr[0]
                    c['write'] += perf_counter() - t_w0
                    next_pair += 1

                    if showProgress:
                        elapsed = perf_counter() - tstart
                        print(f"{ipair} of {npairs} done  "
                              f"ETA={_eta_str(elapsed, ipair + 1, npairs)}")
            ipair += 1

        fid.close()
        hfile.close()
        if rank == 0:
            hfile_gf.close()
        perf_time_total = perf_counter() - perf_time_begin

        if rank == 0:
            print(f"\n\nShakerMaker Generate GF database done. "
                  f"Total time: {perf_time_total:.2f} s")
            print("-" * 50)

        _print_perf_stats(c, perf_time_total, 'stage1')

        if use_mpi and nprocs > 1:
            comm.Barrier()

    # =========================================================================
    # Stage 2  --  run_fast
    # =========================================================================

    def run_fast(self,
               h5_database_name,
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
               writer_mode='progressive',
               verbose=False,
               debugMPI=False,
               tmin=0.,
               tmax=100,
               showProgress=True):
        """Stage 2 of the OP pipeline.

        For each (station, source) pair retrieves the precomputed tdata via
        the O(1) pair_to_slot index, calls _call_core_fast (skipping the FK
        integration), convolves with the source time function, and accumulates
        the station response.

        MPI: unified single-pass loop — each station is computed, sent/received,
        written, and cleared immediately. RAM usage is O(1) per rank regardless
        of the number of stations.

        All ranks iterate over every station in canonical order [0..nstations).
        Owner of station i: owner = i % nprocs. Rank 0 always knows which rank
        to receive from at each step — no deadlock possible.

        Requires ``/pair_to_slot`` in the HDF5 file. Use
        :meth:`build_pair_to_slot_from_legacy_h5` to add it to legacy
        JAA / PXP databases without recomputing any Green's Functions.

        :param h5_database_name: HDF5 file path (full path, including .h5).
        :type h5_database_name: str
        :param writer: Use this writer class to store outputs
        :type writer: StationListWriter
        :param writer_mode: 'progressive' writes each station immediately to disk
            (O(1) RAM). 'legacy' accumulates all stations in memory before writing.
        :type writer_mode: str
        :param tmin: Start of output time window (s).
        :type tmin: double
        :param tmax: End of output time window (s).
        :type tmax: double
        (remaining parameters identical to :meth:`run`)
        """
        # Windows change: relaunch in a 64 MB stack thread so the
        # Fortran FK core has enough stack for large nfft values.
        if sys.platform == 'win32' and not getattr(threading.current_thread(), '_sm_large_stack', False):
            return _win_run(self.run_fast,
                h5_database_name=h5_database_name,
                dt=dt, nfft=nfft, tb=tb, smth=smth, sigma=sigma,
                taper=taper, wc1=wc1, wc2=wc2, pmin=pmin, pmax=pmax,
                dk=dk, nx=nx, kc=kc, writer=writer, writer_mode=writer_mode,
                verbose=verbose, debugMPI=debugMPI,
                tmin=tmin, tmax=tmax, showProgress=showProgress)
        title = (f"ShakerMaker Run (Stage 2 - OP) begin. "
                 f"{dt=} {nfft=} {dk=} {tb=} {tmin=} {tmax=}")

        # MPI robustness: this whole block (file opens, metadata reads, the
        # sanity asserts) runs identically on every rank against the same 2
        # HDF5 files. If any single rank raises here (e.g. a transient I/O
        # error opening a shared file under concurrent access from ~100+
        # ranks) it used to die silently -- with no comm.Abort() -- while
        # every other rank eventually blocked forever on the comm.Reduce()
        # calls inside _print_perf_stats() (the Stage 2 MPI hang).
        try:
            if rank == 0:
                print(f"\n\n{title}")
                print("-" * len(title))
                print(f"  MPI processes  : {nprocs}")
                print(f"  OpenMP threads : {os.environ.get('OMP_NUM_THREADS','not set')}")
                print(f"  Loading database: {h5_database_name}")
                print(f"  writer_mode     : {writer_mode}")
                map_file = h5_database_name.replace('.h5', '') + '_map.h5'
                gf_file  = h5_database_name.replace('.h5', '') + '_gf.h5'
                # 'r', not 'r+': run_fast never writes to the map file.
                hfile    = _wait_and_open_h5(map_file, 'r')
                hfile_gf = _wait_and_open_h5(gf_file,  'r')
                print(f"  Map file : {map_file}")
                print(f"  GF  file : {gf_file}")
            else:
                map_file = h5_database_name.replace('.h5', '') + '_map.h5'
                gf_file  = h5_database_name.replace('.h5', '') + '_gf.h5'
                hfile    = _wait_and_open_h5(map_file, 'r')
                hfile_gf = _wait_and_open_h5(gf_file,  'r')

            # Layout of /tdata: original (float64, 2*nfft) or compact (float32, nt_full attribute)
            _nt_full = hfile_gf['/tdata'].attrs.get('nt_full', None)
            _nt_full = None if _nt_full is None else int(_nt_full)

            # O(1) lookup array — loaded once, shared across all stations
            pair_to_slot = hfile["/pair_to_slot"][:]
            nsources_db  = int(hfile["/nsources"][()])
            nstations_db = int(hfile["/nstations"][()])
            # receiver depth of each slot's representative pair (its tdata's depth)
            zrec_slot    = hfile["/zrec_of_pairs"][:]

            if rank == 0:
                print(f"  pair_to_slot: O(1) lookup "
                      f"({nstations_db} stations x {nsources_db} sources)")

            # Validate that current model matches the database
            assert nsources_db == self._source.nsources, (
                f"[Stage 2] nsources mismatch: "
                f"HDF5={nsources_db}, model={self._source.nsources}")
            assert nstations_db == self._receivers.nstations, (
                f"[Stage 2] nstations mismatch: "
                f"HDF5={nstations_db}, model={self._receivers.nstations}")
        except Exception:
            traceback.print_exc()
            if use_mpi and nprocs > 1:
                comm.Abort()
        _dbg("passed pre-loop open/read/assert block")

        # Only rank 0 owns the writer
        if rank > 0:
            writer = None
        if writer and rank == 0:
            assert isinstance(writer, StationListWriter), \
                "'writer' must be an instance of the shakermaker.StationListWriter class or None"
            writer.initialize(self._receivers, 2 * nfft,
                              tmin=tmin, tmax=tmax, dt=dt,
                              writer_mode=writer_mode)
            writer.write_metadata(self._receivers.metadata)

        if debugMPI:
            fid = open(f"rank_{rank}_stage2.debuginfo", "w")
            def printMPI(*args):
                fid.write(" ".join(str(a) for a in args) + "\n")
        else:
            fid = open(os.devnull, "w")
            printMPI = lambda *args: None

        self._logger.info(
            'ShakerMaker.run_fast - starting\n'
            '\tNumber of sources: {}\n\tNumber of receivers: {}\n'
            '\tTotal src-rcv pairs: {}\n\tdt: {}\n\tnfft: {}'
            .format(self._source.nsources, self._receivers.nstations,
                    self._source.nsources * self._receivers.nstations, dt, nfft))

        nsources  = self._source.nsources
        nstations = self._receivers.nstations
        perf_time_begin = perf_counter()
        c         = _perf_counters()
        tstart    = perf_counter()

        # Start every run from zero: in legacy mode the stations keep the
        # previous run's response, which add_to_response would add to.
        for sta in self._receivers:
            sta.clear_response()
        _stf_cache = _STFCache()
        _s2conv = os.environ.get("SM_S2_CONV", "legacy")

        for psource in self._source:
            psource.stf.dt = dt

        # ------------------------------------------------------------------
        # Unified single-pass loop — identical pattern to compute_gf.
        #
        # All ranks iterate over every station in canonical order [0..nstations).
        # Owner of station i: owner = i % nprocs
        #
        # Memory contract:
        #   progressive: clear_response() after every write → O(1) RAM per rank
        #   legacy:      clear_response() NOT called → all responses accumulate
        #                in RAM until writer.close() flushes them all at once.
        #                This is the original behaviour, kept for compatibility.
        #
        # Anti-deadlock proof:
        #   At iteration i_station, rank 0 knows owner = i_station % nprocs.
        #   If owner==0: rank 0 computes and writes directly (no MPI).
        #   If owner>0:  rank 0 blocks on Recv(source=owner).
        #                owner blocks on Send(dest=0) after computing.
        #                All other ranks are idle at this iteration.
        #   Both rank 0 and owner reach their matching Send/Recv at the same
        #   loop iteration → guaranteed rendezvous, no deadlock.
        #
        # Tags: 2*i_station and 2*i_station+1 — unique per station, no collision.
        # ------------------------------------------------------------------
        slot_matrix = pair_to_slot.reshape(nstations, nsources)
        # Cache all source objects once to avoid repeated get_source_by_id() calls
        source_list_cache = [self._source.get_source_by_id(j) for j in range(nsources)]
        # Split CrustModels cached per (z_src, z_rec). The Fortran core receives
        # float32 copies (f2py intent(in) casts the float64 arrays), so the
        # cached models are never modified. The key is the exact pair of depths:
        # split_at_depth and get_layer use a tolerance, so two depths that only
        # differ by round-off (0.01 vs 0.009999999999999998) can need different
        # split models and must not share one.
        _crust_cache_s2 = {}

        def _crust_for(z_src, z_rec):
            key = (float(z_src), float(z_rec))
            aux = _crust_cache_s2.get(key)
            if aux is None:
                aux = copy.deepcopy(self._crust)
                aux.split_at_depth(z_src)
                aux.split_at_depth(z_rec)
                _crust_cache_s2[key] = aux
            return aux

        # Receiver depth that times a reused slot. The slot's tdata starts at the
        # t0 of its representative's receiver depth, so every station that reuses
        # it is timed with that depth (and its own source and distance). Timing it
        # with the station's own depth is only right while both depths give the
        # same split model: across the 10 m tolerance of split_at_depth/get_layer
        # (0.009999999999999998 against 0.01 in a DRMBox) subtrav switches between
        # the surface-receiver and the buried-receiver first arrival, and the
        # station is shifted by their difference (0.05-0.9 s for sources 7-41 km away).
        # SM_S2_T0=own keeps the previous timing (station's own depth).
        _s2t0_own = os.environ.get("SM_S2_T0", "slot") == "own"

        def _z_t0(k, z_rec):
            return z_rec if _s2t0_own else float(zrec_slot[k])

        # Stage 2 never reads /t0: it recomputes t0 with the core loaded now. A
        # database made with another core (subtrav changed) or another depth
        # tolerance would shift every pair by the difference, silently. Recompute
        # the t0 of every slot's representative (its depths from the map) and
        # compare with /t0. SM_S2_T0_CHECK=0 skips it, =strict stops on a mismatch.
        _t0chk = os.environ.get("SM_S2_T0_CHECK", "1")
        if _t0chk != "0":
            nbad = 0
            if rank == 0 and "t0" in hfile_gf:
                nbad = self._check_slot_t0(hfile, hfile_gf, _crust_for, dt, tb)
            if use_mpi and nprocs > 1:
                nbad = comm.bcast(nbad, root=0)
            if nbad and _t0chk == "strict":
                raise RuntimeError(
                    f"[Stage 2] {nbad} slots start at another t0 than in Stage 1: "
                    "the database was made with another core or depth tolerance")
        _dbg(f"entering main station loop (nstations={nstations})")

        # Split every station's sources over ALL ranks (the per-station loop
        # below gives a whole station to one rank, so with 3 stations only 3
        # ranks work). Each rank accumulates its share on the station's output
        # grid exactly as Station.add_to_response does (integer sample shift),
        # the partial responses are summed with MPI Reduce on rank 0, and rank 0
        # hands the total to the station and the writer as before.
        # This only pays off when there are fewer stations than ranks: with
        # many stations (e.g. a DRM box) the per-station loop already keeps
        # every rank busy, and splitting would add one Reduce per station.
        # By default the split is used only when nstations < nprocs;
        # SM_S2_SPLIT=1 forces it and SM_S2_SPLIT=0 disables it.
        _s2env = os.environ.get("SM_S2_SPLIT", "")
        if _s2env in ("0", "1"):
            _s2split = _s2env == "1"
        else:
            _s2split = use_mpi and nprocs > 1 and nstations < nprocs
        # SM_S2_GROUP=1: convolve once per (source, slot, pair time step) and apply
        # the result to every station of the chunk that shares it (_stage2_grouped).
        if os.environ.get("SM_S2_GROUP", "0") == "1":
            self._stage2_grouped(hfile_gf['/tdata'], _nt_full, slot_matrix, source_list_cache,
                                 _crust_for, _stf_cache, dt, nfft, tb, tmin, tmax,
                                 writer, writer_mode, c, perf_time_begin, showProgress,
                                 z_t0=_z_t0)
            _s2split = None
        if _s2split:
            for i_station in range(nstations):
                station = self._receivers.get_station_by_id(i_station)
                z_rec = station.x[2]
                slot_to_sources = {}
                for i_psource, k in enumerate(slot_matrix[i_station]):
                    slot_to_sources.setdefault(int(k), []).append(
                        (i_psource, source_list_cache[i_psource]))
                keys = list(slot_to_sources.keys())
                try:
                    # Output grid from source 0, the first source the per-station
                    # loop adds (its t_arr fixes the station's dt and grid).
                    ps0 = source_list_cache[0]
                    k0 = int(slot_matrix[i_station][0])
                    tdata0 = _read_tdata(hfile_gf['/tdata'], k0, _nt_full)
                    z0, e0, n0, t00 = self._call_core_fast(
                        tdata0, dt, nfft, tb, nx, sigma, smth, wc1, wc2, pmin, pmax,
                        dk, kc, taper, _crust_for(ps0.x[2], _z_t0(k0, z_rec)), ps0,
                        _AtDepth(station, _z_t0(k0, z_rec)), verbose)
                    t_arr0 = np.arange(0, len(z0) * dt, dt) + ps0.tt + t00
                    t_out = np.arange(tmin, tmax, t_arr0[1] - t_arr0[0])
                    nout = len(t_out)
                    buf = np.zeros((3, nout))
                    for k in keys[rank::nprocs]:
                        t1 = perf_counter()
                        tdata = _read_tdata(hfile_gf['/tdata'], k, _nt_full)
                        c['read'] += perf_counter() - t1
                        for i_psource, psource in slot_to_sources[k]:
                            t1 = perf_counter()
                            aux_crust = _crust_for(psource.x[2], _z_t0(k, z_rec))
                            c['split'] += perf_counter() - t1
                            t1 = perf_counter()
                            z, e, n, t0 = self._call_core_fast(
                                tdata, dt, nfft, tb, nx, sigma, smth,
                                wc1, wc2, pmin, pmax, dk, kc,
                                taper, aux_crust, psource, _AtDepth(station, _z_t0(k, z_rec)),
                                verbose)
                            c['core'] += perf_counter() - t1
                            t_arr = np.arange(0, len(z) * dt, dt) + psource.tt + t0
                            dti = t_arr[1] - t_arr[0]
                            # if t_arr[0] >= 0:
                            #     nb, ns_ = int(t_arr[0] / dti), 0
                            # else:
                            #     nb, ns_ = 0, int(-t_arr[0] / dti)
                            # nw = min(len(z) - ns_, nout - nb)
                            # Real offset of the trace on buf (index 0 = t tmin), fraction
                            # of a sample included; +2 samples for the 4 taps.
                            mu = (t_arr[0] - tmin) / dti
                            nkeep = min(len(z), int(np.floor(nout - mu)) + 2)
                            if nkeep <= 0:
                                continue
                            t1 = perf_counter()
                            if _s2conv == "fast":
                                z_stf, e_stf, n_stf = _conv3(_stf_cache, psource.stf, z, e, n,
                                                             dti, nkeep)
                            else:
                                z_stf = psource.stf.convolve(z, t_arr)
                                e_stf = psource.stf.convolve(e, t_arr)
                                n_stf = psource.stf.convolve(n, t_arr)
                            c['conv'] += perf_counter() - t1
                            t1 = perf_counter()
                            # buf[0, nb:nb + nw] += z_stf[ns_:ns_ + nw]
                            # buf[1, nb:nb + nw] += e_stf[ns_:ns_ + nw]
                            # buf[2, nb:nb + nw] += n_stf[ns_:ns_ + nw]
                            add_shifted(buf[0], z_stf[:nkeep], mu)
                            add_shifted(buf[1], e_stf[:nkeep], mu)
                            add_shifted(buf[2], n_stf[:nkeep], mu)
                            c['add'] += perf_counter() - t1
                    tot = np.zeros_like(buf) if rank == 0 else None
                    t1 = perf_counter()
                    if use_mpi and nprocs > 1:
                        comm.Reduce(buf, tot, op=MPI.SUM, root=0)
                    else:
                        tot = buf
                    c['send'] += perf_counter() - t1
                    if rank == 0:
                        t1 = perf_counter()
                        # station.add_to_response(tot[0], tot[1], tot[2], t_out, tmin, tmax)
                        # buf index 0 is t = tmin: t_out itself
                        station.add_to_response(tot[0], tot[1], tot[2], t_out, tmin, tmax)
                        if writer:
                            _timed_write(writer, station, i_station, c, perf_time_begin)
                        if writer_mode == 'progressive' and writer:
                            station.clear_response()
                        c['recv'] += perf_counter() - t1
                        if showProgress:
                            print(f"  [rank=0] written sta {i_station + 1}/{nstations} "
                                  f"(sources split over {nprocs} ranks)", flush=True)
                except Exception:
                    traceback.print_exc()
                    if use_mpi and nprocs > 1:
                        comm.Abort()

        # Green-function slots kept in RAM per rank (H8): stations that reuse a
        # slot read it from HDF5 once. Budget = 30 % of the available RAM split
        # over the ranks; slots beyond it are read every time, as before.
        _tdata_cache = {}
        _tdata_used = [0]
        try:
            import psutil
            _avail = psutil.virtual_memory().available
        except ImportError:
            _avail = 2 * 1024**3
        _tdata_budget = int(0.30 * _avail / max(nprocs, 1))

        def _tdata(k):
            a = _tdata_cache.get(k)
            if a is None:
                a = _read_tdata(hfile_gf['/tdata'], k, _nt_full)
                if _tdata_used[0] + a.nbytes <= _tdata_budget:
                    _tdata_cache[k] = a
                    _tdata_used[0] += a.nbytes
            return a

        def _compute_station(i_station):
            """Owner-side work of one station: every source through its slot, FK core,
            STF convolution and add_to_response. Returns the station (response filled)."""
            station    = self._receivers.get_station_by_id(i_station)
            tstart_sta = perf_counter()

            # slot_to_sources = {}
            # for i_psource, psource in enumerate(self._source):
            #     k = int(pair_to_slot[i_station * nsources + i_psource])
            #     if k not in slot_to_sources:
            #         slot_to_sources[k] = []
            #     slot_to_sources[k].append((i_psource, psource))

            slot_to_sources = {}
            for i_psource, k in enumerate(slot_matrix[i_station]):
                k = int(k)
                if k not in slot_to_sources:
                    slot_to_sources[k] = []
                slot_to_sources[k].append((i_psource, source_list_cache[i_psource]))

            # Pre-build crustal models for each unique (z_src, z_rec) pair
            # that this station needs. deepcopy+split is the dominant Python
            # overhead in Stage 2 (79% of non-Fortran time). The number of
            # unique depth combinations is O(n_unique_z_src) -- typically
            # O(100) for a fault plane -- not O(nsources).
            z_rec = station.x[2]
            # _crust_cache = {}

            for k, source_list in slot_to_sources.items():
                # O(1) lookup: one HDF5 chunk read per unique slot.
                # tdata is stored as float32 and passed directly to
                # _call_core_fast. The Fortran subgreen2 routine declares
                # tdata as 'real' (float32), so f2py accepts float32 without
                # # any cast. Keeping float32 avoids a full-array copy.
                # tdata = hfile_gf['/tdata'][k]   # float32, shape (nt, 9)

                # tdata: float64 (original layout) or float32 (compact layout), shape (nt, 9)
                try:
                    t1 = perf_counter()
                    tdata = _tdata(k)
                    c['read'] += perf_counter() - t1
                except Exception:
                    traceback.print_exc()
                    if use_mpi and nprocs > 1:
                        comm.Abort()

                for i_psource, psource in source_list:
                    # MPI robustness: a single try/except around the whole
                    # per-source unit of work (crust split, FK core call,
                    # STF convolution, response accumulation) -- not just
                    # add_to_response() -- so an exception anywhere in here
                    # aborts the whole run instead of silently killing this
                    # rank and hanging every other rank in _print_perf_stats.
                    try:
                        # All sources sharing the same depth pair reuse the
                        # same pre-split CrustModel.
                        z_src = psource.x[2]
                        z_t0 = _z_t0(k, z_rec)
                        aux_crust = _crust_for(z_src, z_t0)

                        if verbose:
                            print(f"  rank={rank} sta={i_station} "
                                  f"src={i_psource} slot={k}")

                        t1 = perf_counter()
                        z, e, n, t0 = self._call_core_fast(
                            tdata, dt, nfft, tb, nx, sigma, smth,
                            wc1, wc2, pmin, pmax, dk, kc,
                            taper, aux_crust, psource, _AtDepth(station, z_t0), verbose)
                        c['core'] += perf_counter() - t1

                        t1    = perf_counter()
                        t_arr = np.arange(0, len(z) * dt, dt) + psource.tt + t0
                        if _s2conv == "fast":
                            # keep what add_to_response can write (+2 samples of margin).
                            # mu is the real placement offset add_to_response/add_shifted
                            # use (t_arr[0] - tmin, in samples) -- not t_arr[0] alone, which
                            # undercounted keep by tmin/dti whenever tmin > 0.
                            dti = t_arr[1] - t_arr[0]
                            nbuf = (len(station._t) if station._initialized
                                    else len(np.arange(tmin, tmax, dti)))
                            mu = (t_arr[0] - tmin) / dti
                            keep = min(len(z), max(int(np.floor(nbuf - mu)) + 2, 0))
                            z_stf, e_stf, n_stf = _conv3(_stf_cache, psource.stf, z, e, n,
                                                         dti, keep)
                        else:
                            z_stf = psource.stf.convolve(z, t_arr)
                            e_stf = psource.stf.convolve(e, t_arr)
                            n_stf = psource.stf.convolve(n, t_arr)
                        c['conv'] += perf_counter() - t1

                        t1 = perf_counter()
                        station.add_to_response(z_stf, e_stf, n_stf,
                                                t_arr, tmin, tmax)
                        c['add'] += perf_counter() - t1
                    except Exception:
                        traceback.print_exc()
                        if use_mpi and nprocs > 1:
                            comm.Abort()

                    if showProgress and i_psource % 1000 == 0:
                        elapsed = perf_counter() - tstart_sta
                        print(f"  rank={rank} sta={i_station} "
                              f"src={i_psource}/{nsources} "
                              f"({i_psource/nsources*100:.1f}%)  "
                              f"ETA={_eta_str(elapsed, i_psource+1, nsources)}")

            # All sources done for this station
            if showProgress:
                elapsed_sta = perf_counter() - tstart_sta
                nsta_left   = (nstations - i_station - 1) // nprocs
                print(f"  rank={rank} sta {i_station+1}/{nstations} "
                      f"({(i_station+1)/nstations*100:.1f}%)  "
                      f"sta_time={elapsed_sta:.1f}s  "
                      f"ETA_total={_eta_str(elapsed_sta*nsta_left,1,2)}")
            return station

        # ------------------------------------------------------------------
        # Batched path (>= 4 ranks): rank 0 only receives and writes; ranks
        # 1..P-1 compute blocks of contiguous stations and send one message
        # per block (isend, up to 4 blocks in flight), so workers run ahead of
        # the writer instead of waiting for it station by station. Rank 0
        # takes the blocks in arrival order (the tag is the block id), so a
        # slow rank does not hold back the writer. The block size comes from
        # the record length (about 4 MB per message, at least 4 blocks per
        # worker), so it needs no setting. SM_S2_BATCH=0 keeps the original
        # per-station lockstep loop.
        # ------------------------------------------------------------------
        # Needs >= 4 ranks (with 3, a dedicated writer costs a third of the compute)
        # and >= 8 stations per rank (few stations with many sources stay on the
        # per-station loop, which keeps every rank computing).
        _s2batch = (use_mpi and nprocs >= 4 and nstations >= 8 * nprocs
                    and _s2split is False
                    and os.environ.get("SM_S2_BATCH", "1") != "0")
        if _s2batch:
            nworkers = nprocs - 1
            nt_out = int(np.ceil((tmax - tmin) / dt)) + 2
            bsz = int(max(1, min(4 * 1024**2 // (32 * nt_out),
                                 -(-nstations // (4 * nworkers)))))
            # block ids are message tags: keep them under the MPI tag bound
            tag_ub = comm.Get_attr(MPI.TAG_UB) or 32767
            bsz = max(bsz, -(-nstations // tag_ub))
            nblocks = -(-nstations // bsz)
            if rank == 0:
                print(f"  Stage 2 batched: {nblocks} blocks of {bsz} stations, "
                      f"rank 0 writes, {nworkers} ranks compute", flush=True)
            try:
                if rank > 0:
                    pending = []
                    for b in range(rank - 1, nblocks, nworkers):
                        out = []
                        for i_station in range(b * bsz, min((b + 1) * bsz, nstations)):
                            st = _compute_station(i_station)
                            out.append(st.get_response())
                            st.clear_response()      # workers never own the writer
                        t1 = perf_counter()
                        pending.append(comm.isend(out, dest=0, tag=b))   # pickled now
                        while len(pending) > 4:
                            pending.pop(0).wait()
                        c['send'] += perf_counter() - t1
                    t1 = perf_counter()
                    for r in pending:
                        r.wait()
                    c['send'] += perf_counter() - t1
                else:
                    status = MPI.Status()
                    for i_block in range(nblocks):
                        t1 = perf_counter()
                        out = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG,
                                        status=status)
                        b = status.Get_tag()
                        c['recv'] += perf_counter() - t1
                        for j, (z_r, e_r, n_r, t_r) in enumerate(out):
                            i_station = b * bsz + j
                            sta = self._receivers.get_station_by_id(i_station)
                            sta.set_response(z_r, e_r, n_r, t_r)
                            if writer:
                                _timed_write(writer, sta, i_station, c, perf_time_begin)
                            if writer_mode == 'progressive' and writer:
                                sta.clear_response()
                        if showProgress:
                            print(f"  [rank=0] written block {b + 1} "
                                  f"({i_block + 1}/{nblocks})", flush=True)
            except Exception:
                traceback.print_exc()
                comm.Abort()

        for i_station in (range(nstations) if (_s2split is False and not _s2batch) else []):
            owner = i_station % nprocs

            # ----------------------------------------------------------------
            # Owner rank: compute this station (inner loop over all sources)
            # ----------------------------------------------------------------
            if rank == owner:
                station = _compute_station(i_station)

                try:
                    if use_mpi and nprocs > 1 and rank > 0:
                        # Worker: send accumulated response to rank 0
                        z_r, e_r, n_r, t_r = station.get_response()
                        t1 = perf_counter()
                        comm.Send(np.array([len(z_r)], dtype=np.int32),
                                  dest=0, tag=2 * i_station)
                        comm.Send(np.column_stack([z_r, e_r, n_r, t_r]),
                                  dest=0, tag=2 * i_station + 1)
                        c['send'] += perf_counter() - t1
                        printMPI(f"rank={rank} sent sta={i_station}")
                        # Workers always clear — they never own the writer
                        station.clear_response()

                    elif rank == 0:
                        # Rank 0 owns this station: write directly
                        if writer:
                            t1 = perf_counter()
                            _timed_write(writer, station, i_station, c, perf_time_begin)
                            c['recv'] += perf_counter() - t1
                        # progressive: release RAM only after the station has been
                        # written to disk. If no writer is set, keep data in memory.
                        if writer_mode == 'progressive' and writer:
                            station.clear_response()
                except Exception:
                    traceback.print_exc()
                    if use_mpi and nprocs > 1:
                        comm.Abort()

            # ----------------------------------------------------------------
            # Rank 0 only: receive from worker owner and write
            # (this branch is only reached when owner != 0)
            # ----------------------------------------------------------------
            elif rank == 0:
                try:
                    sta = self._receivers.get_station_by_id(i_station)
                    t1  = perf_counter()
                    ant = np.empty(1, dtype=np.int32)
                    comm.Recv(ant, source=owner, tag=2 * i_station)
                    nt   = ant[0]
                    data = np.empty((nt, 4), dtype=np.float64)
                    comm.Recv(data, source=owner, tag=2 * i_station + 1)
                    c['recv'] += perf_counter() - t1
                    printMPI(f"rank=0 recv sta={i_station} from owner={owner}")

                    # the owner's response and grid as they are (re-adding them
                    # would rebuild the grid from t[1] - t[0])
                    sta.set_response(data[:, 0], data[:, 1], data[:, 2], data[:, 3])

                    if writer:
                        _timed_write(writer, sta, i_station, c, perf_time_begin)

                    # progressive: release RAM only after the station has been
                    # written to disk. If no writer is set, keep data in memory.
                    if writer_mode == 'progressive' and writer:
                        sta.clear_response()

                    if showProgress:
                        elapsed = perf_counter() - tstart
                        print(f"  [rank=0] written sta {i_station+1}/{nstations} "
                              f"({(i_station+1)/nstations*100:.1f}%)  "
                              f"ETA={_eta_str(elapsed, i_station+1, nstations)}")
                except Exception:
                    traceback.print_exc()
                    if use_mpi and nprocs > 1:
                        comm.Abort()

            else:
                # other ranks (rank > 0, rank != owner): idle this iteration
                _dbg(f"idle at i_station={i_station} (owner={owner})")

        # ------------------------------------------------------------------
        # All stations processed — close resources
        #
        # The read-only handles are closed with a timeout (see
        # _close_with_timeout()): a stuck NFS close() on any single rank would
        # otherwise hang every rank forever in the comm.Reduce() calls inside
        # _print_perf_stats() below, and a blocked call raises nothing for a
        # try/except to catch.
        #
        # The writer is NOT closed with a timeout. Its close() does real work:
        # in 'legacy' mode it interpolates and writes every station (39-53 s
        # for ~20 000 stations), and abandoning it would leave a truncated
        # output file with only a warning, since the daemon thread dies with
        # the process. Waiting for it cannot create a hang either: the other
        # ranks are already waiting for rank 0 in the next collective.
        # ------------------------------------------------------------------
        _dbg("loop over stations finished, entering close-resources block")
        _close_with_timeout(hfile, label="map_file")
        _dbg("closed hfile")
        _close_with_timeout(hfile_gf, label="gf_file")
        _dbg("closed hfile_gf")
        _close_with_timeout(fid, label="debug fid")
        _dbg("closed fid")

        if rank == 0 and writer:
            t_wc = perf_counter()
            # close() writes the last block (and, in legacy mode, everything):
            # a failure there must abort every rank, not leave them waiting in
            # the reductions below
            try:
                writer.close()
            except Exception:
                traceback.print_exc()
                if use_mpi and nprocs > 1:
                    comm.Abort(1)
                raise
            c['wclose'] += perf_counter() - t_wc
            _dbg("closed writer")

        perf_time_total = perf_counter() - perf_time_begin

        if rank == 0:
            print(f"\n\nShakerMaker Run (Stage 2 - OP) done. "
                  f"Total time: {perf_time_total:.2f} s")
            print("-" * 50)

        _print_perf_stats(c, perf_time_total, 'stage2')

        if use_mpi and nprocs > 1:
            comm.Barrier()


    def _stage2_grouped(self, ds, nt_full, slot_matrix, srcs, crust_for, stf_cache,
                        dt, nfft, tb, tmin, tmax, writer, writer_mode, c, t_begin,
                        showProgress, z_t0=None):
        """Stage 2 by (source, slot, pair time step) groups (SM_S2_GROUP=1).

        For one source, subfocal combines the components of the slot's Green's
        function with coefficients that depend only on the source mechanism
        (strike, dip, rake) and the source-station azimuth, and the convolution
        with the source time function is linear, so both can be swapped: the 8
        components subfocal uses are convolved once per group and every station
        of the group only applies its own coefficients and its own integer
        shift. The pair time step t[1] - t[0] is part of the group key because
        the source time function is resampled with it, as stf.convolve does.
        Groups shared by fewer than 3 stations combine first and convolve the 3
        components of each station instead (cheaper, same arithmetic).

        Only the samples that add_to_response keeps are computed, and t0 comes
        from core.subtrav with the same single-precision steps as subgreen2, so
        windows, shifts and time grids are those of the per-pair path. The
        combination is done in float64, which differs from the per-pair path
        (single-precision subfocal) only by that path's round-off.

        Stations are processed in chunks of SM_S2_CHUNK stations (default: as
        many as fit in SM_S2_CHUNK_MB = 1024 MB of station buffers per rank, at
        3 x output samples x 8 bytes per station). Within a
        chunk, SM_S2_ORDER=slot (default) gives every rank a set of slots
        balanced by pair count, so each slot is read once per chunk, and
        SM_S2_ORDER=source gives every rank a block of sources; the partial
        station responses are summed on rank 0 with one Reduce, which hands
        them to the stations and the writer as the split path does.
        SM_S2_CACHE_MB caps the per-rank cache of slot arrays (default 1024).
        With Numba (SM_S2_FUSED=1, default) a compiled kernel combines and adds
        each group in one pass over the station buffers; otherwise a matrix
        product and NumPy slices do the same.
        """
        from scipy.signal import fftconvolve
        fused = None
        if os.environ.get("SM_S2_FUSED", "1") == "1":
            try:
                from numba import njit as _nj

                @_nj(nogil=True, cache=False)
                def fused(buf, K, cg, mem, H):
                    # subfocal structure, one pass over the 8 convolved components
                    # (rows g1 g2 g4 g5 g6 g7 g8 g9) per receiver:
                    #   z = Z2 g7 + Z1 g4 - A0 g1,  r = Z2 g8 + Z1 g5 - A0 g2,
                    #   t = T2 g9 + T1 g6,  e = -s r - c t,  n = -c r + s t
                    # Each receiver adds sum_j H[q, j] x[k - j] at buf index m0 + k:
                    # its trace placed at its real time with the 4-point Lagrange
                    # interpolator of station.add_shifted. Previously a whole-
                    # sample copy, buf[m, :, nb + t] += x[ns + t].
                    keep = cg.shape[1]
                    for q in range(mem.shape[0]):
                        m, m0, k0, nk = mem[q, 0], mem[q, 1], mem[q, 2], mem[q, 3]
                        Z2, Z1, A0, T2, T1, cc, ss = K[q, 0], K[q, 1], K[q, 2], K[q, 3], K[q, 4], K[q, 5], K[q, 6]
                        for t in range(nk):
                            k = k0 + t
                            zv = 0.0; rv = 0.0; tv = 0.0
                            for j in range(4):
                                s = k - j
                                if s < 0 or s >= keep:
                                    continue
                                w = H[q, j]
                                zv += w * (Z2 * cg[5, s] + Z1 * cg[2, s] - A0 * cg[0, s])
                                rv += w * (Z2 * cg[6, s] + Z1 * cg[3, s] - A0 * cg[1, s])
                                tv += w * (T2 * cg[7, s] + T1 * cg[4, s])
                            buf[m, 0, m0 + k] += zv
                            buf[m, 1, m0 + k] += -ss * rv - cc * tv
                            buf[m, 2, m0 + k] += -cc * rv + ss * tv
            except ImportError:
                fused = None
        nsta, nsrc = slot_matrix.shape
        L = 2 * nfft
        # stations per chunk: SM_S2_CHUNK, or as many as fit in SM_S2_CHUNK_MB of
        # station buffers per rank (default 1024 MB)
        nout0 = len(np.arange(tmin, tmax, dt))
        chunk = int(os.environ.get("SM_S2_CHUNK", "0") or 0)
        if chunk <= 0:
            mb_ = float(os.environ.get("SM_S2_CHUNK_MB", "1024"))
            chunk = max(1, int(mb_ * 2**20 // (3 * (nout0 + 2) * 8)))
        chunk = min(chunk, nsta)
        cache_cap = float(os.environ.get("SM_S2_CACHE_MB", "1024")) * 2**20
        tbdt = np.float32(np.float32(tb) * np.float32(dt))
        comps = np.array([0, 1, 3, 4, 5, 6, 7, 8])     # g1 g2 g4 g5 g6 g7 g8 g9 (g3 unused)
        stations = [self._receivers.get_station_by_id(i) for i in range(nsta)]
        rx = np.array([s.x for s in stations], dtype=np.float64)

        cache, cache_bytes, order = {}, 0, []

        def slot(k):
            nonlocal cache_bytes
            g = cache.get(k)
            if g is None:
                t1 = perf_counter()
                g = np.ascontiguousarray(_read_tdata(ds, k, nt_full)[:, comps].T, dtype=np.float64)
                c['read'] += perf_counter() - t1
                cache[k] = g; order.append(k); cache_bytes += g.nbytes
                while cache_bytes > cache_cap and len(order) > 1:
                    old = order.pop(0); cache_bytes -= cache.pop(old).nbytes
            return g

        trav = {}

        def t0_of(ps, st, k):
            """t0 of subgreen2 for this pair (same casts and flip), slot k.

            The receiver depth is z_t0(k, station depth): the depth of slot k's
            representative unless SM_S2_T0=own (see run_fast).
            """
            zr = float(st.x[2]) if z_t0 is None else z_t0(k, float(st.x[2]))
            x = np.float32(np.sqrt((ps.x[0] - st.x[0])**2 + (ps.x[1] - st.x[1])**2))
            return _subtrav_t0(crust_for, ps.x[2], zr, x, tbdt, trav)

        def lpt_owner(cnt):
            """Owner rank of every slot, longest-processing-time first by pair count."""
            import heapq
            owner = np.full(len(cnt), -1, dtype=np.int64)
            heap = [(0.0, r) for r in range(nprocs)]
            for k in np.argsort(-cnt, kind="stable"):
                if cnt[k] == 0:
                    break
                load, r = heapq.heappop(heap)
                owner[k] = r
                heapq.heappush(heap, (load + float(cnt[k]), r))
            return owner

        s2order = os.environ.get("SM_S2_ORDER", "slot")

        def window(ps, t0, nout):
            """dti and placement of this pair on the buffer (index 0 = t tmin).

            Returns (dti, m0, k0, nk, keep, mu, h): the trace x convolved with the
            4 taps h is added at buffer indices m0 + k, k in [k0, k0 + nk), and
            keep samples of x are needed. Same placement as station.add_shifted,
            fraction of a sample included; previously (dti, nb, ns, nw) of a
            whole-sample copy.
            """
            a0 = (0.0 + ps.tt) + np.float64(t0)
            a1 = (dt + ps.tt) + np.float64(t0)
            dti = a1 - a0
            # if a0 >= 0:
            #     nb, ns = int(a0 / dti), 0
            # else:
            #     nb, ns = 0, int(-a0 / dti)
            # return dti, nb, ns, min(L - ns, nout - nb)
            mu = (a0 - tmin) / dti          # buffer index 0 is t = tmin
            m0, h = lagrange4_taps(mu)
            if h is None:
                h = np.array([1.0, 0.0, 0.0, 0.0])
            k0 = max(0, -m0)
            kend = min(L + 3, nout - m0)
            return dti, m0, k0, kend - k0, min(L, kend), mu, h

        for c0 in range(0, nsta, chunk):
            ids = np.arange(c0, min(c0 + chunk, nsta))
            # station grids: step of the pair with source 0, the first one added
            t1 = perf_counter()
            dt_sta = np.empty(len(ids)); nout = np.empty(len(ids), dtype=np.int64)
            for m, i in enumerate(ids):
                dti = window(srcs[0], t0_of(srcs[0], stations[i], int(slot_matrix[i, 0])), 0)[0]
                dt_sta[m] = dti
                nout[m] = len(np.arange(tmin, tmax, dti))
            c['core'] += perf_counter() - t1
            buf = np.zeros((len(ids), 3, int(nout.max())))
            sm = slot_matrix[ids]

            def work_items():
                """(source, stations of the chunk, their slots) handled by this rank.

                SM_S2_ORDER=slot (default): every rank owns a set of slots (balanced by
                pair count) and handles all their pairs, so each slot is read once per
                chunk. SM_S2_ORDER=source: every rank takes a contiguous block of sources.
                """
                if s2order == "source":
                    lo, hi = (rank * nsrc) // nprocs, ((rank + 1) * nsrc) // nprocs
                    for j_ in range(lo, hi):
                        yield j_, np.arange(len(ids)), sm[:, j_]
                    return
                owner = lpt_owner(np.bincount(sm.ravel()))
                mm_, jj_ = np.nonzero(owner[sm] == rank)
                kk_ = sm[mm_, jj_]
                o = np.lexsort((mm_, jj_, kk_))
                mm_, jj_, kk_ = mm_[o], jj_[o], kk_[o]
                key = kk_.astype(np.int64) * nsrc + jj_
                cut = np.flatnonzero(np.diff(key)) + 1
                # yield int(jj_[a_]), mm_[a_:b_], kk_[a_:b_]
                if jj_.size == 0:
                    return  # No grouped work on this rank.
                for a_, b_ in zip(np.r_[0, cut], np.r_[cut, len(key)]):
                    yield int(jj_[a_]), mm_[a_:b_], kk_[a_:b_]

            for j, mlist, klist in work_items():
                ps = srcs[j]
                t1 = perf_counter()
                pf, df, lf = ps.angles
                f1 = np.cos(lf)*np.cos(pf) + np.sin(lf)*np.cos(df)*np.sin(pf)
                f2 = np.cos(lf)*np.sin(pf) - np.sin(lf)*np.cos(df)*np.cos(pf)
                f3 = -np.sin(lf)*np.sin(df)
                n1 = -np.sin(pf)*np.sin(df); n2 = np.cos(pf)*np.sin(df); n3 = -np.cos(df)
                a2c, a2s = f1*n1 - f2*n2, f1*n2 + f2*n1
                a1c, a1s = f1*n3 + f3*n1, f2*n3 + f3*n2
                a0 = f3*n3
                groups = {}
                for m, k in zip(mlist, klist):
                    st = stations[ids[m]]
                    dti, m0, k0, nk, kp, mu, h = window(ps, t0_of(ps, st, int(k)), int(nout[m]))
                    if nk <= 0 or kp <= 0:
                        continue
                    groups.setdefault((int(k), dti), []).append((int(m), m0, k0, nk, kp, mu, h))
                c['core'] += perf_counter() - t1
                for (k, dti), members in groups.items():
                    # keep = max(ns + nw for _, _, ns, nw in members)
                    keep = max(mb_[4] for mb_ in members)
                    g = slot(k)
                    stf_r, scale = stf_cache.get(ps.stf, dti)
                    t1 = perf_counter()
                    mm = np.array([mb_[0] for mb_ in members])
                    p = np.arctan2(rx[ids[mm], 1] - ps.x[1], rx[ids[mm], 0] - ps.x[0])
                    c1, s1, c2, s2 = np.cos(p), np.sin(p), np.cos(2*p), np.sin(2*p)
                    Z2 = a2c*c2 + a2s*s2; Z1 = a1c*c1 + a1s*s1
                    T2 = a2c*s2 - a2s*c2; T1 = a1c*s1 - a1s*c1
                    W = np.zeros((len(members), 3, 8))
                    # columns: g1 g2 g4 g5 g6 g7 g8 g9 ; rows: z, e, n
                    W[:, 0, 5] = Z2; W[:, 0, 2] = Z1; W[:, 0, 0] = -a0
                    W[:, 1, 6] = -s1*Z2; W[:, 1, 3] = -s1*Z1; W[:, 1, 1] = s1*a0
                    W[:, 1, 7] = -c1*T2; W[:, 1, 4] = -c1*T1
                    W[:, 2, 6] = -c1*Z2; W[:, 2, 3] = -c1*Z1; W[:, 2, 1] = c1*a0
                    W[:, 2, 7] = s1*T2;  W[:, 2, 4] = s1*T1
                    if 3 * len(members) < 8:
                        # Few receivers share this group: combining first and
                        # convolving the 3 components of each is cheaper than
                        # convolving the 8 components once (same arithmetic).
                        out = (W.reshape(-1, 8) @ g[:, :keep]).reshape(len(members), 3, keep)
                        c['add'] += perf_counter() - t1
                        t1 = perf_counter()
                        if stf_r is None:
                            out = out * scale
                        else:
                            out = fftconvolve(out, stf_r[None, None, :], mode="full", axes=-1)[:, :, :keep] * dti
                        c['conv'] += perf_counter() - t1
                        t1 = perf_counter()
                    else:
                        c['add'] += perf_counter() - t1
                        t1 = perf_counter()
                        if stf_r is None:
                            cg = g[:, :keep] * scale
                        else:
                            cg = fftconvolve(g[:, :keep], stf_r[None, :], mode="full", axes=-1)[:, :keep] * dti
                        c['conv'] += perf_counter() - t1
                        t1 = perf_counter()
                        if fused is not None:
                            # combine and add in one pass, no (members, 3, keep) temporary
                            mem = np.array([mb_[:4] for mb_ in members], dtype=np.int64)
                            H = np.array([mb_[6] for mb_ in members], dtype=np.float64)
                            K = np.column_stack((Z2, Z1, np.full(len(members), a0), T2, T1, c1, s1))
                            fused(buf, np.ascontiguousarray(K), np.ascontiguousarray(cg), mem, H)
                            c['add'] += perf_counter() - t1
                            continue
                        out = (W.reshape(-1, 8) @ cg).reshape(len(members), 3, keep)
                    # for q, (m, nb, ns, nw) in enumerate(members):
                    #     buf[m, :, nb:nb + nw] += out[q, :, ns:ns + nw]
                    for q, mb_ in enumerate(members):
                        m, mu = mb_[0], mb_[5]
                        for cc_ in range(3):
                            add_shifted(buf[m, cc_], out[q, cc_, :keep], mu)
                    c['add'] += perf_counter() - t1
            tot = np.zeros_like(buf) if rank == 0 else None
            t1 = perf_counter()
            if use_mpi and nprocs > 1:
                comm.Reduce(buf, tot, op=MPI.SUM, root=0)
            else:
                tot = buf
            c['send'] += perf_counter() - t1
            if rank == 0:
                t1 = perf_counter()
                for m, i in enumerate(ids):
                    st = stations[i]
                    n_ = int(nout[m])
                    # buffer index 0 is t = 0, as add_to_response counts the shifts;
                    # the station grid itself is arange(tmin, tmax, dt_sta) as usual
                    # t_buf = np.arange(n_) * dt_sta[m]
                    # buffer index 0 is t = tmin (window), on the station grid
                    t_buf = tmin + np.arange(n_) * dt_sta[m]
                    st.add_to_response(tot[m, 0, :n_], tot[m, 1, :n_], tot[m, 2, :n_],
                                       t_buf, tmin, tmax)
                    if writer:
                        writer.write_station(st, int(i))
                    if writer_mode == 'progressive' and writer:
                        st.clear_response()
                c['recv'] += perf_counter() - t1
                if showProgress:
                    print(f"  [rank=0] grouped chunk {c0 // chunk + 1}: stations "
                          f"{ids[0]}..{ids[-1]} written", flush=True)

    # =========================================================================
    # Orchestrator  --  run_nearest
    # =========================================================================

    def run_nearest(self,
                           stage='all',
                           h5_database_name=None,
                           # Stage 0
                           delta_h=0.04,
                           delta_v_rec=0.002,
                           delta_v_src=0.2,
                           npairs_max=200000,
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
                           # General
                           verbose=False,
                           debugMPI=False,
                           showProgress=True):
        """Orchestrator for the full OP pipeline.

        Runs Stage 0, 1, and/or 2 according to the ``stage`` parameter.
        Stages can be run independently, which is the recommended approach in
        HPC workflows where Stage 1-2 are MPI-parallel.

        Stage 0 is now also MPI parallel (geometry computed across all ranks;
        rank 0 handles the unique-slot reduction and HDF5 write).

        :param stage: Stages to run: ``0``, ``1``, ``2``, ``'0_1'`` (runs 0 then 1), or ``'all'``.
        :type stage: int or str
        :param h5_database_name: HDF5 file path (full path, including .h5). Required.
        :type h5_database_name: str
        :param delta_h: Horizontal distance tolerance for slot grouping (km).
        :type delta_h: double
        :param delta_v_rec: Receiver depth tolerance for slot grouping (km).
        :type delta_v_rec: double
        :param delta_v_src: Source depth tolerance for slot grouping (km).
        :type delta_v_src: double
        :param npairs_max: Kept for API compatibility; not used internally.
        :type npairs_max: integer
        :param sigma: Its role is to damp the trace (at rate of exp(-sigma*t)) to reduce the wrap-arround.
        :type sigma: double
        :param nfft: Number of time-points to use in fft
        :type nfft: integer
        :param dt: Simulation time-step
        :type dt: double
        :param tb: Num. of samples before the first arrival.
        :type tb: integer
        :param taper: For low-pass filter, 0-1.
        :type taper: double
        :param smth: Densify the output samples by a factor of smth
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
        :param kc: It's kmax, equal to 1/hs. Because the kernels decay with k at rate of exp(-k*hs) at w=0, we require kmax > 10 to make sure we have have summed enough.
        :type kc: double
        :param writer: Use this writer class to store outputs (Stage 2).
        :type writer: StationListWriter
        :param writer_mode: 'progressive' or 'legacy'.
        :type writer_mode: str
        :param tmin: Start of output time window (s).
        :type tmin: double
        :param tmax: End of output time window (s).
        :type tmax: double
        :param verbose: Verbose output from the Fortran core.
        :type verbose: bool
        :param debugMPI: Write per-rank debug files.
        :type debugMPI: bool
        :param showProgress: Print ETA.
        :type showProgress: bool
        """
        assert h5_database_name is not None, \
            "run_nearest: h5_database_name is required"
        assert stage in (0, 1, 2, '0_1', 'all'), \
            "run_nearest: stage must be 0, 1, 2, '0_1', or 'all'"

        # Normalise: strip .h5 suffix so internal methods can append
        # _map.h5 and _gf.h5 consistently regardless of what the caller
        # passed (e.g. "mydb.h5" and "mydb" both work).
        if h5_database_name.endswith('.h5'):
            h5_database_name = h5_database_name[:-3] + '.h5'

        perf_time_begin = perf_counter()
        _NODE_MONITOR.start()

        if rank == 0:
            title = (f"ShakerMaker run_nearest | stage={stage} | "
                     f"{dt=} {nfft=} {dk=} {tb=} {tmin=} {tmax=}")
            print(f"\n\n{title}")
            print("-" * len(title))
            omp = os.environ.get('OMP_NUM_THREADS', 'not set')
            print(f"Hybrid Parallelization:")
            print(f"   MPI processes  : {nprocs}")
            print(f"   OpenMP threads : {omp}")
            if omp != 'not set':
                try:
                    print(f"   Total threads  : {nprocs} x {omp} = "
                          f"{nprocs * int(omp)}")
                except ValueError:
                    pass
            print(f"   DB file        : {h5_database_name}")
            print("-" * len(title))

        if stage == '0_1':
            # Sequential: Stage 0 (gen_pairs) -> Stage 1 (compute_gf)
            t_s0 = perf_counter()
            self.gen_pairs(
                h5_database_name=h5_database_name,
                delta_h=delta_h, delta_v_rec=delta_v_rec,
                delta_v_src=delta_v_src, npairs_max=npairs_max,
                showProgress=showProgress)
            _perf_dump('stage0', {}, perf_counter() - t_s0)
            if rank == 0:
                print(f"Stage 0 complete -> {h5_database_name}")

            self.compute_gf(
                h5_database_name=h5_database_name,
                dt=dt, nfft=nfft, tb=tb, smth=smth,
                sigma=sigma, taper=taper, wc1=wc1, wc2=wc2,
                pmin=pmin, pmax=pmax, dk=dk, nx=nx, kc=kc,
                verbose=verbose, debugMPI=debugMPI,
                showProgress=showProgress)
            if rank == 0:
                print(f"Stage 1 complete -> {h5_database_name}")
                total = perf_counter() - perf_time_begin
                print("\n" + "=" * 70)
                print("STAGES 0 + 1 COMPLETE")
                print("=" * 70)
                print(f"  Total time: {total:.2f} s")
                if total > 60:
                    print(f"  Total time: {total/60:.2f} min")
                print("=" * 70 + "\n")
            return

        if stage in (0, 'all'):
            t_s0 = perf_counter()
            self.gen_pairs(
                h5_database_name=h5_database_name,
                delta_h=delta_h, delta_v_rec=delta_v_rec,
                delta_v_src=delta_v_src, npairs_max=npairs_max,
                showProgress=showProgress)
            _perf_dump('stage0', {}, perf_counter() - t_s0)
            if stage == 0:
                if rank == 0:
                    print(f"Stage 0 complete -> {h5_database_name}")
                return

        if stage in (1, 'all'):
            self.compute_gf(
                h5_database_name=h5_database_name,
                dt=dt, nfft=nfft, tb=tb, smth=smth,
                sigma=sigma, taper=taper, wc1=wc1, wc2=wc2,
                pmin=pmin, pmax=pmax, dk=dk, nx=nx, kc=kc,
                verbose=verbose, debugMPI=debugMPI,
                showProgress=showProgress)
            if stage == 1:
                if rank == 0:
                    print(f"Stage 1 complete -> {h5_database_name}")
                return

        if stage in (2, 'all'):
            # The writer usually exists only on rank 0, so rank 0 decides and every
            # rank leaves together; otherwise the others would wait for rank 0.
            has_writer = writer is not None
            if use_mpi and nprocs > 1:
                has_writer = comm.bcast(has_writer, root=0)
            if not has_writer:
                if rank == 0:
                    print("WARNING: Stage 2 requires a writer. Aborting.")
                return
            self.run_fast(
                h5_database_name=h5_database_name,
                dt=dt, nfft=nfft, tb=tb, smth=smth,
                sigma=sigma, taper=taper, wc1=wc1, wc2=wc2,
                pmin=pmin, pmax=pmax, dk=dk, nx=nx, kc=kc,
                writer=writer, writer_mode=writer_mode,
                tmin=tmin, tmax=tmax,
                verbose=verbose, debugMPI=debugMPI,
                showProgress=showProgress)

        if rank == 0 and stage == 'all':
            total = perf_counter() - perf_time_begin
            print("\n" + "=" * 70)
            print("ALL STAGES COMPLETE")
            print("=" * 70)
            print(f"  Total time: {total:.2f} s")
            if total > 60:
                print(f"  Total time: {total/60:.2f} min")
            if total > 3600:
                print(f"  Total time: {total/3600:.2f} hrs")
            print("=" * 70 + "\n")

    # =========================================================================
    # Legacy migration  --  build_pair_to_slot_from_legacy_h5
    # =========================================================================

    def run_inter(self,
                  stage='all',
                  h5_database_name=None,
                  # Stage 0 (inter)
                  delta_v_rec=1e-5,
                  delta_v_src=1e-5,
                  dh_grid=0.04,
                  order=3,
                  # Etapa 2: tensor grid, iterative (scheme='tensor')
                  scheme='grid',
                  src_levels='exact',
                  freq_cut=None,
                  dz_src0=0.32,
                  dh0=None,
                  dz_src_min=0.04,
                  dh_min=0.02,
                  eps_v=0.01,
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
                  # General
                  verbose=False,
                  debugMPI=False,
                  showProgress=True):
        """Pipeline with Green's functions interpolated in distance instead of reused.

        Same use as run_nearest (``stage`` 0, 1, 2 or 'all', one database per
        station set), different Stage 0 and Stage 2 (shakermaker/run_inter.py):

        - receiver depth exact (``delta_v_rec``, km, default 1 cm);
        - source depth grouped by source only (``delta_v_src``, km): every source
          uses one depth level for all receivers, so the two layers of a DRM box
          see the same source;
        - for every pair of depths, Green's functions on a regular grid of
          horizontal distances (multiples of ``dh_grid``, km), all with the
          wavenumber step of the largest distance of that pair of depths;
        - every pair mixes the grid nodes around its distance in reduced time:
          ``order`` 3 = 4-point Lagrange (cubic), 1 = linear; it is placed at its
          own first arrival, fraction of a sample included.

        Stage 1 is compute_gf on the grid nodes. run_nearest is unchanged.

        ``scheme='tensor'`` (shakermaker/run_inter_tensor.py): the source depth is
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
        cut); None = up to Nyquist. Recommended: 1.25 times the band of interest.
        The default ``delta_v_src`` is exact (1e-5 km): 200 m is only usable below
        ~3 Hz.

        ``decimate`` (tensor scheme, with ``freq_cut``): the database keeps one sample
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
        crust's own value is restored at the end, so run_nearest is unchanged.
        """
        from shakermaker import run_inter as _ri
        if h5_database_name is None:
            raise ValueError("run_inter needs h5_database_name")
        _NODE_MONITOR.start()
        core_kw = dict(dt=dt, nfft=nfft, tb=tb, smth=smth, sigma=sigma, taper=taper, wc1=wc1, wc2=wc2,
                       pmin=pmin, pmax=pmax, dk=dk, nx=nx, kc=kc, verbose=verbose, debugMPI=debugMPI,
                       showProgress=showProgress)
        crust = self._crust
        own_tol = crust.__dict__.get("depth_tol")
        crust.depth_tol = depth_tol
        try:
            t_all = perf_counter()
            if scheme == 'tensor':
                from shakermaker import run_inter_tensor as _rt
                if dh0 is None:
                    dh0 = 2.0 * dh_min
                fk = dict(dt=dt, nfft=nfft, tb=tb, smth=smth, sigma=sigma, taper=taper, wc1=wc1, wc2=wc2,
                          pmin=pmin, pmax=pmax, dk=dk, kc=kc, freq_cut=float(freq_cut or 0.0))
                if stage in (0, 1, 'all'):
                    t_s = perf_counter()
                    st = _rt.stage01_tensor(self, h5_database_name, fk, tmax, delta_v_rec=delta_v_rec,
                                            dz_src0=dz_src0, dh0=dh0, dz_src_min=dz_src_min, dh_min=dh_min,
                                            eps_v=eps_v, eps_s=eps_s, f_err=f_err, order=order, store=store,
                                            src_levels=src_levels, decimate=decimate, eps_bands=eps_bands,
                                        showProgress=showProgress)
                    _perf_dump('stage01_tensor', {}, perf_counter() - t_s)
                if stage in (2, 'all'):
                    _rt.stage2_tensor(self, h5_database_name, dt=dt, nfft=nfft, tb=tb, tmin=tmin, tmax=tmax,
                                      writer=writer, writer_mode=writer_mode, showProgress=showProgress)
                if rank == 0 and showProgress:
                    print(f"run_inter (tensor) stage={stage}: {perf_counter() - t_all:.1f} s", flush=True)
                return
            if stage in (0, 'all'):
                t_s = perf_counter()
                _ri.stage0_inter(self, h5_database_name, delta_v_rec=delta_v_rec, delta_v_src=delta_v_src,
                                 dh_grid=dh_grid, order=order, showProgress=showProgress)
                _perf_dump('stage0_inter', {}, perf_counter() - t_s)
            if stage in (1, 'all'):
                old_fc = os.environ.get("SM_FREQ_CUT")
                if freq_cut:
                    os.environ["SM_FREQ_CUT"] = str(float(freq_cut))
                try:
                    _ri.stage1_inter(self, h5_database_name, **core_kw)
                finally:
                    if old_fc is None:
                        os.environ.pop("SM_FREQ_CUT", None)
                    else:
                        os.environ["SM_FREQ_CUT"] = old_fc
            if stage in (2, 'all'):
                _ri.stage2_inter(self, h5_database_name, dt=dt, nfft=nfft, tb=tb, tmin=tmin, tmax=tmax,
                                 writer=writer, writer_mode=writer_mode, showProgress=showProgress)
            if rank == 0 and showProgress:
                print(f"run_inter stage={stage}: {perf_counter() - t_all:.1f} s", flush=True)
        finally:
            if own_tol is None:
                del crust.depth_tol
            else:
                crust.depth_tol = own_tol

    def build_pair_to_slot_from_legacy_h5(self,
                                          h5_database_name,
                                          delta_h=None,
                                          delta_v_rec=None,
                                          delta_v_src=None,
                                          showProgress=True):
        """Migrate a legacy JAA / PXP Green's Function database to OP format.

        Reads ``h5_database_name`` (which must already contain
        ``/dh_of_pairs``, ``/zrec_of_pairs``, ``/zsrc_of_pairs``, and
        ``/tdata_dict``) and writes three new datasets:

        - ``/pair_to_slot``  (nstations * nsources,)  int32
        - ``/nstations``     scalar
        - ``/nsources``      scalar

        After this call the database is fully compatible with :meth:`run_fast`
        and :meth:`run_nearest` (stage=2), reusing all previously
        computed Green's Functions without any recomputation.

        **Algorithm** (MPI + KDTree):

        1. Rank 0 reads slot geometry arrays and tolerances from the HDF5 file
           and broadcasts them to all ranks via ``comm.bcast``.
        2. Each rank builds an identical :class:`scipy.spatial.cKDTree` from
           the slot coordinates normalised by the respective tolerances.
        3. Each rank owns a contiguous station slice ``[i_start, i_end)`` and
           assembles the full ``(my_nstations * nsources, 3)`` query matrix
           in a single vectorised operation (no Python loop over sources).
        4. A single ``tree.query(queries, workers=-1)`` call answers all
           queries in parallel using all available threads.
        5. Rank 0 collects partial arrays from all ranks via ``comm.Gatherv``
           and writes the assembled ``pair_to_slot`` plus ``nstations`` /
           ``nsources`` to the HDF5 file.

        If ``delta_h``, ``delta_v_rec``, or ``delta_v_src`` are ``None``,
        the values stored in the HDF5 file are used (the original tolerances
        from the JAA/PXP run).

        :param h5_database_name: HDF5 file path (full path, including .h5).
        :type h5_database_name: str
        :param delta_h: Horizontal distance tolerance (km). Uses stored value
            if None.
        :type delta_h: double or None
        :param delta_v_rec: Receiver depth tolerance (km). Uses stored value
            if None.
        :type delta_v_rec: double or None
        :param delta_v_src: Source depth tolerance (km). Uses stored value
            if None.
        :type delta_v_src: double or None
        :param showProgress: Print progress messages.
        :type showProgress: bool
        """
        from scipy.spatial import cKDTree

        nsources  = self._source.nsources
        nstations = self._receivers.nstations

        # ------------------------------------------------------------------
        # Step 1: rank 0 reads slot geometry + tolerances, broadcasts to all
        # ------------------------------------------------------------------
        if rank == 0:
            # Support both legacy (single file) and new split-file layout.
            # If a _map.h5 sibling exists use it; otherwise fall back to the
            # original file (JAA / old PXP databases).
            _base = h5_database_name.replace('.h5', '')
            _map_candidate = _base + '_map.h5'
            import os as _os
            _read_file = _map_candidate if _os.path.exists(_map_candidate) else h5_database_name
            with h5py.File(_read_file, 'r', locking=False) as hf:
                dh_of_pairs   = hf["/dh_of_pairs"][:]
                zrec_of_pairs = hf["/zrec_of_pairs"][:]
                zsrc_of_pairs = hf["/zsrc_of_pairs"][:]
                dh_tol = float(hf["/delta_h"][()])     if delta_h    is None else delta_h
                vr_tol = float(hf["/delta_v_rec"][()]) if delta_v_rec is None else delta_v_rec
                vs_tol = float(hf["/delta_v_src"][()]) if delta_v_src is None else delta_v_src
        else:
            dh_of_pairs = zrec_of_pairs = zsrc_of_pairs = None
            dh_tol = vr_tol = vs_tol = None

        if use_mpi and nprocs > 1:
            dh_of_pairs   = comm.bcast(dh_of_pairs,   root=0)
            zrec_of_pairs = comm.bcast(zrec_of_pairs, root=0)
            zsrc_of_pairs = comm.bcast(zsrc_of_pairs, root=0)
            dh_tol  = comm.bcast(dh_tol,  root=0)
            vr_tol  = comm.bcast(vr_tol,  root=0)
            vs_tol  = comm.bcast(vs_tol,  root=0)

        n_slots      = len(dh_of_pairs)
        npairs_total = nstations * nsources

        if rank == 0:
            title = (f"ShakerMaker build_pair_to_slot_from_legacy_h5 -- "
                     f"{h5_database_name}")
            print(f"\n\n{title}")
            print("-" * len(title))
            print(f"  Stations    : {nstations}")
            print(f"  Sources     : {nsources}")
            print(f"  Slots in DB : {n_slots}")
            print(f"  delta_h     : {dh_tol}")
            print(f"  delta_v_rec : {vr_tol}")
            print(f"  delta_v_src : {vs_tol}")
            print(f"  MPI ranks   : {nprocs}")
            print(f"  Strategy    : MPI station partitioning + KDTree O(log n) lookup")
            print(f"  NOTE: tdata format (nt,9) C-order is identical. "
                  f"Only adding pair_to_slot mapping.")

        # ------------------------------------------------------------------
        # Step 2: build KDTree (identical on every rank)
        # Normalise so each tolerance dimension spans unit radius.
        # sqrt(3) is the L2 cutoff enclosing the unit L-inf tolerance cube.
        # ------------------------------------------------------------------
        slots_norm = np.column_stack([
            dh_of_pairs   / dh_tol,
            zsrc_of_pairs / vs_tol,
            zrec_of_pairs / vr_tol,
        ])
        tree     = cKDTree(slots_norm)
        max_dist = np.sqrt(3.0)

        # ------------------------------------------------------------------
        # Step 3: partition stations across ranks (contiguous slices)
        # ------------------------------------------------------------------
        base, rem    = divmod(nstations, nprocs)
        i_start      = rank * base + min(rank, rem)
        i_end        = i_start + base + (1 if rank < rem else 0)
        my_nstations = i_end - i_start

        # Pre-fetch coordinates once to avoid repeated Python attribute lookups
        my_sta_coords = np.array(
            [self._receivers.get_station_by_id(i).x for i in range(i_start, i_end)],
            dtype=np.float64)                            # (my_nstations, 3)
        src_coords = np.array(
            [self._source.get_source_by_id(j).x for j in range(nsources)],
            dtype=np.float64)                            # (nsources, 3)

        # ------------------------------------------------------------------
        # Step 4: build full query matrix and run a single vectorised KDTree
        # query with workers=-1 (uses all available threads internally)
        # ------------------------------------------------------------------
        sta_rep  = np.repeat(my_sta_coords, nsources, axis=0)  # (my_n*nsrc, 3)
        src_tile = np.tile(src_coords, (my_nstations, 1))      # (my_n*nsrc, 3)

        d_xy   = sta_rep[:, :2] - src_tile[:, :2]
        dh_q   = np.sqrt(np.einsum('ij,ij->i', d_xy, d_xy))   # horizontal dist
        zsrc_q = src_tile[:, 2]
        zrec_q = sta_rep[:, 2]

        queries_norm = np.column_stack([
            dh_q   / dh_tol,
            zsrc_q / vs_tol,
            zrec_q / vr_tol,
        ])

        t0_q = perf_counter()
        dists, slots = tree.query(queries_norm, workers=-1)
        t1_q = perf_counter()

        if showProgress:
            print(f"  [Rank {rank}] KDTree query "
                  f"({len(queries_norm):,} points): {t1_q - t0_q:.2f}s")

        # Assign slot 0 to any out-of-tolerance pairs and warn
        out_of_bounds = dists > max_dist
        n_oob = int(np.sum(out_of_bounds))
        if n_oob > 0:
            slots[out_of_bounds] = 0
            print(f"  [Rank {rank}] WARNING: {n_oob} pairs outside tolerance "
                  f"-- assigned slot 0. Verify model / tolerance consistency.")

        my_partial = slots.astype(np.int32)   # (my_nstations * nsources,)

        # ------------------------------------------------------------------
        # Step 5: gather all partial arrays to rank 0 via Gatherv
        # ------------------------------------------------------------------
        if use_mpi and nprocs > 1:
            my_size  = np.array([len(my_partial)], dtype=np.int32)
            all_sizes = np.empty(nprocs, dtype=np.int32) if rank == 0 else None
            comm.Gather(my_size, all_sizes, root=0)

            if rank == 0:
                displacements     = np.concatenate([[0], np.cumsum(all_sizes[:-1])])
                pair_to_slot_full = np.empty(npairs_total, dtype=np.int32)
                comm.Gatherv(
                    my_partial,
                    [pair_to_slot_full, all_sizes, displacements, MPI.INT],
                    root=0)
            else:
                comm.Gatherv(my_partial, None, root=0)
                pair_to_slot_full = None
        else:
            pair_to_slot_full = my_partial

        # ------------------------------------------------------------------
        # Step 6: rank 0 validates and writes to HDF5
        # ------------------------------------------------------------------
        if rank == 0:
            n_unassigned = int(np.sum(pair_to_slot_full < 0))
            if n_unassigned > 0:
                raise RuntimeError(
                    f"[build_pair_to_slot] {n_unassigned} pairs unassigned. "
                    "The current model may not match the original database. "
                    "Check sources, stations, and tolerances.")

            elapsed = t1_q - t0_q
            print(f"\nMapping complete. Time: {elapsed:.1f}s")
            print(f"  Unique slots used : "
                  f"{len(np.unique(pair_to_slot_full))} / {n_slots}")
            if n_oob > 0:
                print(f"  WARNING: {n_oob} pairs had no match. "
                      "Verify model consistency.")

            _write_file = _map_candidate if _os.path.exists(_map_candidate) else h5_database_name
            with h5py.File(_write_file, 'r+', locking=False) as hf:
                for key in ('pair_to_slot', 'nstations', 'nsources'):
                    if key in hf:
                        del hf[key]
                hf.create_dataset("pair_to_slot", data=pair_to_slot_full)
                hf.create_dataset("nstations",    data=nstations)
                hf.create_dataset("nsources",     data=nsources)

            print(f"pair_to_slot, nstations, nsources written to: "
                  f"{_write_file}")
            print("Database is now compatible with run_fast (Stage 2).")

        if use_mpi and nprocs > 1:
            comm.Barrier()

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

    def _call_core(self, dt, nfft, tb, nx, sigma, smth, wc1, wc2, pmin, pmax, dk, kc, taper, crust, psource, station, verbose=False,
                   xmax=0.0, fcut=None):
        mb = crust.nlayers

        if verbose:
            print("_call_core")
            # print(f"        psource = {psource}")
            print(f"        psource.x = {psource.x}")
            # print(f"        station = {station}")
            print(f"        station.x = {station.x}")

        src = crust.get_layer(psource.x[2]) + 1   # fortran starts in 1, not 0
        rcv = crust.get_layer(station.x[2]) + 1   # fortran starts in 1, not 0
        
        stype = 2  # Source type double-couple, compute up and down going wave
        updn = 0
        d = crust.d
        a = crust.a
        b = crust.b
        rho = crust.rho
        qa = crust.qa
        qb = crust.qb

        pf = psource.angles[0]
        df = psource.angles[1]
        lf = psource.angles[2]
        sx = psource.x[0]
        sy = psource.x[1]
        rx = station.x[0]
        ry = station.x[1]
        x = np.sqrt((sx-rx)**2 + (sy - ry)**2)

        self._logger.debug('ShakerMaker._call_core - calling core.subgreen\n\tmb: {}\n\tsrc: {}\n\trcv: {}\n'
                           '\tstyoe: {}\n\tupdn: {}\n\td: {}\n\ta: {}\n\tb: {}\n\trho: {}\n\tqa: {}\n\tqb: {}\n'
                           '\tdt: {}\n\tnfft: {}\n\ttb: {}\n\tnx: {}\n\tsigma: {}\n\tsmth: {}\n\twc1: {}\n\twc2: {}\n'
                           '\tpmin: {}\n\tpmax: {}\n\tdk: {}\n\tkc: {}\n\ttaper: {}\n\tx: {}\n\tpf: {}\n\tdf: {}\n'
                           '\tlf: {}\n\tsx: {}\n\tsy: {}\n\trx: {}\n\try: {}\n\t'
                           .format(mb, src, rcv, stype, updn, d, a, b, rho, qa, qb, dt, nfft, tb, nx, sigma, smth, wc1,
                                   wc2, pmin, pmax, dk, kc, taper, x, pf, df, lf, sx, sy, rx, ry))
        if verbose:
            print('ShakerMaker._call_core - calling core.subgreen\n\tmb: {}\n\tsrc: {}\n\trcv: {}\n'
                   '\tstyoe: {}\n\tupdn: {}\n\td: {}\n\ta: {}\n\tb: {}\n\trho: {}\n\tqa: {}\n\tqb: {}\n'
                   '\tdt: {}\n\tnfft: {}\n\ttb: {}\n\tnx: {}\n\tsigma: {}\n\tsmth: {}\n\twc1: {}\n\twc2: {}\n'
                   '\tpmin: {}\n\tpmax: {}\n\tdk: {}\n\tkc: {}\n\ttaper: {}\n\tx: {}\n\tpf: {}\n\tdf: {}\n'
                   '\tlf: {}\n\tsx: {}\n\tsy: {}\n\trx: {}\n\try: {}\n\t'
                   .format(mb, src, rcv, stype, updn, d, a, b, rho, qa, qb, dt, nfft, tb, nx, sigma, smth, wc1,
                           wc2, pmin, pmax, dk, kc, taper, x, pf, df, lf, sx, sy, rx, ry))

        # Execute the core subgreen fortran routing
        # xmax > 0 sets the wavenumber step dk*pi/xmax when larger than x and hs
        # (a common k grid for every distance of one (zs, zr)); 0 keeps the
        # step of this call alone.
        # fcut (Hz): frequencies above 1.4*fcut are not computed, cosine taper from
        # fcut; None reads SM_FREQ_CUT, 0 = up to Nyquist.
        if fcut is None:
            fcut = float(os.environ.get("SM_FREQ_CUT", "0") or 0)
        tdata, z, e, n, t0 = core.subgreen(mb, src, rcv, stype, updn, d, a, b, rho, qa, qb, dt, nfft, tb, nx, sigma,
                                           smth, wc1, wc2, pmin, pmax, dk, kc, taper, x, pf, df, lf, sx, sy, rx, ry,
                                           float(xmax), float(fcut))

        self._logger.debug('ShakerMaker._call_core - core.subgreen returned: z_size'.format(len(z)))

        return tdata, z, e, n, t0


    def _call_core_multi(self, dt, nfft, tb, sigma, smth, wc1, wc2, pmin, pmax, dk, kc,
                         taper, crust, psource, station, xs, xmax=0.0, fcut=None):
        """core.subgreen with several distances xs (km) for one (z_src, z_rec).

        xmax > 0: wavenumber step dk*pi/xmax shared with every other call of this
        (z_src, z_rec) that passes the same xmax; 0 keeps max(hs, xs).

        Used by compute_gf (Stage 1) to batch slots. Returns tdata (nx, 9, 2*nfft)
        and t0 (nx,), each row what _call_core returns for that distance.
        """
        src = crust.get_layer(psource.x[2]) + 1
        rcv = crust.get_layer(station.x[2]) + 1
        tdata, z, e, n, t0 = core.subgreen(
            crust.nlayers, src, rcv, 2, 0, crust.d, crust.a, crust.b, crust.rho,
            crust.qa, crust.qb, dt, nfft, tb, len(xs), sigma, smth, wc1, wc2, pmin,
            pmax, dk, kc, taper, xs, psource.angles[0], psource.angles[1],
            psource.angles[2], psource.x[0], psource.x[1], station.x[0], station.x[1],
            float(xmax), float(os.environ.get("SM_FREQ_CUT", "0") or 0) if fcut is None else float(fcut))
        return tdata, t0

    def _check_slot_t0(self, hfile, hfile_gf, crust_for, dt, tb):
        """Compare the t0 of every slot's representative with /t0 of Stage 1.

        Used by: run_fast() (Stage 2), on rank 0. The depths come from the map
        (/zsrc_of_pairs, /zrec_of_pairs) and the distance from the model, so only
        the core and the depth tolerance can make them differ. Prints a summary
        and returns the number of slots off by more than dt/10.
        """
        pairs = hfile["/pairs_to_compute"][:]
        zsrc = hfile["/zsrc_of_pairs"][:]
        zrec = hfile["/zrec_of_pairs"][:]
        t0_db = np.asarray(hfile_gf["/t0"][:], dtype=np.float64).reshape(len(pairs), -1)[:, 0]
        tbdt = np.float32(np.float32(tb) * np.float32(dt))
        cache = {}
        diff = np.empty(len(pairs))
        for k, (i_st, i_ps) in enumerate(pairs):
            st = self._receivers.get_station_by_id(int(i_st)).x
            ps = self._source.get_source_by_id(int(i_ps)).x
            x = np.float32(np.sqrt((ps[0] - st[0])**2 + (ps[1] - st[1])**2))
            diff[k] = float(_subtrav_t0(crust_for, zsrc[k], zrec[k], x, tbdt, cache)) - t0_db[k]
        nbad = int(np.count_nonzero(np.abs(diff) > 0.1 * dt))
        print(f"  t0 check : {len(pairs)} slots, max |t0 - /t0| = {np.abs(diff).max():.3g} s, "
              f"{nbad} above dt/10")
        if nbad:
            print(f"  WARNING  : {nbad} slots start at another t0 than in Stage 1 (median "
                  f"{np.median(diff[np.abs(diff) > 0.1 * dt]):+.3f} s): the database was made with "
                  "another core or depth tolerance, every pair of them will be shifted")
        return nbad

    def _call_core_fast(self, tdata, dt, nfft, tb, nx, sigma, smth, wc1, wc2,
                        pmin, pmax, dk, kc, taper, crust, psource, station,
                        verbose=False):
        """Call core.subgreen2, reusing a precomputed tdata kernel.

        Used by: run_fast() (Stage 2).

        ``tdata`` must be in C-order with shape (nt, 9) as stored in the HDF5
        database. It is reshaped to (1, 9, nt) before being passed to the
        Fortran routine. nt may differ from nfft (depends on smth parameter).

        Returns component seismograms z, e, n and time offset t0.
        """
        mb  = crust.nlayers
        src = crust.get_layer(psource.x[2]) + 1   # fortran starts in 1, not 0
        rcv = crust.get_layer(station.x[2]) + 1   # fortran starts in 1, not 0

        stype = 2  # Source type double-couple, compute up and down going wave
        updn  = 0
        d     = crust.d; a = crust.a; b = crust.b
        rho   = crust.rho; qa = crust.qa; qb = crust.qb

        pf = psource.angles[0]; df = psource.angles[1]; lf = psource.angles[2]
        sx = psource.x[0]; sy = psource.x[1]
        rx = station.x[0]; ry = station.x[1]
        x  = np.sqrt((sx - rx)**2 + (sy - ry)**2)

        self._logger.debug(
            'ShakerMaker._call_core_fast - calling core.subgreen2\n'
            '\tmb: {}\n\tsrc: {}\n\trcv: {}\n\tstype: {}\n\tupdn: {}\n'
            '\tdt: {}\n\tnfft: {}\n\ttb: {}\n\tnx: {}\n\tsigma: {}\n'
            '\tx: {}\n'
            .format(mb, src, rcv, stype, updn, dt, nfft, tb, nx, sigma, x))

        if verbose:
            print(f'_call_core_fast: x={x:.4f} src={src} rcv={rcv} ' 
                  f'tdata.shape={tdata.shape}')

        # Reshape tdata from C-order (nt, 9) to Fortran layout (1, 9, nt).
        # This works for any nt, regardless of nfft or smth.
        # tdata_ = tdata.T.reshape((1, tdata.shape[1], tdata.shape[0]))
        tdata_ = tdata.T
        tdata_ = tdata_.reshape((1, tdata_.shape[0], tdata_.shape[1]))
        # Execute the core subgreen2 Fortran routine
        z, e, n, t0 = core.subgreen2(
            mb, src, rcv, stype, updn, d, a, b, rho, qa, qb,
            dt, nfft, tb, nx, sigma, smth, wc1, wc2,
            pmin, pmax, dk, kc, taper, x, pf, df, lf, tdata_, sx, sy, rx, ry)

        self._logger.debug(
            'ShakerMaker._call_core_fast - core.subgreen2 returned: '
            'z_size={}'.format(len(z)))

        return z, e, n, t0
