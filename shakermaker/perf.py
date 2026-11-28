"""Timing counters, the optional performance record and the node monitor.

Optional performance record (off by default, results unchanged):
  SM_PERF_JSON=<dir>   every rank writes <dir>/<stage>_rank<NNNN>.json with all
                       timing counters, wall time and peak RSS; rank 0 adds the
                       writer timeline.
  SM_NODE_MONITOR=<s>  one sampler thread per node (CPU, memory, network, disk)
                       writing <dir>/node_<host>.jsonl every <s> seconds.

The MPI state (comm, rank, nprocs, use_mpi) is read from shakermaker.shakermaker at
call time, so a test that swaps it there is seen here too.
"""

import os
import re
import traceback
from time import perf_counter

import numpy as np

_PERF_JSON_DIR = os.environ.get("SM_PERF_JSON", "")
_PERF_EXTRA = {}


def _perf_counters():
    """Return a dict of zeroed timing accumulators (the ones run() fills)."""
    return {k: np.zeros(1, dtype=np.double) for k in ('core', 'send', 'recv', 'conv', 'add')}


def _perf_timeline(key, item):
    """Append an item to a per-rank timeline kept only when SM_PERF_JSON is set."""
    if _PERF_JSON_DIR:
        _PERF_EXTRA.setdefault(key, []).append(item)


def _perf_dump(stage, c, total, extra=None):
    """Write this rank's counters for one stage to SM_PERF_JSON (if set)."""
    if not _PERF_JSON_DIR:
        return
    import json, socket
    from shakermaker import shakermaker as smod
    try:
        os.makedirs(_PERF_JSON_DIR, exist_ok=True)
        rec = {"stage": stage, "rank": smod.rank, "nprocs": smod.nprocs,
               "host": socket.gethostname(), "wall_s": total,
               "counters_s": {k: float(v[0]) for k, v in c.items()},
               "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}
        if os.name != "nt":            # the resource module does not exist on Windows
            import resource
            rec["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        rec.update({k: v for k, v in _PERF_EXTRA.items()})
        if extra:
            rec.update(extra)
        with open(os.path.join(_PERF_JSON_DIR, f"{stage}_rank{smod.rank:04d}.json"), "w") as f:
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
        # The sampler reads /proc, so it is Linux only; on Windows SM_NODE_MONITOR is ignored.
        if interval <= 0 or not _PERF_JSON_DIR or self._started or os.name == "nt":
            return
        from shakermaker import shakermaker as smod
        self._started = True
        mpi = smod.use_mpi and smod.nprocs > 1
        local = smod.comm.Split_type(smod.MPI.COMM_TYPE_SHARED) if mpi else None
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


def _print_perf_stats(c, total, stage="stage"):
    """Reduce timing counters across MPI ranks and print on rank 0.

    Every counter is reported (max, min and mean over ranks); the per-rank
    values also go to SM_PERF_JSON when that is set.
    """
    from shakermaker import shakermaker as smod
    _perf_dump(stage, c, total)
    if not (smod.use_mpi and smod.nprocs > 1):
        return
    comm, rank, nprocs, mpi = smod.comm, smod.rank, smod.nprocs, smod.MPI
    if rank == 0:
        print("\nPerformance statistics (all MPI processes):")
    for key in c:
        mx = np.array([-np.inf]); mn = np.array([np.inf]); sm = np.array([0.0])
        comm.Reduce(c[key], mx, op=mpi.MAX, root=0)
        comm.Reduce(c[key], mn, op=mpi.MIN, root=0)
        comm.Reduce(c[key], sm, op=mpi.SUM, root=0)
        if rank == 0 and total > 0 and mx[0] > 0:
            print(f"  time_{key:9s}:  "
                  f"max={mx[0]:.3f}s ({mx[0]/total*100:.2f}%)  "
                  f"min={mn[0]:.3f}s ({mn[0]/total*100:.2f}%)  "
                  f"mean={sm[0]/nprocs:.3f}s")


def _eta_str(elapsed, done, total):
    """Return 'H:MM:SS.s' ETA string."""
    if done <= 0:
        return "??:??:??"
    rem = elapsed / done * (total - done)
    hh  = int(rem) // 3600
    mm  = (int(rem) % 3600) // 60
    ss  = rem % 60
    return f"{hh}:{mm:02d}:{ss:04.1f}"
