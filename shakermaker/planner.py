"""Resource planner of run_inter: detect the machine or job, apply the policy, return a plan.

The user fixes the physics; the planner fixes how it runs. Three steps, three functions:

  1. detect_resources(device): processes per machine and machines (MPI shared-memory
     split), logical and physical cores, memory of the tightest machine for this job
     (Slurm, cgroup, HTCondor, /proc/meminfo, psutil), memory bandwidth (one 256 MB
     copy per machine), GPU (CuPy, only when the policy and the job allow it) and the
     scheduler. Every value carries its source.
  2. read_policy(resources): the optional policy with its precedence, the ``resources``
     argument of run_inter > ./shakermaker.toml > ~/.config/shakermaker/shakermaker.toml
     > SM_DEVICE, SM_PROCS_PER_NODE, SM_THREADS, SM_MEM_GB, SM_STAGE2 > defaults (auto).
  3. plan(problem, resources, policy): the decisions, a plain dict (Stage 1 calls_max
     and threads; Stage 2 backend, scheme, precision, receiver ownership and blocks;
     writer; ruptures per pass), printed as one ``[plan] ...`` line by plan_line().

plan_run_inter() chains the three for a model and, with dry_run=True, prints the time
estimate (constants of a measured cost model) without computing anything. run_inter runs
what the plan says: the Stage 2 scheme (time or freq), its backend (cpu or gpu), the
precision, the receivers per process, the checkpoint interval and the ruptures per pass.
"""

import importlib.util
import os
import warnings
from time import perf_counter

import numpy as np

# Cost model constants, measured on one thread of a reference desktop CPU.
REF_WINDOW_S = 10.24          # nfft * dt of the Stage 1 measurement (4096 x 0.0025 s)
REF_BAND_HZ = 43.75           # 1.4 * freq_cut of the Stage 1 measurement (31.25 Hz)
STAGE1_CALL_S = 1.19          # fixed cost of one core call at the reference window and band
STAGE1_DISTANCE_S = 0.056     # cost of each distance in a call
STAGE2_TIME_S = 1.16e-8       # time-domain sum, per pair and output sample (0.33 ms / 28 480)
STAGE2_FREQ_CPU_S = 3.35e-8   # frequency sum on the CPU, per pair and bin (240 us / 7 168)
STAGE2_FREQ_GPU_S = 1.3e-9    # frequency sum on an RTX 4050, per pair and bin (9.3 us / 7 168)
REF_BANDWIDTH_GBS = 20.0      # memory bandwidth of the reference PC, also the fallback
AVAILABLE_SCHEMES = ("time", "freq")   # Stage 2 schemes run_inter can run
AVAILABLE_BACKENDS = ("cpu", "gpu")    # Stage 2 backends (gpu: frequency scheme only)
CHECKPOINT_FRACTION = 0.05    # frequency Stage 2: a checkpoint every 5 % of the sources
GPU_U_FRACTION = 0.75         # share of the GPU memory the receiver spectra U may take
GB = 1e9
FALLBACK_MEM_PER_PROC = 2 * GB

DEFAULT_POLICY = dict(device="auto", procs_per_node=None, threads=None, mem_gb=None, stage2="auto",
                      precision="complex64")
ENV_POLICY = dict(device="SM_DEVICE", procs_per_node="SM_PROCS_PER_NODE", threads="SM_THREADS",
                  mem_gb="SM_MEM_GB", stage2="SM_STAGE2")
POLICY_CHOICES = dict(device=("auto", "cpu", "gpu"), stage2=("auto", "time", "freq"),
                      precision=("complex64", "complex128"))


# ---------------------------------------------------------------- detection
def detect_cores():
    """(logical, physical, source): the cores this process may use."""
    try:
        affinity = os.sched_getaffinity(0)
    except AttributeError:
        n = os.cpu_count() or 1
        return n, n, "os.cpu_count"
    logical, physical, source = len(affinity), len(affinity), "sched_getaffinity"
    try:
        with open("/proc/cpuinfo") as f:
            blocks = f.read().split("\n\n")
        cores = set()
        for block in blocks:
            fields = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
            fields = {k.strip(): v.strip() for k, v in fields.items()}
            if "core id" in fields and int(fields.get("processor", -1)) in affinity:
                cores.add((fields.get("physical id", "0"), fields["core id"]))
        if cores:
            physical, source = len(cores), "sched_getaffinity + /proc/cpuinfo"
    except (OSError, ValueError):
        pass
    return logical, physical, source


def detect_scheduler():
    """(name, source): slurm, htcondor, pbs or none."""
    env = os.environ
    if env.get("SLURM_JOB_ID"):
        return "slurm", "SLURM_JOB_ID"
    if any(k.startswith("_CONDOR_") for k in env):
        return "htcondor", "_CONDOR_*"
    if env.get("PBS_JOBID"):
        return "pbs", "PBS_JOBID"
    return "none", "no scheduler variables"


def cgroup_memory_limit():
    """Memory limit (bytes) of this process's cgroup, v2 or v1, or None without a limit."""
    try:
        with open("/proc/self/cgroup") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    limits = []
    for line in lines:
        hierarchy, controllers, path = line.split(":", 2)
        if hierarchy == "0":
            root, name = "/sys/fs/cgroup", "memory.max"
        elif "memory" in controllers.split(","):
            root, name = "/sys/fs/cgroup/memory", "memory.limit_in_bytes"
        else:
            continue
        folder = root + path.rstrip("/")
        while len(folder) >= len(root):          # the limit may sit on any ancestor
            try:
                with open(os.path.join(folder, name)) as f:
                    value = f.read().strip()
                if value.isdigit() and int(value) < 2**60:
                    limits.append(int(value))
            except OSError:
                pass
            folder = os.path.dirname(folder)
    return min(limits) if limits else None


def available_memory():
    """(bytes, source) of the memory available on this machine, or (None, None)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024, "/proc/meminfo"
    except OSError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().available, "psutil"
    except ImportError:
        return None, None


def detect_node_memory():
    """(bytes, source): memory of this machine for this job, the smallest of the scheduler
    allocation (Slurm, HTCondor), the cgroup limit and the available memory; (None, source)
    when nothing is known."""
    env = os.environ
    found = []
    if float(env.get("SLURM_MEM_PER_NODE", 0) or 0) > 0:
        found.append((float(env["SLURM_MEM_PER_NODE"]) * 2**20, "SLURM_MEM_PER_NODE"))
    elif float(env.get("SLURM_MEM_PER_CPU", 0) or 0) > 0 and env.get("SLURM_CPUS_ON_NODE"):
        found.append((float(env["SLURM_MEM_PER_CPU"]) * int(env["SLURM_CPUS_ON_NODE"]) * 2**20,
                      "SLURM_MEM_PER_CPU x SLURM_CPUS_ON_NODE"))
    limit = cgroup_memory_limit()
    if limit:
        found.append((limit, "cgroup"))
    machine_ad = env.get("_CONDOR_MACHINE_AD", "")
    if machine_ad and os.path.exists(machine_ad):
        with open(machine_ad) as f:
            for line in f:
                key, _, value = line.partition("=")
                if key.strip() == "Memory":
                    found.append((float(value.strip()) * 2**20, "_CONDOR_MACHINE_AD"))
    avail, source = available_memory()
    if avail:
        found.append((avail, source))
    if not found:
        return None, "fallback 2 GB per process"
    return min(found)


def measure_bandwidth():
    """(GB/s, source): read + write rate of one 256 MB copy (buffers touched first)."""
    try:
        a = np.ones(256 * 2**20 // 8)
        b = np.empty_like(a)
        np.copyto(b, a)
        t0 = perf_counter()
        np.copyto(b, a)
        return 2 * a.nbytes / (perf_counter() - t0) / GB, "256 MB copy"
    except MemoryError:
        return REF_BANDWIDTH_GBS, "fallback"


def detect_gpu(device, scheduler):
    """(gpu dict or None, source). The policy and the job decide before CuPy is touched:
    device='cpu' never imports cupy; a Slurm job without GPUs, or an empty
    CUDA_VISIBLE_DEVICES, means no GPU even if the node has one."""
    if device == "cpu":
        return None, "policy device=cpu"
    env = os.environ
    if env.get("CUDA_VISIBLE_DEVICES", "unset") in ("", "-1", "NoDevFiles"):
        return None, "CUDA_VISIBLE_DEVICES empty"
    if scheduler == "slurm" and not (env.get("SLURM_JOB_GPUS") or env.get("SLURM_STEP_GPUS")
                                     or env.get("CUDA_VISIBLE_DEVICES")):
        return None, "slurm job without gpus"
    if importlib.util.find_spec("cupy") is None:
        return None, "cupy not installed"
    try:
        import cupy
        runtime = cupy.cuda.runtime
        count = runtime.getDeviceCount()
        if count == 0:
            return None, "cupy: no device"
        props = runtime.getDeviceProperties(0)
        free, total = runtime.memGetInfo()
        name = props["name"]
        name = name.decode() if isinstance(name, bytes) else str(name)
        bandwidth = 2 * props["memoryClockRate"] * 1e3 * props["memoryBusWidth"] / 8 / GB
        return dict(count=count, name=name, mem_bytes=total, mem_free_bytes=free,
                    bandwidth_gbs=bandwidth), "cupy"
    except Exception as exc:                # driver absent, no device visible, quota
        return None, f"cupy failed: {type(exc).__name__}"


def detect_resources(device="auto"):
    """Resources of this run, every value with its source in res['sources'].

    Collective when MPI is up (every rank calls it): processes per machine and machines
    from the shared-memory split, memory of the tightest machine, bandwidth measured once
    per machine. The GPU is the one this process sees.
    """
    from shakermaker import shakermaker as smod
    comm, nprocs = getattr(smod, "comm", None), smod.nprocs
    mpi = smod.use_mpi and nprocs > 1
    local = comm.Split_type(smod.MPI.COMM_TYPE_SHARED) if mpi else None
    res, src = {"procs": nprocs}, {}
    if local is None:
        res["procs_per_node"], res["nodes"], src["procs"] = 1, 1, "one process"
    else:
        res["procs_per_node"] = comm.allreduce(local.Get_size(), op=smod.MPI.MAX)
        res["nodes"] = comm.allreduce(int(local.Get_rank() == 0), op=smod.MPI.SUM)
        src["procs"] = "mpi shared-memory split"
    res["cores_logical"], res["cores_physical"], src["cores"] = detect_cores()
    res["scheduler"], src["scheduler"] = detect_scheduler()
    mem, src["memory"] = detect_node_memory()
    if mem is None:
        mem = FALLBACK_MEM_PER_PROC * res["procs_per_node"]
    if local is not None:
        mem = comm.allreduce(mem, op=smod.MPI.MIN)
    res["mem_node_bytes"] = float(mem)
    bandwidth = measure_bandwidth() if local is None or local.Get_rank() == 0 else None
    if local is not None:
        bandwidth = local.bcast(bandwidth, root=0)
        local.Free()
    res["bandwidth_gbs"], src["bandwidth"] = bandwidth
    res["gpu"], src["gpu"] = detect_gpu(device, res["scheduler"])
    res["sources"] = src
    return res


# ------------------------------------------------------------------- policy
def _read_toml(path):
    """The [resources] table of a toml file, {} when absent or unreadable."""
    if not os.path.exists(path):
        return {}
    try:
        import tomllib as toml
    except ImportError:
        try:
            import tomli as toml
        except ImportError:
            warnings.warn(f"{path} ignored: neither tomllib nor tomli is installed")
            return {}
    with open(path, "rb") as f:
        return toml.load(f).get("resources", {})


def read_policy(resources=None, cwd=None):
    """Policy dict with every key of DEFAULT_POLICY and its source in policy['sources'].

    Precedence: ``resources`` argument > <cwd>/shakermaker.toml ([resources] table) >
    ~/.config/shakermaker/shakermaker.toml > SM_DEVICE, SM_PROCS_PER_NODE, SM_THREADS,
    SM_MEM_GB, SM_STAGE2 > defaults.
    """
    policy = dict(DEFAULT_POLICY)
    sources = {k: "default" for k in DEFAULT_POLICY}
    for key, var in ENV_POLICY.items():
        if os.environ.get(var):
            policy[key], sources[key] = os.environ[var], var
    for path in (os.path.join(os.path.expanduser("~"), ".config", "shakermaker", "shakermaker.toml"),
                 os.path.join(cwd or os.getcwd(), "shakermaker.toml")):
        for key, value in _read_toml(path).items():
            if key in DEFAULT_POLICY:
                policy[key], sources[key] = value, path
    for key, value in (resources or {}).items():
        if key not in DEFAULT_POLICY:
            raise ValueError(f"unknown resources key {key!r}; known: {', '.join(DEFAULT_POLICY)}")
        policy[key], sources[key] = value, "argument"
    for key, choices in POLICY_CHOICES.items():
        policy[key] = str(policy[key]).lower()
        if policy[key] not in choices:
            raise ValueError(f"{key}={policy[key]!r} ({sources[key]}); choices: {', '.join(choices)}")
    for key, cast in (("procs_per_node", int), ("threads", int), ("mem_gb", float)):
        if policy[key] is not None:
            policy[key] = cast(policy[key])
            if policy[key] <= 0:
                raise ValueError(f"{key} must be positive ({sources[key]})")
    policy["sources"] = sources
    return policy


# ------------------------------------------------------------------ problem
def problem_of(model, fk, tmin, tmax, dh_min, dh0, order=3, delta_v_rec=1e-5, n_ruptures=1):
    """Size of a run_inter problem from the model and the core parameters, no computation.

    The candidate distances per level are an upper bound (largest distance between the
    bounding boxes of sources and receivers), so calls_max errs on the safe side.
    """
    from shakermaker.gf_database import _levels, _nk_max
    nsrc, nsta = model._source.nsources, model._receivers.nstations
    sx = np.array([model._source.get_source_by_id(i).x for i in range(nsrc)], dtype=np.float64)
    rx = np.array([model._receivers.get_station_by_id(i).x for i in range(nsta)], dtype=np.float64)
    span = np.maximum(sx[:, :2].max(axis=0) - rx[:, :2].min(axis=0), rx[:, :2].max(axis=0) - sx[:, :2].min(axis=0))
    dmax = float(np.hypot(*np.maximum(span, 0.0)))
    step = max(1, int(round(dh0 / dh_min)))
    n_candidates = (int(np.ceil(dmax / dh0)) + (3 if order == 3 else 1)) * step + 1
    zr_lev = _levels(rx[:, 2], delta_v_rec)[0]
    zs_lev = np.unique(np.round(sx[:, 2], 9))
    n_levels = len(zr_lev) * len(zs_lev)
    dt, nfft, tb = fk["dt"], fk["nfft"], fk["tb"]
    freq_cut = float(fk.get("freq_cut", 0.0) or 0.0)
    band_hz = 1.4 * freq_cut if freq_cut > 0 else 0.5 / dt
    jtop = min(nfft // 2, int(band_hz * nfft * dt) + 1)
    nkeep = int(min(2 * nfft, np.ceil((tmax + tb * dt + 1.0) / dt)))      # samples Stage 2 uses
    nf = min(nkeep + 1, int(band_hz * 2 * nkeep * dt) + 1)                # rfft bins of 2 nkeep samples
    nk_max = _nk_max(fk, model._crust, zs_lev, zr_lev, dmax)              # wavenumbers of the Bessel table
    return dict(n_receivers=nsta, n_sources=nsrc, n_levels=n_levels, n_candidates=n_candidates, jtop=jtop,
                ntout=nkeep, nk_max=nk_max, nout=len(np.arange(tmin, tmax, dt)), nf=nf, n_ruptures=n_ruptures,
                dt=dt, nfft=nfft, band_hz=band_hz)


# --------------------------------------------------------------------- plan
def plan(problem, resources, policy):
    """The plan: a dict with 'stage1', 'stage2', 'writer', the process layout and the inputs.

    Rules: Stage 1 calls_max = all candidates of a level when a core call of that many
    distances (gf_database.core_memory: spectra, traces, Bessel table and the chunk
    matrices of every OpenMP thread) fits in half the memory per process; OpenMP threads = logical cores / processes per
    machine. Stage 2 backend = gpu when a GPU is present, allowed and U (receivers x 3 x nf
    x 8 B) fits in GPU_U_FRACTION of its memory, else cpu; scheme = the policy's when it
    names one, else freq when the GPU is used or the spectra of one rupture per process
    (receivers per process x 3 x nf x 8 B) fit in half its memory, else time; complex64
    unless the policy says otherwise. Receivers are owned by process (all sources per
    process); one block when U per process fits in half its memory, else blocks of
    receivers (the time path blocks on its output buffers instead). Writer on rank 0,
    partial files allowed with more than one machine. Ruptures per pass = min(requested,
    budget / U per process), 1 on the GPU.
    """
    procs_per_node = policy["procs_per_node"] or resources["procs_per_node"]
    nodes = resources["nodes"]
    procs = procs_per_node * nodes if policy["procs_per_node"] else resources["procs"]
    mem_node = policy["mem_gb"] * GB if policy["mem_gb"] else resources["mem_node_bytes"]
    mem_proc = mem_node / procs_per_node
    budget = mem_proc / 2                      # the other half: node spectra cache and the process itself
    threads = policy["threads"] or max(1, resources["cores_logical"] // procs_per_node)

    from shakermaker.gf_database import core_memory
    per_distance, fixed = core_memory(problem["jtop"], problem["ntout"], problem["nfft"], problem["nk_max"], threads)
    calls_max = int(max(1, min(problem["n_candidates"], (budget - fixed) // per_distance)))
    stage1 = dict(calls_max=calls_max, threads=threads, one_call_per_level=calls_max >= problem["n_candidates"],
                  call_bytes=calls_max * per_distance + fixed)

    item = 8 if policy["precision"] == "complex64" else 16
    u_bytes = problem["n_receivers"] * 3 * problem["nf"] * item
    gpu = resources["gpu"] if policy["device"] != "cpu" else None
    if policy["device"] == "gpu" and gpu is None:
        raise ValueError(f"policy asks for the GPU but none is usable ({resources['sources']['gpu']})")
    # ranks sharing one device divide its memory between them; this process's own count
    # of visible devices is the only information available here (no cross-rank gather --
    # detect_resources() runs once per rank), so processes-per-node / devices-per-node
    # is an estimate, not a guarantee the launcher actually spreads ranks evenly over them.
    ranks_per_gpu = max(1, procs_per_node // max(1, gpu["count"])) if gpu else 1
    if gpu is None:
        backend, why = "cpu", resources["sources"]["gpu"]
    elif u_bytes > GPU_U_FRACTION * gpu["mem_bytes"] / ranks_per_gpu:
        backend = "cpu"
        why = (f"U {u_bytes / GB:.1f} GB does not fit in the {gpu['name']} "
               f"({gpu['mem_bytes'] / GB:.0f} GB, ~{ranks_per_gpu} process(es) sharing it)")
    else:
        backend, why = "gpu", gpu["name"]
    receivers_per_proc = -(-problem["n_receivers"] // procs)
    u_proc = receivers_per_proc * 3 * problem["nf"] * item
    # the CPU path of stage2='freq' needs numba (no NumPy fallback exists for its kernel,
    # unlike the time-domain path's); the GPU path doesn't. An explicit request that can't
    # be met raises, like the device='gpu' checks above; auto-selection just skips it.
    from shakermaker.stage2_freq import numba_available
    freq_cpu_ok = backend == "gpu" or numba_available()
    if policy["stage2"] != "auto":
        scheme = policy["stage2"]
        if scheme == "freq" and not freq_cpu_ok:
            raise ValueError("resources stage2='freq' on the CPU needs the optional 'numba' package "
                             "(pip install numba); use stage2='time' or backend='gpu' instead")
    else:
        scheme = "freq" if (backend == "gpu" or u_proc <= budget) and freq_cpu_ok else "time"
    if scheme == "time" and backend == "gpu":
        if policy["device"] == "gpu":
            raise ValueError("policy asks for the GPU with stage2='time'; the GPU backend is frequency only")
        backend, why = "cpu", "the GPU backend is frequency only"
    if backend == "gpu" and policy["precision"] != "complex64":
        if policy["device"] == "gpu":
            raise ValueError("the GPU backend needs precision='complex64'")
        backend, why = "cpu", "the GPU backend is complex64 only"
    run_scheme = scheme if scheme in AVAILABLE_SCHEMES else "time"
    run_backend = backend if backend in AVAILABLE_BACKENDS and run_scheme == scheme else "cpu"
    if run_scheme == "freq":
        blocks = max(1, -(-u_proc // int(budget)))
        receiver_block = -(-receivers_per_proc // blocks)
    else:   # every process holds the output buffer of the block; rank 0 also the reduced copy
        per_receiver = 2 * 3 * (problem["nout"] + 4) * 8
        receiver_block = int(max(1, min(problem["n_receivers"], budget // per_receiver)))
        blocks = -(-problem["n_receivers"] // receiver_block)
    stage2 = dict(backend=run_backend, scheme=run_scheme, decided_backend=backend, decided_scheme=scheme,
                  backend_reason=why, precision=policy["precision"], threads=threads, u_bytes=u_bytes,
                  receivers_per_proc=receivers_per_proc, receiver_block=receiver_block, blocks=blocks,
                  u_proc_bytes=u_proc, checkpoint_fraction=CHECKPOINT_FRACTION,
                  ruptures_per_pass=1 if run_backend == "gpu" else
                  int(max(1, min(problem["n_ruptures"], budget // max(u_proc, 1)))))
    p = dict(stage1=stage1, stage2=stage2, writer=dict(rank=0, partial_files=nodes > 1),
             procs=procs, procs_per_node=procs_per_node, nodes=nodes, mem_proc_bytes=mem_proc,
             problem=problem, resources=resources, policy=policy)
    p["estimate"] = estimate(p)        # kept with the plan: the profiler records it next to the measured time
    return p


def plan_line(p):
    """The one-line summary of a plan."""
    s1, s2 = p["stage1"], p["stage2"]
    stage2 = f"backend={s2['backend']} scheme={s2['scheme']} precision={s2['precision']}"
    if (s2["decided_backend"], s2["decided_scheme"]) != (s2["backend"], s2["scheme"]):
        stage2 += f" (decided {s2['decided_backend']}/{s2['decided_scheme']}, not available)"
    writer = "rank0" + (" + partial files per node" if p["writer"]["partial_files"] else "")
    detected = ", ".join(f"{k}={v}" for k, v in p["resources"]["sources"].items())
    policy = ", ".join(f"{k}={v}" for k, v in p["policy"]["sources"].items() if v != "default") or "defaults"
    return (f"[plan] stage1: calls_max={s1['calls_max']} threads={s1['threads']} | stage2: {stage2} "
            f"procs={p['procs']} threads={s2['threads']} U={s2['u_bytes'] / GB:.2f} GB "
            f"({s2['u_proc_bytes'] / GB:.3f} GB per process and rupture) "
            f"ruptures/pass={s2['ruptures_per_pass']} of {p['problem']['n_ruptures']} "
            f"block={s2['receiver_block']} x {s2['blocks']} | writer: {writer} | "
            f"sources: detected({detected}) policy({policy})")


def estimate(p):
    """Time estimate (s) of both stages from the cost-model constants, scaled by window, band and
    measured bandwidth. A lower bound: node reads and writing are not included."""
    pb, s1, s2 = p["problem"], p["stage1"], p["stage2"]
    bandwidth = p["resources"]["bandwidth_gbs"] or REF_BANDWIDTH_GBS
    factor = REF_BANDWIDTH_GBS / bandwidth
    scale1 = (pb["nfft"] * pb["dt"] / REF_WINDOW_S) * (pb["band_hz"] / REF_BAND_HZ) ** 2
    calls_per_level = -(-pb["n_candidates"] // s1["calls_max"])
    level_s = (calls_per_level * STAGE1_CALL_S + pb["n_candidates"] * STAGE1_DISTANCE_S) * scale1 / s1["threads"]
    workers = max(1, p["procs"] - 1) if p["procs"] > 1 else 1
    stage1_s = pb["n_levels"] * level_s / workers * factor
    pairs = pb["n_receivers"] * pb["n_sources"] * pb["n_ruptures"]
    if s2["scheme"] == "freq" and s2["backend"] == "gpu":
        k, n, units = STAGE2_FREQ_GPU_S, pb["nf"], p["resources"]["gpu"]["count"] * p["nodes"]
    elif s2["scheme"] == "freq":
        k, n, units = STAGE2_FREQ_CPU_S, pb["nf"], p["procs"] * s2["threads"]
    else:
        k, n, units = STAGE2_TIME_S, pb["nout"], p["procs"]
    stage2_s = pairs * k * n / units * factor
    return dict(stage1_s=stage1_s, stage2_s=stage2_s, calls_per_level=calls_per_level, pairs=pairs,
                bandwidth_gbs=bandwidth, bandwidth_factor=factor)


def estimate_line(p):
    """The one-line time estimate printed with dry_run."""
    e, pb = estimate(p), p["problem"]
    return (f"[plan] estimate: stage1 ~ {e['stage1_s'] / 3600:.2f} h ({pb['n_levels']} levels, "
            f"{e['calls_per_level']} call(s) of {p['stage1']['calls_max']} distances each) | "
            f"stage2 ~ {e['stage2_s'] / 3600:.2f} h ({e['pairs']:.3g} pairs, {p['stage2']['scheme']} on "
            f"{p['stage2']['backend']}) | bandwidth {e['bandwidth_gbs']:.1f} GB/s (factor {e['bandwidth_factor']:.2f})")


def plan_run_inter(model, fk, tmin, tmax, dh_min, dh0, order=3, delta_v_rec=1e-5, resources=None,
                   dry_run=False, show=True, n_ruptures=1):
    """Policy, detection, plan; rank 0 prints the plan line (and the estimate with dry_run)
    and every rank returns the same plan dict.

    plan() runs on rank 0 alone, not on every rank: resources are detected per-process above,
    so a plan computed independently on each rank could legitimately differ across heterogeneous
    nodes, which bcast from a single rank avoids. But that means a bad policy (e.g. device='gpu'
    with no usable GPU) raises on rank 0 only; every other rank is already waiting in the bcast
    below and would hang forever if rank 0's exception were left to propagate before reaching it.
    So rank 0 catches it and the bcast carries the failure (or lack of one) to every rank, which
    then raises together instead of some ranks hanging.
    """
    from shakermaker import shakermaker as smod
    policy = read_policy(resources)
    detected = detect_resources(policy["device"])
    p, error = None, None
    if smod.rank == 0:
        try:
            p = plan(problem_of(model, fk, tmin, tmax, dh_min, dh0, order, delta_v_rec, n_ruptures), detected, policy)
            if show or dry_run:
                print(plan_line(p), flush=True)
            if dry_run:
                print(estimate_line(p), flush=True)
        except Exception as exc:
            error = str(exc)
    if smod.use_mpi and smod.nprocs > 1:
        p, error = smod.comm.bcast((p, error), root=0)
    if error is not None:
        raise RuntimeError(f"run_inter planning failed on rank 0: {error}")
    return p
