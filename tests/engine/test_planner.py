"""Resource planner (shakermaker/planner.py) with simulated resources: no hardware probing.

Five machines are described by hand (PC without GPU, PC with a 6 GB GPU, Slurm node of
16 cores and 58 GB without GPUs in the job, the same PC with SM_DEVICE=cpu, HTCondor slot
of 8 GB) and the plan of each is checked against the rules of the planner; the policy
precedence is checked with a toml file above the environment; one real dry_run on the
small tensor model must print the plan line and compute nothing."""

import importlib.util
import os
import sys

import numpy as np
import pytest

from shakermaker import planner
from shakermaker.run_inter_tensor import CORE_CHUNK_BYTES, _jtop, calls_max_from_memory, core_memory
from tests.engine.run_inter_common import ENV, _model
from tests.engine.test_run_inter_tensor import FK

GB = planner.GB
# a DRM box of 8 179 receivers under 4 096 subfaults, 25 Hz band, 65.5 s window at 0.0025 s
BOX = dict(n_receivers=8179, n_sources=4096, n_levels=1792, n_candidates=465, jtop=7168, ntout=28480, nk_max=8000,
           nout=26200, nf=6230, n_ruptures=1, dt=0.0025, nfft=65536, band_hz=43.75)
POLICY_ENV = tuple(planner.ENV_POLICY.values())
REAL_READ_TOML = planner._read_toml


def _resources(cores, mem_gb, gpu=None, procs=1, nodes=1, scheduler="none", gpu_source="cupy not installed"):
    return dict(procs=procs * nodes, procs_per_node=procs, nodes=nodes, cores_logical=cores,
                cores_physical=cores // 2, scheduler=scheduler, mem_node_bytes=mem_gb * GB, bandwidth_gbs=20.0,
                gpu=gpu, sources=dict(procs="simulated", cores="simulated", scheduler="simulated",
                                      memory="simulated", bandwidth="simulated",
                                      gpu="simulated" if gpu else gpu_source))


def _gpu(mem_gb, name="simulated gpu"):
    return dict(count=1, name=name, mem_bytes=mem_gb * GB, mem_free_bytes=mem_gb * GB, bandwidth_gbs=200.0)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in POLICY_ENV + ENV + ("SLURM_JOB_ID", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "CUDA_VISIBLE_DEVICES",
                                 "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "_CONDOR_MACHINE_AD", "PBS_JOBID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(planner, "_read_toml", lambda path: {})     # no user or cwd toml in these tests


def test_pc_eight_cores_no_gpu():
    p = planner.plan(BOX, _resources(8, 16.0), planner.read_policy())
    assert p["stage1"]["threads"] == 8 and p["stage2"]["threads"] == 8
    # a level call (465 distances, core_memory: 1.3 GB with the chunk matrices of 8 threads) fits in half of 16 GB
    assert p["stage1"]["calls_max"] == 465 and p["stage1"]["one_call_per_level"]
    # U of one rupture per process, 8179 x 3 x 6230 x 8 B = 1.2 GB, fits in half of 16 GB: frequency
    assert (p["stage2"]["decided_backend"], p["stage2"]["decided_scheme"]) == ("cpu", "freq")
    assert (p["stage2"]["backend"], p["stage2"]["scheme"]) == ("cpu", "freq")
    assert p["stage2"]["precision"] == "complex64"
    assert p["stage2"]["u_bytes"] == p["stage2"]["u_proc_bytes"] == 8179 * 3 * 6230 * 8
    assert p["stage2"]["receiver_block"] == 8179 and p["stage2"]["blocks"] == 1
    assert p["stage2"]["checkpoint_fraction"] == 0.05 and p["stage2"]["ruptures_per_pass"] == 1
    assert p["writer"] == dict(rank=0, partial_files=False)
    line = planner.plan_line(p)
    assert line.startswith("[plan] stage1: calls_max=465 threads=8 | stage2: backend=cpu scheme=freq "
                           "precision=complex64 procs=1")
    assert "ruptures/pass=1 of 1" in line and "GB per process and rupture" in line
    assert "policy(defaults)" in line and "gpu=cupy not installed" in line


def test_pc_with_six_gb_gpu():
    res = _resources(8, 16.0, gpu=_gpu(6.0))
    p = planner.plan(BOX, res, planner.read_policy())
    # U = 8179 x 3 x 6230 x 8 B = 1.2 GB fits in 75 % of 6 GB: GPU in frequency
    assert (p["stage2"]["decided_backend"], p["stage2"]["decided_scheme"]) == ("gpu", "freq")
    assert (p["stage2"]["backend"], p["stage2"]["scheme"]) == ("gpu", "freq")
    assert "not available" not in planner.plan_line(p)
    big = dict(BOX, n_receivers=40000)                       # U = 6 GB: not on the card, but in half of 16 GB
    p = planner.plan(big, res, planner.read_policy())
    assert (p["stage2"]["decided_backend"], p["stage2"]["decided_scheme"]) == ("cpu", "freq")
    assert "does not fit" in p["stage2"]["backend_reason"]
    # the policy may forbid the GPU, and may demand it
    p = planner.plan(BOX, res, planner.read_policy(dict(device="cpu")))
    assert p["stage2"]["decided_backend"] == "cpu"
    with pytest.raises(ValueError):
        planner.plan(BOX, _resources(8, 16.0), planner.read_policy(dict(device="gpu")))


def test_slurm_node_without_gpus(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "10765")
    monkeypatch.setenv("SLURM_JOB_GPUS", "")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(58 * 1024))
    monkeypatch.setattr(planner, "available_memory", lambda: (None, None))
    monkeypatch.setattr(planner, "cgroup_memory_limit", lambda: None)
    real_find_spec = importlib.util.find_spec
    asked = []

    def fake_cupy(name, *args):
        if name == "cupy":
            asked.append(name)
            return object()
        return real_find_spec(name, *args)
    monkeypatch.setattr(importlib.util, "find_spec", fake_cupy)
    assert planner.detect_scheduler() == ("slurm", "SLURM_JOB_ID")
    mem, source = planner.detect_node_memory()
    assert mem == 58 * 1024 * 2**20 and source == "SLURM_MEM_PER_NODE"
    gpu, source = planner.detect_gpu("auto", "slurm")
    assert gpu is None and source == "slurm job without gpus" and asked == []      # cupy never looked up
    res = _resources(32, mem / GB, procs=16, scheduler="slurm", gpu_source=source)
    p = planner.plan(BOX, res, planner.read_policy())
    assert p["procs"] == 16 and p["stage1"]["threads"] == 2 and p["mem_proc_bytes"] == pytest.approx(mem / 16)
    assert p["stage1"]["calls_max"] == 465                      # 1.3 GB per level call fits in half of 3.8 GB
    assert (p["stage2"]["backend"], p["stage2"]["scheme"]) == ("cpu", "freq")
    assert p["stage2"]["receivers_per_proc"] == -(-8179 // 16)
    # with 16 GB for the node (1 GB per process) a level call does not fit: fewer distances per call
    p = planner.plan(BOX, res, planner.read_policy(dict(mem_gb=16)))
    assert 1 < p["stage1"]["calls_max"] < 465 and not p["stage1"]["one_call_per_level"]
    per, fixed = core_memory(7168, 28480, 65536, 8000, p["stage1"]["threads"])
    assert p["stage1"]["call_bytes"] <= p["mem_proc_bytes"] / 2 < (p["stage1"]["calls_max"] + 1) * per + fixed
    p = planner.plan(BOX, _resources(32, mem / GB, procs=16, nodes=2, scheduler="slurm"), planner.read_policy())
    assert p["procs"] == 32 and p["writer"]["partial_files"]


def test_sm_device_cpu_never_imports_cupy(monkeypatch):
    monkeypatch.setenv("SM_DEVICE", "cpu")
    real_find_spec = importlib.util.find_spec

    def guarded(name, *args):
        assert name != "cupy", "find_spec('cupy') called with SM_DEVICE=cpu"
        return real_find_spec(name, *args)
    monkeypatch.setattr(importlib.util, "find_spec", guarded)
    sys.modules.pop("cupy", None)
    policy = planner.read_policy()
    assert policy["device"] == "cpu" and policy["sources"]["device"] == "SM_DEVICE"
    assert planner.detect_gpu(policy["device"], "none") == (None, "policy device=cpu")
    assert "cupy" not in sys.modules
    p = planner.plan(BOX, _resources(8, 16.0, gpu=_gpu(6.0)), policy)      # a GPU present is still ignored
    assert p["stage2"]["decided_backend"] == "cpu" and p["stage2"]["backend_reason"] == "simulated"
    assert "policy(device=SM_DEVICE)" in planner.plan_line(p)


def test_htcondor_slot(monkeypatch, tmp_path):
    ad = tmp_path / "machine.ad"
    ad.write_text('Name = "slot1@node"\nMemory = 8192\nCpus = 8\n')
    monkeypatch.setenv("_CONDOR_MACHINE_AD", str(ad))
    monkeypatch.setattr(planner, "available_memory", lambda: (64 * GB, "simulated"))
    monkeypatch.setattr(planner, "cgroup_memory_limit", lambda: None)
    assert planner.detect_scheduler() == ("htcondor", "_CONDOR_*")
    mem, source = planner.detect_node_memory()
    assert mem == 8192 * 2**20 and source == "_CONDOR_MACHINE_AD"
    p = planner.plan(BOX, _resources(8, mem / GB, scheduler="htcondor"), planner.read_policy())
    assert p["stage1"]["threads"] == 8 and p["stage1"]["calls_max"] == 465
    assert p["stage2"]["scheme"] == "freq" and p["stage2"]["blocks"] == 1


def test_toml_overrides_env(monkeypatch, tmp_path):
    monkeypatch.setattr(planner, "_read_toml", REAL_READ_TOML)
    monkeypatch.setenv("SM_DEVICE", "gpu")
    monkeypatch.setenv("SM_THREADS", "4")
    monkeypatch.setenv("SM_STAGE2", "freq")
    toml = tmp_path / "shakermaker.toml"
    toml.write_text('[resources]\ndevice = "cpu"\nmem_gb = 12\n')
    monkeypatch.setenv("HOME", str(tmp_path / "nohome"))
    policy = planner.read_policy(cwd=str(tmp_path))
    assert policy["device"] == "cpu" and policy["sources"]["device"] == str(toml)
    assert policy["mem_gb"] == 12.0 and policy["sources"]["mem_gb"] == str(toml)
    assert policy["threads"] == 4 and policy["sources"]["threads"] == "SM_THREADS"
    assert policy["stage2"] == "freq" and policy["sources"]["stage2"] == "SM_STAGE2"
    policy = planner.read_policy(dict(threads=2, stage2="time"), cwd=str(tmp_path))      # argument above all
    assert policy["threads"] == 2 and policy["sources"]["threads"] == "argument" and policy["stage2"] == "time"
    with pytest.raises(ValueError):
        planner.read_policy(dict(stage2="gpu"))
    with pytest.raises(ValueError):
        planner.read_policy(dict(cores=8))
    policy = planner.read_policy(dict(device="auto", threads=2, stage2="freq", mem_gb=4))
    p = planner.plan(BOX, _resources(8, 16.0), policy)
    assert p["stage1"]["threads"] == 2 and p["mem_proc_bytes"] == 4 * GB
    assert (p["stage2"]["decided_scheme"], p["stage2"]["scheme"]) == ("freq", "freq")


def test_estimate_scales_with_window_and_band():
    p = planner.plan(BOX, _resources(8, 16.0), planner.read_policy())
    e = planner.estimate(p)
    assert e["stage1_s"] > 0 and e["stage2_s"] > 0 and e["bandwidth_factor"] == 1.0
    e_narrow = planner.estimate(planner.plan(dict(BOX, band_hz=43.75 / 2), _resources(8, 16.0), planner.read_policy()))
    assert e_narrow["stage1_s"] == pytest.approx(e["stage1_s"] / 4)
    slow = _resources(8, 16.0)
    slow["bandwidth_gbs"] = 10.0
    e_slow = planner.estimate(planner.plan(BOX, slow, planner.read_policy()))
    assert e_slow["stage2_s"] == pytest.approx(2 * e["stage2_s"])
    assert "[plan] estimate: stage1 ~" in planner.estimate_line(p)


def test_dry_run_prints_plan_and_computes_nothing(tmp_path, capsys):
    db = str(tmp_path / "gf")
    p = _model().run_inter(stage='all', h5_database_name=db, scheme='tensor', showProgress=False, tmin=0.0,
                           tmax=2.0, dry_run=True, resources=dict(threads=3), **FK)
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.startswith("[plan]")]
    assert len(lines) == 2 and lines[0].startswith("[plan] stage1:") and lines[1].startswith("[plan] estimate:")
    assert "threads=3" in lines[0] and "policy(threads=argument)" in lines[0]
    assert os.listdir(tmp_path) == []                                 # no database, nothing written
    assert p["problem"]["n_receivers"] == 137 and p["problem"]["n_sources"] == 12
    assert p["stage1"]["calls_max"] >= p["problem"]["n_candidates"]
    assert p["resources"]["procs"] == 1 and p["resources"]["bandwidth_gbs"] > 0
    assert p["stage2"]["receiver_block"] == 137 and p["stage2"]["scheme"] == "freq"
    assert np.isfinite(planner.estimate(p)["stage1_s"])


def test_freq_only_when_the_spectra_fit():
    tight = planner.plan(BOX, _resources(8, 2.0), planner.read_policy())       # 1.2 GB > half of 2 GB
    assert (tight["stage2"]["scheme"], tight["stage2"]["backend"]) == ("time", "cpu")
    forced = planner.plan(BOX, _resources(8, 2.0), planner.read_policy(dict(stage2="freq")))
    assert forced["stage2"]["scheme"] == "freq" and forced["stage2"]["blocks"] > 1    # stage2_freq refuses blocks
    many = dict(BOX, n_ruptures=24)
    p = planner.plan(many, _resources(8, 16.0), planner.read_policy())
    assert p["stage2"]["ruptures_per_pass"] == int(8 * GB // (8179 * 3 * 6230 * 8)) == 6
    assert "ruptures/pass=6 of 24" in planner.plan_line(p)
    p = planner.plan(many, _resources(8, 16.0, gpu=_gpu(6.0)), planner.read_policy())
    assert p["stage2"]["backend"] == "gpu" and p["stage2"]["ruptures_per_pass"] == 1


def test_gpu_constraints():
    res = _resources(8, 16.0, gpu=_gpu(6.0))
    p = planner.plan(BOX, res, planner.read_policy(dict(precision="complex128")))
    assert p["stage2"]["backend"] == "cpu" and "complex64" in p["stage2"]["backend_reason"]
    p = planner.plan(BOX, res, planner.read_policy(dict(stage2="time")))
    assert (p["stage2"]["scheme"], p["stage2"]["backend"]) == ("time", "cpu")
    for bad in (dict(device="gpu", precision="complex128"), dict(device="gpu", stage2="time")):
        with pytest.raises(ValueError):
            planner.plan(BOX, res, planner.read_policy(bad))


def test_run_inter_arguments_over_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SM_STAGE2", "time")
    kw = dict(stage='all', h5_database_name=str(tmp_path / "gf"), showProgress=False, tmin=0.0, tmax=2.0,
              dry_run=True, **FK)
    p = _model().run_inter(**kw)
    assert p["stage2"]["scheme"] == "time" and p["policy"]["sources"]["stage2"] == "SM_STAGE2"
    p = _model().run_inter(stage2='freq', **kw)
    assert p["stage2"]["scheme"] == "freq" and p["policy"]["sources"]["stage2"] == "argument"
    p = _model().run_inter(backend='cpu', precision='complex128', **kw)
    assert p["policy"]["sources"]["device"] == "argument" and p["stage2"]["precision"] == "complex128"
    p = _model().run_inter(resume=True, **kw)                 # resume means the frequency Stage 2
    assert p["stage2"]["scheme"] == "freq"
    monkeypatch.delenv("SM_STAGE2")
    assert _model().run_inter(**kw)["stage2"]["scheme"] == "freq"       # nothing set: the spectra fit
    assert os.listdir(tmp_path) == []


def test_core_memory_counts_the_five_factor_table_and_the_thread_matrices():
    per1, fixed1 = core_memory(7168, 28480, 65536, 8000, threads=1)
    per8, fixed8 = core_memory(7168, 28480, 65536, 8000, threads=8)
    assert per1 == 9 * (7168 * 8 + 2 * 28480 * 4) + 20 * 8000 + 88
    assert fixed8 - fixed1 == 7 * CORE_CHUNK_BYTES and per8 - per1 == 7 * 88
    # a wavenumber count whose single frequency exceeds the chunk budget: 88 bytes per wavenumber per thread
    big = 400000
    assert core_memory(1024, 2048, 4096, big, threads=4)[1] == 3 * 2 * 4096 * 4 + 4 * 88 * big


def test_calls_max_from_memory_stays_within_half_the_memory(monkeypatch):
    import types
    psutil = types.SimpleNamespace(virtual_memory=lambda: types.SimpleNamespace(available=8 * GB))
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    fk = dict(dt=0.0025, nfft=65536, freq_cut=31.25)
    for nk_max, ranks, threads in ((8000, 1, 1), (8000, 4, 8), (400000, 2, 16)):
        nx = calls_max_from_memory(fk, 28480, nk_max, ranks, threads)
        per, fixed = core_memory(_jtop(fk), 28480, 65536, nk_max, threads)
        budget = 0.5 * 8 * GB / ranks
        assert nx * per + fixed <= budget < (nx + 1) * per + fixed
    assert calls_max_from_memory(fk, 28480, 8000, 1, 1) > calls_max_from_memory(fk, 28480, 8000, 1, 32)
