"""GPU backend of the frequency-domain Stage 2 (stage2='freq', backend='gpu').

Skipped without cupy or without a CUDA device. With one: on the model of
test_stage2_freq (331 receivers, 16 sources, 12.5 Hz) the GPU sum must equal the CPU sum (both complex64) within 1e-6 of
the peak in velocity and acceleration, low-passed at 1.4 freq_cut; a 2-rank MPI run of
the GPU backend (tests/engine/mpi_stage2_freq_gpu.py) must equal one rank; and the
backend must refuse clearly when it cannot run."""

import os
import shutil
import subprocess
import sys

import pytest

from tests.engine.run_inter_common import _Capture
from tests.engine.test_stage2_freq import RUN, _dif, _model, _traces

cupy = pytest.importorskip("cupy")
try:
    N_DEVICES = cupy.cuda.runtime.getDeviceCount()
except Exception:                               # driver absent, no device visible
    N_DEVICES = 0
pytestmark = pytest.mark.skipif(N_DEVICES == 0, reason="no CUDA device")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    db = str(tmp_path_factory.mktemp("box") / "gf")
    out = {"db": db}
    _model().run_inter(stage=1, h5_database_name=db, **RUN)
    for name, kw in {"cpu": dict(backend='cpu'), "gpu": dict(backend='gpu')}.items():     # explicit: the plan picks the GPU when it can
        w = _Capture(db + "_out")
        _model().run_inter(stage=2, h5_database_name=db, writer=w, stage2='freq', **kw, **RUN)
        out[name] = _traces(w.data)
        out[name + "_t"] = {i: v[3] for i, v in w.data.items()}
    return out


def test_gpu_equals_cpu(runs):
    assert _dif(runs["gpu"], runs["cpu"]) <= 1e-6
    assert _dif(runs["gpu"], runs["cpu"], acc=True) <= 1e-6
    for i, t in runs["gpu_t"].items():
        assert (t == runs["cpu_t"][i]).all()


def test_gpu_ran_on_the_device(runs):
    from shakermaker.stage2_freq import stage2_freq
    core = {k: RUN[k] for k in ("dt", "nfft", "tb", "tmin", "tmax")}
    counters = {}
    for backend in ("cpu", "gpu"):
        m = _model()
        m._crust.depth_tol = 1e-6                    # what run_inter sets while it runs
        counters[backend] = stage2_freq(m, runs["db"], backend=backend, showProgress=False, **core)
    assert counters["gpu"]["kernel"] > 0.0 and counters["gpu"]["device_mb"] > 0.0
    assert "kernel" not in counters["cpu"]


def test_gpu_needs_complex64(runs):
    # the planner runs on rank 0 and re-raises its error on every rank as RuntimeError
    with pytest.raises(RuntimeError, match="complex64"):
        _model().run_inter(stage=2, h5_database_name=runs["db"], stage2='freq', backend='gpu',
                           precision='complex128', **RUN)


def test_gpu_refuses_without_memory(runs, monkeypatch):
    from shakermaker import stage2_freq
    monkeypatch.setattr(stage2_freq, "GPU_IRFFT_BYTES", 2**50)        # more than any device has
    with pytest.raises(RuntimeError, match="needed on the device"):
        _model().run_inter(stage=2, h5_database_name=runs["db"], stage2='freq', backend='gpu', **RUN)


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="no mpirun")
def test_two_ranks_equal_one_rank(runs):
    env = dict(os.environ, OMP_NUM_THREADS="1", HDF5_USE_FILE_LOCKING="FALSE", SHAKERMAKER_NO_BANNER="1")
    cmd = ["mpirun", "--oversubscribe", "-n", "2", sys.executable, "-m", "tests.engine.mpi_stage2_freq_gpu",
           runs["db"]]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    assert "MPI_STAGE2_FREQ_GPU_PASS" in res.stdout, res.stdout[-2000:] + res.stderr[-2000:]
