# Run every example .py as a smoke test and report PASS / SKIP / FAIL.
#
#   python run_all_smoke.py                 # examples, without 13_shakermaker_sw4
#   python run_all_smoke.py --full          # also 13_shakermaker_sw4 (slow, under MPI: --np, default 6)
#   python run_all_smoke.py --pytest        # also the unit tests in tests/
#   python run_all_smoke.py --mpi 4         # also every MPI test in tests/*/mpi_*.py
#   python run_all_smoke.py --timeout 1800  # per-script limit in seconds (default 1800)
#
# Skipped always: notebooks and generated "_*" folders. An example that prints a line starting with
# "SKIP" and exits 0 counts as SKIP.
# --mpi and --full need `mpirun` on PATH (or the launcher in SM_MPIRUN, e.g. srun inside a Slurm
# job); use one node's worth of ranks or fewer.

import glob
import os
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
SKIP_DIRS = {"notebooks"}
# Long runs, only with --full and under MPI: 13_shakermaker_sw4 (nfft 32768, 200 core calls,
# 40 min to 6 h on one process). 12_validation (LOH.1, LOH.3, ~30 s) and 17_sw4_reference
# (stored SW4 solutions, ~30 s) run by default: they compare against independent solutions.
SLOW_DIRS = {"13_shakermaker_sw4"}


def collect(full):
    scripts = []
    for root, dirs, files in os.walk(HERE):
        # skip helper/notebook dirs and generated output dirs ("_*")
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith("_")]
        rel = os.path.relpath(root, HERE)
        top = rel.split(os.sep)[0]
        if not full and top in SLOW_DIRS:
            continue
        for f in sorted(files):
            if f.endswith(".py") and f != "run_all_smoke.py":
                scripts.append(os.path.join(root, f))
    return sorted(scripts)


def arg_value(name, default):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


def run(cmd, cwd, env, timeout):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env,
                           timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"") + (exc.stderr or b"")
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        return None, out + f"\n[timeout after {timeout} s]"


def main():
    full = "--full" in sys.argv
    timeout = float(arg_value("--timeout", 1800))
    nmpi = int(arg_value("--mpi", 0))
    nslow = int(arg_value("--np", 6))
    # SM_MPIRUN may carry flags, e.g. "mpirun --oversubscribe"
    launcher = shlex.split(os.environ.get("SM_MPIRUN") or shutil.which("mpirun") or shutil.which("mpiexec") or "")
    # Make the repo root importable so examples run from a source checkout
    # without `pip install` (shakermaker resolves to the local package tree).
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    counts = {"PASS": 0, "SKIP": 0, "FAIL": 0}

    def report(name, status, out=""):
        counts[status] += 1
        print(f"{name:60s} {status}", flush=True)
        if status == "FAIL":
            print(out[-2000:], flush=True)

    for s in collect(full):
        rel = os.path.relpath(s, HERE)
        cmd = [sys.executable, s]
        if rel.split(os.sep)[0] in SLOW_DIRS and launcher:
            cmd = launcher + ["-n", str(nslow)] + cmd
            rel += f" (-n {nslow})"
        code, out = run(cmd, os.path.dirname(s), env, timeout)
        # an example that cannot run here (no h5py, no GPU) prints a line "SKIP..." and exits 0
        if code == 0 and any(line.startswith("SKIP") for line in out.splitlines()):
            report(rel, "SKIP")
        elif code == 0:
            report(rel, "PASS")
        elif code is not None and "SKIP" in out:
            report(rel, "SKIP")
        else:
            report(rel, "FAIL", out)

    if "--pytest" in sys.argv:
        code, out = run([sys.executable, "-m", "pytest", "-q", "tests"], REPO_ROOT, env, timeout)
        report("pytest tests/", "PASS" if code == 0 else "FAIL", out)
        if code == 0:
            print(out.strip().splitlines()[-1], flush=True)

    if nmpi:
        contracts = sorted(glob.glob(os.path.join(REPO_ROOT, "tests", "*", "mpi_*.py")))
        for c in contracts:
            name = os.path.relpath(c, REPO_ROOT)
            if not launcher:
                report(name, "SKIP")
                continue
            module = os.path.splitext(name)[0].replace(os.sep, ".")
            code, out = run(launcher + ["-n", str(nmpi), sys.executable, "-m", module],
                            REPO_ROOT, env, timeout)
            # a contract that cannot run here (no GPU) exits 0 with a _SKIP token
            status = "PASS" if code == 0 and "_PASS" in out else "SKIP" if code == 0 and "_SKIP" in out else "FAIL"
            report(f"{name} (mpirun -n {nmpi})", status, out)

    print(f"\n{counts['PASS']} passed, {counts['SKIP']} skipped, {counts['FAIL']} failed")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
