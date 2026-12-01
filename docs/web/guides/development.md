# Development on Linux

How to build a throw-away development environment, run the whole acceptance
suite with one command, recompile the Fortran core and work in a git worktree.
The environment never modifies an installed venv such as a shared production venv.

## The environment

`tools/dev/linux_env.sh <worktree> <venv>` creates a git worktree (branch named
after the worktree directory, from `master`) and a venv of its own (Python 3.10 by
default, 3.12 also tested), with nothing borrowed from another environment:

```bash
tools/dev/linux_env.sh ~/wt/my-change ~/wt/venv-my-change
source ~/wt/venv-my-change/bin/activate
```

What it does, and what you can override with environment variables:

| Step | Detail | Override |
|---|---|---|
| Python | 3.10.12 from mise (e.g. `PY=$(uv python find 3.12)` for 3.12) | `PY` |
| venv | `pip install -r requirements-dev.txt`: numpy 2.2.6, scipy, h5py, numba, mpi4py, meson, ninja, pytest, ... | |
| `00_shakermaker_dev.pth` | the worktree comes first on `sys.path` | |
| compiled modules | `core.*.so` and `ffsp/ffsp_core.*.so` built in the worktree against the venv's numpy (`setup.py build_ext --inplace`, a few seconds) | |
| main checkout | source of `master` for a new worktree | `MAIN` |

It is idempotent and
ends by printing `shakermaker.__file__`, the numpy that runs and the numpy each
extension was built with, and whether `core.subgreen` and `mpi4py` import. Several
Python versions can share a worktree: the `.so` names carry the version
(`cpython-310`, `cpython-312`).

!!! note
    The extension module is `shakermaker/core.cpython-310-x86_64-linux-gnu.so`, at
    package level. `shakermaker/core/` is the directory of Fortran sources, and a
    `.so` copied into it is not found.

## Acceptance run

With the venv active, from the worktree:

```bash
tools/dev/accept.sh        # 4 MPI ranks; tools/dev/accept.sh 8 for another count
tools/dev/accept.sh --validation        # also the fast validation cases (guides/validation.md)
```

It sets `OMP_NUM_THREADS=1`, `HDF5_USE_FILE_LOCKING=FALSE` and
`SHAKERMAKER_NO_BANNER=1` and `MPLBACKEND=Agg` (otherwise a script that calls
`plt.show()`, such as `examples/01_crustmodel/crust1_sites.py`, hangs the smoke run on a
desktop session) and runs, in order:

1. `python -m pytest tests -q`
2. `$SM_MPIRUN -n 4 python <file>` (default `mpirun --oversubscribe`) for every `tests/*/mpi_*.py`, and
   `tests/engine/mpi_engine_contract.py` once more with `-n 5` (it has a path that only
   runs with 5 ranks)
3. `python examples/run_all_smoke.py --pytest --mpi 4`

It prints one `PASS`/`FAIL` line per item and a final summary, and exits non-zero
if anything failed. The log of every item is kept in a temporary directory whose
path is printed on failure.

## Recompiling the Fortran extensions

Needed when something under `shakermaker/core/` or `shakermaker/ffsp/` changes, or
after the venv's numpy changed:

```bash
~/wt/venv-my-change/bin/python setup.py build_ext --inplace && rm -rf build
```

It rebuilds both `core` and `ffsp_core` (f2py meson backend, a few seconds). If a
tool is missing it stops before building with one line, for example
`setup.py: 'meson' not found on PATH ...`, and a failed build keeps the previous
`.so` files. The new `.so` files stay in the worktree (they are ignored by git).
At import, ShakerMaker compares the numpy each extension was built with
(`core.__version__`) with the running one and raises
`ImportError: shakermaker.core was built with numpy X, the running numpy is Y; rebuild it ...`
on a mismatch of the major version.

## Windows from Git Bash

`tools/dev/accept.sh` runs on Windows too: under Git Bash (`uname` MINGW/MSYS) the MPI
launcher defaults to `mpiexec` (Intel MPI has no `mpirun` and rejects
`--oversubscribe`; it needs `I_MPI_ROOT`, set by `setvars.bat`, or
`export I_MPI_ROOT="/c/Program Files (x86)/Intel/oneAPI/mpi/latest"`). Any launcher can be set with `SM_MPIRUN`, which
`examples/run_all_smoke.py` also reads. `SM_PERF_JSON` works on Windows (the JSON has
no `maxrss_mb`, the `resource` module does not exist there) and `SM_NODE_MONITOR` is
ignored (its sampler reads `/proc`).

## A cluster

`tools/dev/cluster_env.sh <repo> <venv>`, run on the login node (internet; the
compute nodes may have none), makes a test venv from `requirements-dev.txt` with mpi4py
compiled against the cluster MPI (`pip install --no-binary mpi4py`), builds both
extensions in `<repo>` and prints the versions. Jobs then only need
`source <venv>/bin/activate` and, when the nodes need extra libraries (for example those of a newer distribution),
`LIB_STACK=<dir>` makes the script print the `LD_LIBRARY_PATH` line to use (its `lib/` directory). Never point it at the production venv.

## Working in a worktree

* Develop in the worktree, not in the main checkout; the main checkout keeps
  `master` and the reference `.so` files.
* One commit per file, `type(area): description`, title of 72 characters or fewer.
* Before finishing, `git diff --stat master..HEAD` must list only the files of
  the change (no `.so`, `build/`, notebooks or `_output/`).
* Remove a finished worktree with `git worktree remove ~/wt/my-change` and delete
  its venv directory.

## Windows build configuration

The Windows scripts read `shakermaker.cfg` and, on top of it, an optional
`shakermaker.local.cfg` next to it. The local file is ignored by git: put machine
specific values (for example `SHAKERMAKER_SOURCE`) there and the tracked template
stays unmodified.
