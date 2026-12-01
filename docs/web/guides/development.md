# Development on Linux

How to build a throw-away development environment, run the whole acceptance
suite with one command, recompile the Fortran core and work in a git worktree.
The environment never modifies an installed venv such as `clark_kent`.

## The environment

`tools/dev/linux_env.sh <worktree> <venv>` creates a git worktree (branch named
after the worktree directory, from `master`) and a Python 3.10 venv:

```bash
tools/dev/linux_env.sh ~/wt/my-change ~/wt/venv-my-change
source ~/wt/venv-my-change/bin/activate
```

What it does, and what you can override with environment variables:

| Step | Detail | Override |
|---|---|---|
| Python | 3.10 from mise, same as `clark_kent` | `PY` |
| venv | `mpi4py`, `psutil`, `pytest` installed in it | |
| `00_shakermaker_dev.pth` | the worktree comes first on `sys.path` | |
| `zz_clark_kent.pth` | numpy, scipy, h5py, numba, hdf5plugin come from `clark_kent`'s site-packages | `CLARK_SP` |
| compiled modules | `core.*.so` and `ffsp/ffsp_core.*.so` copied from the main checkout when missing | `MAIN` |

It is idempotent and ends by printing `shakermaker.__file__` and whether
`core.subgreen` and `mpi4py` import.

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
2. `mpirun --oversubscribe -n 4 python <file>` for every `tests/*/mpi_*.py`, and
   `tests/engine/mpi_engine_contract.py` once more with `-n 5` (it has a path that only
   runs with 5 ranks)
3. `python examples/run_all_smoke.py --pytest --mpi 4`

It prints one `PASS`/`FAIL` line per item and a final summary, and exits non-zero
if anything failed. The log of every item is kept in a temporary directory whose
path is printed on failure.

## Recompiling the Fortran core

Only needed when something under `shakermaker/core/` changes:

```bash
SETUPTOOLS_USE_DISTUTILS=stdlib \
CPATH=~/.local/share/mise/installs/python/3.10.12/include/python3.10 \
~/wt/venv-my-change/bin/python setup.py build_ext --inplace && rm -rf build
```

The core is rebuilt correctly, but on this PC the build then fails at the FFSP step
(no `meson`) and deletes `shakermaker/ffsp/ffsp_core.*.so`. Restore it from the main
checkout by running `tools/dev/linux_env.sh <worktree> <venv>` again (it copies any
missing `.so` and never overwrites an existing one), or run `pip install meson` in the
venv before the build so that FFSP compiles too. The new `.so` files stay in the
worktree (they are ignored by git).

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
