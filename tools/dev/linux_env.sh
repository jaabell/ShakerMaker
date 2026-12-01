#!/usr/bin/env bash
# Throw-away Linux development environment for ShakerMaker.
#
# Usage: tools/dev/linux_env.sh <worktree> <venv>
#
# Creates (or reuses) a git worktree of the ShakerMaker repository and a Python
# venv that sees the worktree first and borrows numpy/scipy/h5py/numba from the
# clark_kent venv, so nothing in clark_kent is modified. Safe to run twice.
#
# Overridable environment variables:
#   PY          Python 3.10 interpreter   (mise 3.10.12)
#   MAIN        main checkout, source of master and of the compiled .so files
#   BRANCH      branch of the worktree    (default: basename of <worktree>)
#   CLARK_SP    site-packages to borrow   (clark_kent)
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: $0 <worktree> <venv>" >&2; exit 2; }
WT=$(realpath -m "$1"); VENV=$(realpath -m "$2")
PY=${PY:-$HOME/.local/share/mise/installs/python/3.10.12/bin/python}
HERE=$(dirname "${BASH_SOURCE[0]}")
MAIN=${MAIN:-$(dirname "$(cd "$HERE" && git rev-parse --path-format=absolute --git-common-dir)")}
BRANCH=${BRANCH:-$(basename "$WT")}
CLARK_SP=${CLARK_SP:-$HOME/clark_kent/lib/python3.10/site-packages}
TAG=cpython-310-x86_64-linux-gnu

[ -x "$PY" ] || { echo "missing Python 3.10: $PY" >&2; exit 1; }
[ -d "$CLARK_SP" ] || { echo "missing $CLARK_SP" >&2; exit 1; }

if [ ! -e "$WT/.git" ]; then
    if git -C "$MAIN" show-ref --verify --quiet "refs/heads/$BRANCH"; then
        git -C "$MAIN" worktree add "$WT" "$BRANCH"
    else
        git -C "$MAIN" worktree add -b "$BRANCH" "$WT" master
    fi
fi
[ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
"$VENV/bin/pip" install -q mpi4py psutil pytest

SP=$("$VENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
echo "$WT" > "$SP/00_shakermaker_dev.pth"          # worktree first on sys.path
echo "$CLARK_SP" > "$SP/zz_clark_kent.pth"          # numpy, scipy, h5py, numba, hdf5plugin

# The extension module is shakermaker/core.<tag>.so at package level (shakermaker/core/ is the
# Fortran source directory); copy only when missing so a recompiled copy is kept. After
# `setup.py build_ext --inplace` the FFSP .so can be gone (its meson step fails): run this
# script again to restore it.
for rel in "shakermaker/core.$TAG.so" "shakermaker/ffsp/ffsp_core.$TAG.so"; do
    [ -e "$WT/$rel" ] || cp "$MAIN/$rel" "$WT/$rel"
done

SHAKERMAKER_NO_BANNER=1 "$VENV/bin/python" - <<'PYEOF'
import sys
import shakermaker, shakermaker.core as c
print("shakermaker.__file__ =", shakermaker.__file__)
has_subgreen = hasattr(c, "subgreen")
print("core.subgreen        =", has_subgreen)
try:
    import mpi4py
    from mpi4py import MPI
    print("mpi4py               = ok", mpi4py.__version__)
    has_mpi = True
except Exception as e:
    print("mpi4py               = FAIL", e)
    has_mpi = False
sys.exit(0 if has_subgreen and has_mpi else 1)
PYEOF
echo "activate: source $VENV/bin/activate   (worktree: $WT)"
