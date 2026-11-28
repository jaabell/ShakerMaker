#!/usr/bin/env bash
# Throw-away Linux development environment for ShakerMaker.
#
# Usage: tools/dev/linux_env.sh <worktree> <venv>
#
# Creates (or reuses) a git worktree of the ShakerMaker repository and a Python venv of its
# own: the pinned stack of requirements-dev.txt is installed into the venv with pip (nothing
# is borrowed from another environment), both Fortran extensions are built in the worktree
# against that numpy, and the venv sees the worktree first. Safe to run twice.
#
# Overridable environment variables:
#   PY          Python interpreter, 3.10 to 3.12   (mise 3.10.12)
#   MAIN        main checkout, source of master
#   BRANCH      branch of the worktree    (default: basename of <worktree>)
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: $0 <worktree> <venv>" >&2; exit 2; }
WT=$(realpath -m "$1"); VENV=$(realpath -m "$2")
PY=${PY:-$HOME/.local/share/mise/installs/python/3.10.12/bin/python}
HERE=$(dirname "${BASH_SOURCE[0]}")
MAIN=${MAIN:-$(dirname "$(cd "$HERE" && git rev-parse --path-format=absolute --git-common-dir)")}
BRANCH=${BRANCH:-$(basename "$WT")}

[ -x "$PY" ] || { echo "missing Python: $PY" >&2; exit 1; }
command -v gfortran >/dev/null || { echo "missing gfortran (the Fortran compiler)" >&2; exit 1; }

if [ ! -e "$WT/.git" ]; then
    if git -C "$MAIN" show-ref --verify --quiet "refs/heads/$BRANCH"; then
        git -C "$MAIN" worktree add "$WT" "$BRANCH"
    else
        git -C "$MAIN" worktree add -b "$BRANCH" "$WT" master
    fi
fi
[ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip
"$VENV/bin/python" -m pip install -q -r "$WT/requirements-dev.txt"

SP=$("$VENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
echo "$WT" > "$SP/00_shakermaker_dev.pth"          # worktree first on sys.path
rm -f "$SP/zz_clark_kent.pth"                       # left by older versions of this script

# Both extensions, against the venv's numpy; a failed build keeps the previous modules.
(cd "$WT" && "$VENV/bin/python" setup.py -q build_ext --inplace > "$WT/build_ext.log" 2>&1) \
    || { tail -30 "$WT/build_ext.log"; echo "build failed, full log: $WT/build_ext.log" >&2; exit 1; }
rm -rf "$WT/build" "$WT/build_ext.log"

SHAKERMAKER_NO_BANNER=1 "$VENV/bin/python" - <<'PYEOF'
import sys
import numpy
import shakermaker
from shakermaker.extension_check import load_extension
core = load_extension("shakermaker.core")
ffsp = load_extension("shakermaker.ffsp.ffsp_core")
print("shakermaker.__file__ =", shakermaker.__file__)
print("numpy                =", numpy.__version__, "| core built with", core.__version__,
      "| ffsp built with", ffsp.__version__)
has_subgreen = hasattr(core, "subgreen")
print("core.subgreen        =", has_subgreen)
try:
    import mpi4py
    from mpi4py import MPI
    print("mpi4py               =", "ok", mpi4py.__version__, MPI.Get_library_version().splitlines()[0])
    has_mpi = True
except Exception as e:
    print("mpi4py               = FAIL", e)
    has_mpi = False
sys.exit(0 if has_subgreen and has_mpi else 1)
PYEOF
echo "activate: source $VENV/bin/activate   (worktree: $WT)"
