#!/usr/bin/env bash
# ShakerMaker test environment on a cluster with a login node and compute nodes.
#
# Usage (on the login node, which has internet; the compute nodes do not):
#   tools/dev/cluster_env.sh <repo> <venv>
#
# <repo> is a copy of the repository at the commit to test (for example a clone of a git
# bundle); <venv> is a new venv, never the production one. Installs the pinned stack of
# requirements-dev.txt with pip (mpi4py compiled from source against the cluster's MPI, so
# it matches what srun launches), builds both Fortran extensions in <repo> and checks them.
# The compute nodes then only need: source <venv>/bin/activate and, when LIB_STACK is set, its
# lib/ directory on LD_LIBRARY_PATH (printed at the end).
#
# Overridable environment variables:
#   PY      Python interpreter   (python3 of the login node, 3.10)
#   MPICC   MPI compiler wrapper used for mpi4py   (mpicc on PATH)
#   LIB_STACK  directory whose lib/ the compute nodes need on LD_LIBRARY_PATH, for example the
#              libraries of a newer distribution than the one the nodes run (default: none)
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: $0 <repo> <venv>" >&2; exit 2; }
REPO=$(realpath "$1"); VENV=$(realpath -m "$2")
PY=${PY:-python3}
MPICC=${MPICC:-$(command -v mpicc || true)}
LIB_STACK=${LIB_STACK:-}

echo "host     $(hostname) | $(. /etc/os-release && echo "$PRETTY_NAME")"
echo "python   $("$PY" --version 2>&1) ($(command -v "$PY"))"
echo "gfortran $(gfortran -dumpfullversion 2>/dev/null || echo MISSING) ($(command -v gfortran || true))"
echo "mpicc    ${MPICC:-MISSING} | $("${MPICC:-false}" --showme:version 2>/dev/null || "${MPICC:-false}" -show 2>/dev/null || true)"
[ -f "$REPO/requirements-dev.txt" ] || { echo "no requirements-dev.txt in $REPO" >&2; exit 1; }
command -v gfortran >/dev/null || { echo "missing gfortran (the Fortran compiler)" >&2; exit 1; }
[ -n "$MPICC" ] || { echo "missing mpicc: load the MPI of the cluster or set MPICC" >&2; exit 1; }

[ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip
MPICC=$MPICC "$VENV/bin/python" -m pip install -q --no-cache-dir --no-binary mpi4py \
    -r "$REPO/requirements-dev.txt"

SP=$("$VENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
echo "$REPO" > "$SP/00_shakermaker_dev.pth"          # the copy first on sys.path

(cd "$REPO" && "$VENV/bin/python" setup.py -q build_ext --inplace > "$REPO/build_ext.log" 2>&1) \
    || { tail -30 "$REPO/build_ext.log"; echo "build failed, full log: $REPO/build_ext.log" >&2; exit 1; }
rm -rf "$REPO/build"

SHAKERMAKER_NO_BANNER=1 "$VENV/bin/python" - <<'PYEOF'
import sys
import h5py, numba, numpy, scipy
import shakermaker
from shakermaker.extension_check import load_extension
core = load_extension("shakermaker.core")
ffsp = load_extension("shakermaker.ffsp.ffsp_core")
from mpi4py import MPI
print("shakermaker.__file__ =", shakermaker.__file__)
print("numpy", numpy.__version__, "| scipy", scipy.__version__, "| h5py", h5py.__version__,
      "| numba", numba.__version__)
print("core built with numpy", core.__version__, "| ffsp built with numpy", ffsp.__version__)
print("mpi4py", MPI.Get_library_version().splitlines()[0])
sys.exit(0 if hasattr(core, "subgreen") else 1)
PYEOF
echo "CLUSTER_ENV_OK  venv: $VENV"
if [ -n "$LIB_STACK" ]; then
    echo "on the nodes: source $VENV/bin/activate; export LD_LIBRARY_PATH=$LIB_STACK/lib:\${LD_LIBRARY_PATH:-}"
else
    echo "on the nodes: source $VENV/bin/activate"
fi
