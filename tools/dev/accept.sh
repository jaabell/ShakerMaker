#!/usr/bin/env bash
# One-command acceptance run: pytest, every tests/*/mpi_*.py under mpirun, smoke examples.
#
# Usage (from the worktree, with the dev venv's python first on PATH or in $PYTHON):
#   tools/dev/accept.sh [nranks]          # default 4
# MPLBACKEND=Agg keeps plt.show() from blocking. Exit code is non-zero if any item fails.
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
NP=${1:-4}
PYTHON=${PYTHON:-python}
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE SHAKERMAKER_NO_BANNER=1 MPLBACKEND=Agg
# run_all_smoke.py relaunches the MPI contracts through this launcher
export SM_MPIRUN="mpirun --oversubscribe"
cd "$ROOT"

LOGDIR=$(mktemp -d "${TMPDIR:-/tmp}/sm_accept.XXXXXX")
declare -a RESULTS
FAILED=0

run_item() {                      # run_item <label> <command...>
    local label=$1; shift
    local log="$LOGDIR/$(echo "$label" | tr -c 'A-Za-z0-9._\n' '_').log"
    local t0=$SECONDS
    if "$@" > "$log" 2>&1; then
        RESULTS+=("PASS  $label  ($((SECONDS - t0)) s)")
    else
        RESULTS+=("FAIL  $label  ($((SECONDS - t0)) s)  log: $log")
        FAILED=$((FAILED + 1))
    fi
    echo "${RESULTS[-1]}"
}

run_item "pytest tests -q" "$PYTHON" -m pytest tests -q
for f in tests/*/mpi_*.py; do
    run_item "mpirun -n $NP $f" mpirun --oversubscribe -n "$NP" "$PYTHON" "$f"
done
# The engine contract has a path that only runs with 5 ranks.
run_item "mpirun -n 5 tests/engine/mpi_engine_contract.py" \
    mpirun --oversubscribe -n 5 "$PYTHON" tests/engine/mpi_engine_contract.py
run_item "run_all_smoke.py --pytest --mpi $NP" "$PYTHON" examples/run_all_smoke.py --pytest --mpi "$NP"

echo
echo "==== acceptance summary ===="
printf '%s\n' "${RESULTS[@]}"
if [ "$FAILED" -eq 0 ]; then
    echo "ALL ${#RESULTS[@]} ITEMS PASSED"
else
    echo "$FAILED of ${#RESULTS[@]} ITEMS FAILED (logs in $LOGDIR)"
fi
exit $((FAILED > 0))
