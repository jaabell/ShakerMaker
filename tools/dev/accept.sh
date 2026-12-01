#!/usr/bin/env bash
# One-command acceptance run: pytest, every tests/*/mpi_*.py under mpirun, smoke examples.
#
# Usage (from the worktree, with the dev venv's python first on PATH or in $PYTHON):
#   tools/dev/accept.sh [nranks] [--validation | --validation-full]     # nranks default 4
#
# --validation       also runs the fast validation cases (validation/README.md): minutes on a PC
# --validation-full  also runs the slow ones (finite faults and buried boxes against SW4): about an hour
# MPLBACKEND=Agg keeps plt.show() from blocking. Exit code is non-zero if any item fails.
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
NP=4
VALIDATION=""
for arg in "$@"; do
    case "$arg" in
        --validation) VALIDATION=fast ;;
        --validation-full) VALIDATION=all ;;
        *) NP=$arg ;;
    esac
done
PYTHON=${PYTHON:-python}
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE SHAKERMAKER_NO_BANNER=1 MPLBACKEND=Agg
# MPI launcher of every item, also read by run_all_smoke.py. Intel MPI on Windows (Git Bash) has
# only mpiexec, which rejects --oversubscribe; set SM_MPIRUN to override (e.g. srun).
if [ -z "${SM_MPIRUN:-}" ]; then
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*) SM_MPIRUN=mpiexec ;;
        *) SM_MPIRUN="mpirun --oversubscribe" ;;
    esac
fi
export SM_MPIRUN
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
    run_item "mpirun -n $NP $f" $SM_MPIRUN -n "$NP" "$PYTHON" "$f"
done
# The engine contract has a path that only runs with 5 ranks.
run_item "mpirun -n 5 tests/engine/mpi_engine_contract.py" \
    $SM_MPIRUN -n 5 "$PYTHON" tests/engine/mpi_engine_contract.py
run_item "run_all_smoke.py --pytest --mpi $NP" "$PYTHON" examples/run_all_smoke.py --pytest --mpi "$NP"
if [ -n "$VALIDATION" ]; then
    run_item "validation cases ($VALIDATION)" bash -c \
        "$SM_MPIRUN -n $NP '$PYTHON' validation/run_case.py --tier $VALIDATION && '$PYTHON' validation/report.py --tier $VALIDATION"
fi

echo
echo "==== acceptance summary ===="
printf '%s\n' "${RESULTS[@]}"
if [ "$FAILED" -eq 0 ]; then
    echo "ALL ${#RESULTS[@]} ITEMS PASSED"
else
    echo "$FAILED of ${#RESULTS[@]} ITEMS FAILED (logs in $LOGDIR)"
fi
exit $((FAILED > 0))
