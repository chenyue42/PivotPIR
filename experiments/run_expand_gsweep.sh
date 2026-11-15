#!/bin/sh
# Reproduce the data behind fig_rks_g_sweep on any Linux/macOS machine.
#
# Usage:  ./run_expand_gsweep.sh /path/to/PivotPIR [passes]
#
# Builds the code, runs the expand_g_sweep test `passes` times
# (default 3), writes the combined log next to this script, and renders the
# figure if matplotlib is available. The test is single-threaded; for stable
# numbers run on an idle machine. Absolute times depend on the CPU, but the
# shape of the curves does not. Set JOBS to cap the build parallelism on a
# shared machine (e.g. JOBS=8 ./run_expand_gsweep.sh ...).
set -e
REPO="${1:?usage: $0 /path/to/PivotPIR [passes]}"
PASSES="${2:-3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
LOG="$HERE/expand_gsweep.log"

(cd "$REPO" && python3 run.py --build-only ${JOBS:+-j "$JOBS"})
: > "$LOG"
i=1
while [ "$i" -le "$PASSES" ]; do
  echo "###PASS $i" | tee -a "$LOG"
  (cd "$REPO/build" && ./PivotPIR --test expand_g_sweep) | grep "###GS" | tee -a "$LOG"
  i=$((i + 1))
done
echo "log written to $LOG"
python3 "$HERE/plot_rks_g_sweep.py" "$LOG" "$HERE/fig_rks_g_sweep.pdf" \
  || echo "plotting skipped (needs python3 with matplotlib); the log is complete"
