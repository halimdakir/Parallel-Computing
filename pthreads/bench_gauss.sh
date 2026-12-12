#!/usr/bin/env bash

# Exit on error (-e), on unset variable (-u), and fail on pipe errors (-o pipefail).
set -euo pipefail

# Names of the sequential and parallel executables.
SEQ=./gaussian_seq
PAR=./gaussian_par

# Read arguments: N (matrix size), THREADS list, INIT type.
# If not given, use defaults: N=2048, THREADS="1 2 4 8 16", INIT=fast.
N=${1:-2048}
THREADS=${2:-"1 2 4 8 16"}
INIT=${3:-fast}

# Optional: prefix commands with taskset (for pinning to CPUs), or do nothing if TASKSET is not set.
TASKSET=${TASKSET:-}

echo "===== Gaussian Elimination Bench (Task 10) ====="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "CPU(s): $(getconf _NPROCESSORS_ONLN 2>/dev/null || echo '?')"
echo "GCC: $($(command -v gcc) --version | head -n1)"
echo "Matrix Size: ${N}x${N}"
echo "Init: $INIT"
echo

# Run the sequential program once to get a baseline time.
SEQ_TIME=$(/usr/bin/time -f "%e" $TASKSET "$SEQ" -n "$N" -I "$INIT" -P 0 2>&1 >/dev/null)
echo "Sequential time (s): $SEQ_TIME"
echo

echo "Threads, Time(s), Speedup_vs_seq, Speedup_vs_t1"

# T1_TIME will store the time for t = 1 (parallel run with 1 thread).
T1_TIME=""

# Loop over all thread counts.
for t in $THREADS; do
  # Get number of CPU cores and skip t if it is larger than the number of cores.
  CORES=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 999)
  if [[ "$t" -gt "$CORES" ]]; then
    continue
  fi

  # Run the parallel program with t threads and measure the time.
  TIME=$(/usr/bin/time -f "%e" $TASKSET "$PAR" -n "$N" -I "$INIT" -P 0 -t "$t" 2>&1 >/dev/null)

  # Record the time for t = 1 as the baseline for Speedup_vs_t1.
  [[ -z "$T1_TIME" ]] && T1_TIME="$TIME"

  # Use a small Python script to print thread count, time,
  # speedup vs sequential, and speedup vs t = 1.
  python3 - "$t" "$TIME" "$SEQ_TIME" "$T1_TIME" << 'PY'
import sys
t, p, s, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
speedup_vs_seq = s / p   # seq_time / par_time
speedup_vs_t1  = t1 / p  # par_time_t1 / par_time_t
print(f"{t}, {p:.3f}, {speedup_vs_seq:.3f}, {speedup_vs_t1:.3f}")
PY

done

echo
