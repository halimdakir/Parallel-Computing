#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$script_dir/results"
report=$(mktemp "$script_dir/results/pthreads-XXXXXX")
printf 'Benchmark report: %s\n' "$report"

{
    bash "$script_dir/bench_gauss.sh" "${GAUSS_SIZE:-2048}" "${BENCH_THREADS:-1 2 4 8 16}" "${GAUSS_INIT:-fast}"
    printf '\n'
    bash "$script_dir/bench_qsort.sh" "${BENCH_THREADS:-1 2 4 8 16}" "${QSORT_SIZE:-67108864}" "${QSORT_SEED:-1}"
} > "$report"
