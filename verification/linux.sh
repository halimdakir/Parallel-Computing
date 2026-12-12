#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) != Linux ]]; then
    printf 'Run this check in Linux or WSL.\n' >&2
    exit 1
fi

tools=(gcc g++ make python3 git tar)
missing=()
for tool in "${tools[@]}"; do
    command -v "$tool" >/dev/null || missing+=("$tool")
done
if (("${#missing[@]}")); then
    printf 'Missing Linux tools: %s\n' "${missing[*]}" >&2
    exit 1
fi

root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
git_cmd=(git -c "safe.directory=$root" -C "$root")
revision=$("${git_cmd[@]}" rev-parse --verify --end-of-options "${1:-HEAD}^{commit}")
mkdir -p "$root/build/verification"
report=$(mktemp -d "$root/build/verification/linux-XXXXXX")
printf 'Linux verification report: %s\n' "$report"

build_flags='-O2 -Wall -Wextra -Wpedantic -Werror'
sanitize_flags='-O1 -g -Wall -Wextra -Wpedantic -Werror -fno-omit-frame-pointer -fno-pie -fsanitize=address,undefined -fno-sanitize-recover=all'
sanitize_link='-no-pie -fsanitize=address,undefined'

snapshot() {
    mkdir -p "$1"
    "${git_cmd[@]}" archive "$revision" -- pthreads cuda cuda-lenet5 | tar -xf - -C "$1"
}

check_build() {
    local tree=$1 flags=$2 link_flags=$3
    make -C "$tree/pthreads" check CFLAGS="-std=gnu17 $flags" LDFLAGS="$link_flags"
    make -C "$tree/cuda" check-cpu CXXFLAGS="-std=c++17 $flags" LDFLAGS="$link_flags"
    make -C "$tree/cuda-lenet5" check-cpu CFLAGS="-std=gnu17 $flags -ffp-contract=off" LDFLAGS="$link_flags"

    # The standard pthread check builds the matrix example without running its full workload.
    local compile_flags=() linker_flags=()
    read -r -a compile_flags <<< "$flags"
    read -r -a linker_flags <<< "$link_flags"
    gcc -std=gnu17 "${compile_flags[@]}" -DSIZE=8 "$tree/pthreads/examples/matmulseq.c" \
        "${linker_flags[@]}" -o "$tree/matmul-small"
    "$tree/matmul-small"
}

verify() {
    export LC_ALL=C
    printf 'Revision: %s\n' "$revision"
    uname -sm
    gcc --version | sed -n '1p'
    g++ --version | sed -n '1p'
    make --version | sed -n '1p'
    python3 --version

    local regular="$report/regular" sanitized="$report/sanitized"
    snapshot "$regular"
    check_build "$regular" "$build_flags" ""

    TASKSET='' BENCH_BUILD_FLAGS="-std=gnu17 $build_flags" BENCH_REPEATS=2 \
        GAUSS_SIZE=192 GAUSS_INIT=fast QSORT_SIZE=524288 QSORT_SEED=13 BENCH_THREADS='2 4' \
        bash "$regular/pthreads/run_all_benches.sh"
    CUDA_BENCH_FLAGS="-std=c++17 $build_flags" \
        python3 "$regular/cuda/run.py" bench sort --cpu-only -n 2049 --repeats 2
    CUDA_BENCH_FLAGS="-std=c++17 $build_flags" \
        python3 "$regular/cuda/run.py" bench gauss --cpu-only -n 128 --repeats 2

    snapshot "$sanitized"
    (
        export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
        export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
        check_build "$sanitized" "$sanitize_flags" "$sanitize_link"
    )

    if [[ -n ${LENET_DATA_DIR:-} ]]; then
        "$regular/cuda-lenet5/build/lenet_cpu" --data-dir "$LENET_DATA_DIR" \
            > "$report/mnist-cpu.log" 2>&1
        printf 'Full CPU MNIST check: %s\n' "$report/mnist-cpu.log"
    fi
    printf 'Linux CPU verification completed.\n'
}

verify 2>&1 | tee "$report/linux.log"
