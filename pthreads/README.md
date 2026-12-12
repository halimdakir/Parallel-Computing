# POSIX threads

Gaussian elimination normalizes each pivot on the main thread and distributes the remaining rows in contiguous blocks. Two barriers per pivot separate normalization, elimination, and the next pivot. Workers wait for successful startup before entering the first barrier. The elimination is unpivoted and stops before back-substitution.

The pthread Quicksort partitions the array, spawns a worker for a sufficiently large partition, and processes the other partition in the caller. Small ranges use insertion sort. The shared `-t` limit includes the caller. A worker slot is returned after joining, and failed creation falls back to local sorting.

## Build and smoke test

From the repository root, use GCC and GNU Make on a system with pthread barriers.

```sh
make -C pthreads
./pthreads/gaussian_seq -n 8 -I fast -P 1
./pthreads/gaussian_par -n 8 -I fast -P 1 -t 4
./pthreads/qsort_par -n 524288 -s 13 -c -t 4
make -C pthreads check
```

The Gaussian runs print the initial and final matrices and vectors. Both Quicksort executables default to 64 × 2²⁰ items and the same seed. The `-c` option compares the result with the standard library sort. The `check` target uses Python 3 to run the functional checks.

The `bankaccount` example uses individually atomic loads and stores so concurrent transactions can lose updates without undefined behavior. In `bankaccount_mutex`, the mutex protects the complete read-modify-write.

The CPU checks and benchmark smoke tests passed on Ubuntu 22.04 under WSL with GCC 11.4. The CPU checks also passed with AddressSanitizer and UndefinedBehaviorSanitizer. [Verification details](../verification/README.md)

## Benchmarks

```sh
flags='-std=gnu17 -O2 -Wall -Wextra'
make -C pthreads -B CFLAGS="$flags"
BENCH_BUILD_FLAGS="$flags" bash pthreads/run_all_benches.sh
```

The scripts use monotonic wall time around elimination or sorting, including worker creation and joins. Input setup, output, and Quicksort verification sit outside the timed interval. Each case reports three samples and their median by default. Both serial references and the one-thread pthread runs are included. Set `BENCH_REPEATS` to change the sample count or `TASKSET` to apply the same Linux affinity to every run. The combined script writes a new report under the ignored `pthreads/results/` directory.

Run either workload on its own with `bash pthreads/bench_gauss.sh 2048 "1 2 4 8 16" fast` or `bash pthreads/bench_qsort.sh "1 2 4 8 16" 67108864 1`. The two Quicksort executables receive the same seed and size.

### Historical results

These are whole-process wall times from November 18, 2025, before the correctness and timing changes. Each speedup uses the serial run on the same host.

| Host | Workload | Serial | 16 requested threads | Speedup |
| --- | --- | ---: | ---: | ---: |
| Laptop | Gaussian, 2048 × 2048, fast initialization | 0.76 s | 0.440 s | 1.727× |
| Laptop | Quicksort, 64 × 2²⁰ items | 6.37 s | 1.350 s | 4.719× |
| Jane server | Gaussian, 2048 × 2048, fast initialization | 2.12 s | 0.260 s | 8.154× |
| Jane server | Quicksort, 64 × 2²⁰ items | 10.45 s | 3.290 s | 3.176× |

The logs report 16 logical CPUs and GCC 13.3.0 on the laptop, and 32 logical CPUs and GCC 11.4.0 on Jane. Exact build flags and affinity are unavailable. The historical Quicksort inputs were generated separately, and the historical thread setting limited each recursion path. These figures describe the original runs.

## Attribution

The sequential baselines, introductory examples, and original Gaussian comparison script are adapted from material by Håkan Grahn.
