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

The benchmark scripts use Bash and run from `pthreads/`.

## Attribution

The sequential baselines, introductory examples, and original Gaussian comparison script are based on course materials by Håkan Grahn.
