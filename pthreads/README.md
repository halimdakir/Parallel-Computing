# POSIX threads

Gaussian elimination normalizes each pivot on the main thread and distributes the remaining rows in contiguous blocks. Two barriers per pivot separate normalization, elimination, and the next pivot. The elimination is unpivoted and stops before back-substitution.

The pthread Quicksort partitions the array, spawns a worker for a sufficiently large partition, and processes the other partition in the caller. Small ranges use insertion sort. The current `-t` limit applies along each recursion path. Concurrent branches can exceed that value.

## Build and smoke test

From the repository root, use GCC and GNU Make on a system with pthread barriers.

```sh
make -C pthreads CFLAGS='-std=gnu17 -O2 -Wall'
./pthreads/gaussian_seq -n 8 -I fast -P 1
./pthreads/gaussian_par -n 8 -I fast -P 1 -t 4
```

The C17 mode keeps the introductory thread-creation example compatible with GCC 15. The Gaussian runs print the initial and final matrices and vectors. The Quicksort executables use 64 × 2²⁰ items by default, and the pthread executable checks sorted order. The `examples/` directory contains the introductory exercises.

The benchmark scripts use Bash and run from `pthreads/`.

## Attribution

The sequential baselines, introductory examples, and original Gaussian comparison script are based on course materials by Håkan Grahn.
