# pthreads-gaussian-quicksort

This project contains sequential and pthreads-based parallel implementations of two classic algorithms:

- Gaussian elimination on dense matrices
- Quicksort on large arrays

The goal is to explore basic multiprocessor programming with POSIX threads and to measure speedup on multicore systems.

## Contents

- `gaussianseq.c` / `gaussian_par.c`  
  Sequential and parallel Gaussian elimination.
- `qsortseq.c` / `qsortpthread.c`  
  Sequential and parallel Quicksort.
- `Makefile`  
  Builds all binaries.
- `bench_gauss.sh`  
  Benchmark for sequential and parallel Gaussian elimination.
- `bench_qsort.sh`  
  Benchmark for sequential and parallel Quicksort.
- `run_all_benches.sh`  
  Runs all benchmarks and writes results to `lab1_results.txt`.

## Build

```bash
make
````

This will produce:

* `gaussian_seq`, `gaussian_par`
* `qsort_seq`, `qsort_par`
* plus some small helper programs used in other experiments.

## Usage

Example: run Gaussian benchmarks with matrix size 2048 and 1, 2, 4, 8, 16 threads:

```bash
chmod +x bench_gauss.sh
TASKSET="taskset -c 0-15" ./bench_gauss.sh 2048 "1 2 4 8 16"
```

Example: run Quicksort benchmarks:

```bash
chmod +x bench_qsort.sh
./bench_qsort.sh "1 2 4 8 16"
```

To run all benchmarks and write a summary file:

```bash
chmod +x run_all_benches.sh
./run_all_benches.sh
cat lab1_results.txt
```

## Notes

* The parallel programs use a `-t` option to select the number of threads.
* Timings are based on `/usr/bin/time` and report wall clock (elapsed) time.
* The code targets POSIX systems with `gcc` and pthreads support.

