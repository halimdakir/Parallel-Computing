# CUDA algorithms

Odd-even transposition sort compares disjoint pairs in alternating phases. The single-block implementation uses one block barrier per phase. The multi-block implementation uses grid-stride indexing and orders phases with separate launches on one stream.

Gauss–Jordan reduction normalizes each pivot, updates the remaining matrix entries, then updates the right-hand side and clears the pivot column. This ordering keeps the elimination factors available until every matrix update has used them. The implementation uses double precision without row swaps and reports zero or non-finite pivots. Verification checks the reduced matrix and the scaled residual against the original system.

## Build and check

From the repository root, build and test the serial references with a C++17 compiler, GNU Make, and Python 3.

```sh
make -C cuda check-cpu
```

The same Makefile provides `cpu`, `gpu`, `odd-even`, and `gauss-jordan` targets. Set `CUDA_ARCH` to an NVCC architecture such as `sm_75` for a T4. Executables are written under `cuda/build/`.

## Colab

In a GPU-enabled Colab session, run this Bash cell from the repository root.

```sh
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
nvcc --version
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0)
arch="sm_${cap//./}"
make -B -C cuda check-gpu CUDA_ARCH="$arch"
```

The GPU checks compare both sorts with the standard library sort on seeded, reversed, sorted, and duplicate inputs. They also exercise partial blocks, alternate grid sizes, analytic and seeded systems, and a singular system.

Both GPU sorts and Gauss–Jordan passed on a Tesla T4 with CUDA 13.0. All three passed Compute Sanitizer memcheck with zero errors and no device memory leaks. The single-block sort also passed synccheck. [Verification details](../verification/README.md)

For an internal benchmark, run the following in the same Bash cell after verification. Omit `-n` to use the original workloads of 524,288 integers and a 2048 × 2048 matrix.

```sh
export CUDA_BENCH_FLAGS="default Makefile flags, -arch=$arch"
python3 cuda/run.py bench sort -n 8193 --repeats 3
python3 cuda/run.py bench gauss -n 512 --repeats 3
```

Each run creates a separate local report under `cuda/results/`. The wall interval includes GPU allocations, transfers, launches, and completion. CUDA events separately time the device stream. Input generation and verification are outside both intervals. The Colab verification run skipped full-scale benchmarking.

## Attribution

The sequential odd-even sort and Gauss–Jordan references are adapted from material by Sai Prashanth Josyula, Håkan Grahn, and Lars Lundberg.
