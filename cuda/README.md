# CUDA algorithms

Odd-even transposition sort uses a block barrier between phases in the single-block implementation. The multi-block implementation launches a separate kernel for each phase to order work across the grid. Gauss–Jordan row reduction applies ordered kernels to normalize the pivot row and eliminate entries both above and below each pivot.

## Build

From the repository root, use these targets for the CPU references.

```sh
make -C cuda/odd-even-sort oddevensort_seq
make -C cuda/gauss-jordan gauss_sequential
```

In a GPU-enabled Colab session, run from a source-only copy of the repository.

```sh
nvidia-smi
nvcc --version
make -C cuda/odd-even-sort
make -C cuda/gauss-jordan
./cuda/gauss-jordan/gauss_sequential -n 8 -I fast -P 1
./cuda/gauss-jordan/gauss_parallel -n 8 -I fast -P 1
```

The original benchmark workloads are 524,288 integers and a 2048 × 2048 matrix. The existing odd-even scripts compare timings with different boundaries. Fresh GPU correctness and performance results are pending.

## Attribution

The sequential odd-even sort, sequential Gauss–Jordan reduction, and original comparison script are based on course materials by Sai Prashanth Josyula, Håkan Grahn, and Lars Lundberg.
