# CUDA algorithms

Odd-even transposition sort uses a block barrier between phases in the single-block implementation. The multi-block implementation launches a separate kernel for each phase to order work across the grid. Gauss–Jordan row reduction applies ordered kernels to normalize the pivot row and eliminate entries both above and below each pivot.

## Build

From the repository root, use these targets for the CPU references.

```sh
make -C cuda/odd-even-sort oddevensort_seq
make -C cuda/gauss-jordan gauss_sequential
```

## Colab verification

Use a GPU runtime and run the following in a Bash cell from the repository root.

```sh
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version --format=csv
nvcc --version
make -B -C cuda/odd-even-sort
make -B -C cuda/gauss-jordan

mkdir -p results
report=$(mktemp -d results/colab-cuda-XXXXXX)
printf 'Verification logs: %s\n' "$report"
for program in oddevensort_task1 oddevensort_task2; do
  "./cuda/odd-even-sort/$program" 2>&1 | tee "$report/$program.log"
  status=$(grep -F 'The output is sorted?:' "$report/$program.log" | tail -n 1)
  test "$status" = 'The output is sorted?: True'
done

for program in gauss_sequential gauss_parallel; do
  "./cuda/gauss-jordan/$program" -n 8 -I fast -P 1 | tee "$report/$program.log"
  grep -q '^Matrix A:' "$report/$program.log"
  grep -q '^Vector y:' "$report/$program.log"
done
diff -u <(sed -n '/^Matrix A:/,$p' "$report/gauss_sequential.log") \
        <(sed -n '/^Matrix A:/,$p' "$report/gauss_parallel.log")
```

Both sorts currently use 524,288 integers. The Gauss–Jordan smoke test compares the printed results on a small matrix. The full Gauss–Jordan benchmark uses a 2048 × 2048 matrix. The current programs use different timing intervals, and GPU verification is pending.

## Attribution

The sequential odd-even sort, sequential Gauss–Jordan reduction, and original comparison script are based on course materials by Sai Prashanth Josyula, Håkan Grahn, and Lars Lundberg.
