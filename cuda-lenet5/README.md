# CUDA LeNet-5

This LeNet-5 variant pads 28 × 28 MNIST images to 32 × 32, then applies three convolution stages, two max-pooling stages, and a ten-class output. CUDA processes the forward pass across a mini-batch. The host computes gradients and updates model parameters.

## Build and run

The programs expect the four unpacked MNIST IDX files in their working directory. Keep those files local. From the repository root, build and run the CPU baseline with GCC and GNU Make.

```sh
make -C cuda-lenet5 -f Makefile.local lenet_cpu
(cd cuda-lenet5 && ./lenet_cpu)
```

## Colab verification

Use a T4 GPU runtime, place the same four IDX files in `cuda-lenet5/`, and run a Bash cell from the repository root.

```sh
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version --format=csv
nvcc --version
make -B -C cuda-lenet5 -f Makefile.t4

mkdir -p results
report=$(mktemp -d "$PWD/results/colab-lenet5-XXXXXX")
printf 'Verification logs: %s\n' "$report"
for mode in cpu gpu; do
  (cd cuda-lenet5 && "./lenet_$mode") 2>&1 | tee "$report/$mode.log"
  if grep -Fq 'CUDA kernel error:' "$report/$mode.log"; then
    exit 1
  fi
  grep -Eq 'Total number of input images tested[[:space:]]*=[[:space:]]*10000$' "$report/$mode.log"
done
```

Both programs train on 60,000 images with a batch size of 300 and evaluate 10,000 test images. The commands check the number of predictions behind each confusion matrix. Comparable wall-clock timings and CPU/GPU numerical parity checks are pending.

## Attribution

`lenet.c` and `lenet.h` retain the MIT notice and reference to Fan Wen Jie’s [LeNet-5 implementation](https://github.com/fan-wenjie/LeNet-5).
