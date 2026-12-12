# CUDA LeNet-5

This LeNet-5 variant standardizes each MNIST image and pads it from 28 × 28 to 32 × 32. It uses three 5 × 5 convolutions with 6, 16, and 120 output channels, two 2 × 2 max-pooling layers, and a dense layer with ten outputs. Training uses ReLU activations and squared error on softmax probabilities.

CUDA runs batched forward propagation in double precision. The CPU computes gradients and updates the weights. Training downloads the activations needed for backpropagation. Classification downloads only the ten scores per image, and its weights are uploaded once before evaluation.

## CPU build and run

From the repository root, use GCC, GNU Make, and Python 3 for the checks.

```sh
make -C cuda-lenet5 check-cpu
./cuda-lenet5/build/lenet_cpu --data-dir cuda-lenet5 --train-limit 4000 --batch-size 64
```

Place the four unpacked MNIST IDX files in the data directory. With no limits, the program trains on the full training split for one epoch, then classifies the full test split. The default batch size is 300 and the seed is 42. A final partial batch is included. Each run prints accuracy and a confusion matrix with true labels as rows and predictions as columns.

## Colab

In a GPU-enabled Colab session, run a Bash cell from the repository root.

```sh
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
nvcc --version
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0)
export CUDA_ARCH="sm_${cap//./}"
make -B -C cuda-lenet5 check-gpu
```

The parity check compares activations, a batch gradient, updated parameters, scores, and predicted classes for the same fixed inputs and initial weights. It passed on a Tesla T4 with CUDA 13.0, and Compute Sanitizer memcheck reported zero errors and no device memory leaks. Full MNIST GPU training and classification were outside the scope of that run. [Verification details](../verification/README.md)

After parity passes, run the GPU training and classification workflow, or benchmark both backends with the same options. Keep the benchmark command in the same Bash cell to reuse the selected architecture.

```sh
./cuda-lenet5/build/lenet_gpu --data-dir cuda-lenet5
bash cuda-lenet5/run_all.sh --data-dir "$PWD/cuda-lenet5" --seed 42
```

The benchmark writes a fresh local report under `cuda-lenet5/results/`. Monotonic wall-clock intervals cover training and classification separately. They include the transfers needed for each phase and exclude dataset loading, workspace allocation, and report printing.

## Attribution

`lenet.c` and `lenet.h` retain the MIT notice and reference to Fan Wen Jie’s [LeNet-5 implementation](https://github.com/fan-wenjie/LeNet-5).
