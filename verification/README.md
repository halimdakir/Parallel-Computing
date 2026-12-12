# Verification

Revision `183b279` was verified from clean source snapshots.

| Environment | Checks passed |
| --- | --- |
| Ubuntu 22.04 on WSL, GCC and G++ 11.4 | Strict-warning CPU builds, functional checks, benchmark smoke tests, AddressSanitizer, and UndefinedBehaviorSanitizer |
| Colab, NVIDIA Tesla T4, CUDA 13.0 | CUDA compilation, both odd-even sorts, Gauss–Jordan numerical checks, and LeNet-5 parity for activations, gradients, parameter updates, and predictions |

Compute Sanitizer reported zero errors across four memcheck runs and one synccheck run. The four memcheck runs reported no device memory leaks. The Colab run stopped after the small checks and skipped full MNIST GPU training and full-scale benchmarking. Raw reports are kept locally.

## Linux on WSL

Run the check from the repository root in PowerShell. On a fresh Ubuntu 22.04 installation, install `build-essential` if GCC, G++, or Make are missing.

```powershell
wsl --distribution Ubuntu-22.04 -- bash ./verification/linux.sh
```

The script builds two fresh copies of the committed source. It runs strict-warning CPU builds and small benchmark runs, then repeats the correctness checks with AddressSanitizer and UndefinedBehaviorSanitizer. It writes the report under `build/verification/linux-*/`.

To include full LeNet-5 CPU training and classification, keep the four unpacked IDX files in `cuda-lenet5/` and run the verification script with `LENET_DATA_DIR` set.

```powershell
wsl --distribution Ubuntu-22.04 -- env LENET_DATA_DIR=cuda-lenet5 bash ./verification/linux.sh
```

## Private Colab run

1. Open [colab.ipynb](colab.ipynb) in Colab and select a GPU runtime.
2. Run the first code cell and select the source ZIP from `build/verification/`. The ZIP contains the committed `cuda/` and `cuda-lenet5/` trees.
3. Run the small correctness and sanitizer cells. For full MNIST and benchmark runs, continue with the optional workload cells.
4. Download the private report ZIP from the last cell. If a check fails, keep the failing cell output or partial report for diagnosis.

The report contains the source fingerprint, GPU and compiler details, build and test output, and any completed sanitizer, MNIST, or timing checks. [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/)

To regenerate a source ZIP from the current committed revision in PowerShell:

```powershell
$revision = git rev-parse --short HEAD
New-Item -ItemType Directory -Force build/verification | Out-Null
git archive --format=zip --prefix=parallel-computing/ --output="build/verification/colab-source-$revision.zip" HEAD -- cuda cuda-lenet5
```
