# CUDA LeNet-5

This LeNet-5 variant pads 28 × 28 MNIST images to 32 × 32, then applies three convolution stages, two max-pooling stages, and a ten-class output. CUDA processes the forward pass across a mini-batch. The host computes gradients and updates model parameters.

## Build and run

The programs expect the four unpacked MNIST IDX files in their working directory. Keep those files local. From the repository root, build and run the CPU baseline with GCC and GNU Make.

```sh
make -C cuda-lenet5 -f Makefile.local lenet_cpu
(cd cuda-lenet5 && ./lenet_cpu)
```

For a T4-backed Colab session, run from a source-only copy and provide the same data files.

```sh
nvidia-smi
nvcc --version
make -C cuda-lenet5 -f Makefile.t4
(cd cuda-lenet5 && ./lenet_gpu)
```

Both programs train on 60,000 images with a batch size of 300 and evaluate 10,000 test images. They print accuracy, a confusion matrix, and phase timings. Comparable wall-clock results and CPU/GPU numerical verification are pending.

## Attribution

`lenet.c` and `lenet.h` retain the MIT notice and reference to Fan Wen Jie’s [LeNet-5 implementation](https://github.com/fan-wenjie/LeNet-5).
