# Parallel Computing

Parallel computing implementations in C, C++, and CUDA covering shared-memory algorithms, GPU kernels, and hybrid neural network training.

| Project | Implementations |
| --- | --- |
| [POSIX threads](pthreads/README.md) | Gaussian forward elimination, Quicksort, and introductory concurrency exercises |
| [CUDA algorithms](cuda/README.md) | Single-block and multi-block odd-even transposition sort, and Gauss–Jordan row reduction |
| [CUDA LeNet-5](cuda-lenet5/README.md) | MNIST training and digit classification with batched GPU forward propagation and CPU backpropagation |

Each subproject documents its implementation and how to build and run it. The [verification guide](verification/README.md) records the Linux and Tesla T4 checks for revision `183b279` and shows how to reproduce them.
