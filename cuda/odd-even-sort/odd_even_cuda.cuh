#ifndef CUDA_LAB_ODD_EVEN_DEVICE_CUH
#define CUDA_LAB_ODD_EVEN_DEVICE_CUH

#include "odd_even.hpp"
#include "../device.cuh"

__device__ inline void compare_pairs(int *items, std::size_t count, unsigned parity,
                                     std::size_t first, std::size_t stride)
{
    const std::size_t pairs = (count - parity) / 2;
    for (std::size_t pair = first; pair < pairs; pair += stride) {
        const std::size_t left = 2 * pair + parity;
        if (items[left] > items[left + 1]) {
            const int temporary = items[left];
            items[left] = items[left + 1];
            items[left + 1] = temporary;
        }
    }
}

using LaunchSort = void (*)(int *, std::size_t, int, int);

inline Timing gpu_sort(std::vector<int> &items, const SortOptions &options,
                       bool multi_block, LaunchSort launch)
{
    int device;
    cudaDeviceProp properties{};
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    if (options.threads > properties.maxThreadsPerBlock || options.threads > properties.maxThreadsDim[0])
        throw std::invalid_argument("Block size exceeds the device limit");

    int blocks = 1;
    if (multi_block) {
        const std::size_t needed = (items.size() / 2 + options.threads - 1) / options.threads;
        const auto limit = static_cast<std::size_t>(properties.maxGridSize[0]);
        blocks = options.blocks ? options.blocks : static_cast<int>(std::max<std::size_t>(1, std::min(needed, limit)));
        if (blocks > properties.maxGridSize[0])
            throw std::invalid_argument("Grid size exceeds the device limit");
    }

    const auto start = Clock::now();
    if (items.size() < 2)
        return {elapsed_since(start), 0.0};

    double device_seconds;
    {
        DeviceBuffer<int> buffer(items.size());
        DeviceTimer timer;
        buffer.upload(items.data());

        timer.start();
        launch(buffer.data(), items.size(), options.threads, blocks);
        device_seconds = timer.finish();

        buffer.download(items.data());
    }
    return {elapsed_since(start), device_seconds};
}

#endif
