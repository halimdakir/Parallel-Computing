#include "odd_even_cuda.cuh"

__global__ void sort_one_block(int *items, std::size_t count)
{
    for (std::size_t phase = 0; phase < count; ++phase) {
        const unsigned parity = 1 - (phase & 1);
        compare_pairs(items, count, parity, threadIdx.x, blockDim.x);
        // Every thread reaches the barrier, including threads with no pair.
        __syncthreads();
    }
}

static void launch(int *items, std::size_t count, int threads, int)
{
    sort_one_block<<<1, threads>>>(items, count);
    check_cuda(cudaGetLastError(), "sort_one_block launch");
}

static Timing sort_single(std::vector<int> &items, const SortOptions &options)
{
    return gpu_sort(items, options, false, launch);
}

int main(int argc, char **argv)
{
    return sort_main(argc, argv, sort_single, true, false);
}
