#include "odd_even_cuda.cuh"

__global__ void sort_phase(int *items, std::size_t count, unsigned parity)
{
    const auto first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    compare_pairs(items, count, parity, first, stride);
}

static void launch(int *items, std::size_t count, int threads, int blocks)
{
    // One ordered launch per phase supplies the grid-wide dependency.
    for (std::size_t phase = 0; phase < count; ++phase) {
        sort_phase<<<blocks, threads>>>(items, count, 1 - (phase & 1));
        check_cuda(cudaGetLastError(), "sort_phase launch");
    }
}

static Timing sort_multi(std::vector<int> &items, const SortOptions &options)
{
    return gpu_sort(items, options, true, launch);
}

int main(int argc, char **argv)
{
    return sort_main(argc, argv, sort_multi, true, true);
}
